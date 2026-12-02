"""Export EGMOF checkpoints to ONNX + metadata.json for the Rust engine (egmof-rs).

Every exported neural-network graph is checked against PyTorch on random inputs
(max |diff| <= 1e-2); the optional RF graph's difference from scikit-learn is printed.
All graphs are re-exported on every run, so an existing --out directory is overwritten.

Defaults reproduce the H2-uptake (18463) task; pass other paths for other tasks, e.g.::

    python scripts/export_onnx.py \
        --prop2desc-ckpt checkpoints/prop2desc/<task>_best.ckpt \
        --prop2desc-config config/various_dataset/<task>.yaml \
        --rf checkpoints/rf/model_<task>.pickle \
        --property-name "<task>" --property-unit "<unit>" --out egmof-rs/models-<task>
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

# Work from a plain checkout too (no `pip install -e .` needed).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if "egmof.descriptors.get_all_descriptors" not in sys.modules:
    _stub = types.ModuleType("egmof.descriptors.get_all_descriptors")
    _stub.get_all_descriptors = None
    sys.modules["egmof.descriptors.get_all_descriptors"] = _stub

from egmof import EGMOF
from egmof.desc2mof.dataset import (
    EOS_TOKEN,
    MOF_DECODE_DICT,
    MOF_ENCODE_DICT,
    PAD_TOKEN,
    SEP_TOKEN,
    SOS_TOKEN,
)


class Prop2DescWrapper(nn.Module):
    def __init__(self, unet: nn.Module) -> None:
        super().__init__()
        self.unet = unet

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.unet(x, t)


class Desc2MOFEncoderWrapper(nn.Module):
    def __init__(self, decoder_mod: nn.Module) -> None:
        super().__init__()
        self.pos_encoder = decoder_mod.pos_encoder
        self.encoder = decoder_mod.encoder

    def forward(self, desc: torch.Tensor) -> torch.Tensor:
        x = self.pos_encoder(desc)
        return self.encoder(x)


def _mha_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mha: nn.MultiheadAttention,
    attn_mask: torch.Tensor | None = None,
    key_padding_mask_f: torch.Tensor | None = None,
) -> torch.Tensor:
    bsz, q_len, d_model = q.shape
    k_len = k.size(1)
    num_heads = mha.num_heads
    head_dim = d_model // num_heads

    w = mha.in_proj_weight
    b = mha.in_proj_bias
    w_q, w_k, w_v = w[:d_model], w[d_model : 2 * d_model], w[2 * d_model :]
    if b is not None:
        b_q, b_k, b_v = b[:d_model], b[d_model : 2 * d_model], b[2 * d_model :]
    else:
        b_q = b_k = b_v = None

    q_proj = nn.functional.linear(q, w_q, b_q).view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
    k_proj = nn.functional.linear(k, w_k, b_k).view(bsz, k_len, num_heads, head_dim).transpose(1, 2)
    v_proj = nn.functional.linear(v, w_v, b_v).view(bsz, k_len, num_heads, head_dim).transpose(1, 2)

    scores = torch.matmul(q_proj, k_proj.transpose(-2, -1)) * (head_dim**-0.5)
    if attn_mask is not None:
        scores = scores + attn_mask.unsqueeze(0).unsqueeze(0)
    if key_padding_mask_f is not None:
        scores = scores + key_padding_mask_f.unsqueeze(1).unsqueeze(2)
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v_proj).transpose(1, 2).contiguous().view(bsz, q_len, d_model)
    return mha.out_proj(out)


class Desc2MOFDecoderWrapper(nn.Module):
    def __init__(self, decoder_mod: nn.Module) -> None:
        super().__init__()
        self.token_embedding = decoder_mod.token_embedding
        self.pos_decoder = decoder_mod.pos_decoder
        self.decoder = decoder_mod.decoder
        self.output_head = decoder_mod.output_head
        self.pad_token = decoder_mod.pad_token
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.full((512, 512), float("-inf"), dtype=torch.float32), diagonal=1),
        )

    def forward(self, memory: torch.Tensor, target_input: torch.Tensor) -> torch.Tensor:
        tgt_embed = self.token_embedding(target_input)
        tgt_embed = self.pos_decoder(tgt_embed)
        t_len = target_input.size(1)
        tgt_mask = self.causal_mask[:t_len, :t_len]
        # Same as `Decoder.generate_beam.next_logits`: [PAD] keys are masked out
        # (tgt_key_padding_mask). Only matters if a live beam ever emits [PAD].
        key_pad_f = torch.where(target_input == self.pad_token, float("-inf"), 0.0).to(tgt_embed.dtype)
        x = tgt_embed
        for layer in self.decoder.decoder.layers:
            x = layer.norm1(
                x + _mha_forward(x, x, x, layer.self_attn, attn_mask=tgt_mask, key_padding_mask_f=key_pad_f)
            )
            x = layer.norm2(x + _mha_forward(x, memory, memory, layer.multihead_attn, attn_mask=None))
            ff = layer.linear2(layer.activation(layer.linear1(x)))
            x = layer.norm3(x + ff)
        if self.decoder.decoder.norm is not None:
            x = self.decoder.decoder.norm(x)
        return self.output_head(x)


class MOF2DescWrapper(nn.Module):
    def __init__(self, mof_encoder: nn.Module) -> None:
        super().__init__()
        self.mof_encoder = mof_encoder
        self.register_buffer("pos_arange", torch.arange(513, dtype=torch.int64))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        enc = self.mof_encoder
        bsz, t_len = input_ids.shape
        x = enc.tok_emb(input_ids)
        cls = enc.cls.expand(bsz, 1, -1)
        x = torch.cat([cls, x], dim=1)

        cls_mask = torch.ones((bsz, 1), dtype=attention_mask.dtype, device=attention_mask.device)
        full_mask = torch.cat([cls_mask, attention_mask], dim=1)
        key_pad_f = (1.0 - full_mask.to(torch.float32)) * (-1e9)

        pos_ids = self.pos_arange[: t_len + 1].unsqueeze(0).expand(bsz, t_len + 1)
        x = x + enc.pos_emb(pos_ids)

        for layer in enc.encoder.layers:
            nx = layer.norm1(x)
            x = x + _mha_forward(nx, nx, nx, layer.self_attn, key_padding_mask_f=key_pad_f)
            nx2 = layer.norm2(x)
            ff = layer.linear2(layer.activation(layer.linear1(nx2)))
            x = x + ff

        h = enc.norm(x)
        pooled = h[:, 0, :]
        pooled = pooled + enc.mlp(pooled)
        return enc.regressor(pooled)


def _check_parity(onnx_path: Path, ort_inputs: dict[str, np.ndarray], pt_out: torch.Tensor, name: str) -> None:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, ort_inputs)[0]
    pt_np = pt_out.detach().cpu().numpy()
    max_diff = float(np.max(np.abs(ort_out - pt_np)))
    print(f"[PARITY] {name:24s} max_abs_diff = {max_diff:.2e} ({onnx_path.stat().st_size / 1e6:.2f} MB)")
    if max_diff > 1e-2:
        raise RuntimeError(f"Parity check failed for {name}: max_abs_diff={max_diff}")


def build_metadata(egmof, property_name: str, property_unit: str) -> dict:
    """metadata.json for egmof-rs: vocabulary, grammar tables, scalers, schedule, property.

    ``egmof`` needs ``prop2desc`` (with ``scaler``), ``desc2mof.model``, ``_desc2mof_scaler``,
    ``_sk_scaler`` and ``_sk_feature_importances``, as on an ``EGMOF`` instance. The parity
    fixtures (egmof-rs/tests/parity/make_fixtures.py) call this with tiny models, so CI runs it.
    """
    data_dir = Path(__file__).resolve().parent.parent / "src" / "egmof" / "desc2mof" / "data"
    with open(data_dir / "mof_topo_cn_dict.pkl", "rb") as f:
        topo_cn_raw = pickle.load(f)
    with open(data_dir / "bb_cn_dict.pkl", "rb") as f:
        bb_cn_raw = pickle.load(f)
    with open(data_dir / "bb2selfies.pkl", "rb") as f:
        bb2selfies_raw = pickle.load(f)
    # selfies2bb.pkl is {v: k for k, v in bb2selfies.items()} (last key wins): two SELFIES strings
    # are each shared by two building blocks (E12/E36 -> E36, E23/E24 -> E24). Exported as is.
    with open(data_dir / "selfies2bb.pkl", "rb") as f:
        selfies2bb_raw = pickle.load(f)

    vocab_size = max(MOF_ENCODE_DICT.values()) + 1
    p2d = egmof.prop2desc
    mults = p2d.dim_mults[-1]
    padded_dim = p2d.dim + (-p2d.dim) % mults  # Prop2Desc.parse_descriptor zero-pads to a multiple
    sched = p2d.scheduler
    if not np.allclose(sched.betas[1:].cpu().numpy(), np.linspace(0.0001, 0.02, p2d.timestep), atol=1e-7):
        raise RuntimeError("prop2desc uses a non-default beta schedule; update the 'diffusion' block")
    vocab_decode = [MOF_DECODE_DICT.get(i, "") for i in range(vocab_size)]
    dec = egmof.desc2mof.model
    meta = {
        "vocab_size": vocab_size,
        "vocab_decode": vocab_decode,
        "special_tokens": {
            "pad": PAD_TOKEN,
            "sos": SOS_TOKEN,
            "eos": EOS_TOKEN,
            "sep": SEP_TOKEN,
        },
        "ranges": {
            "topo_start": dec.topo_start,
            "topo_end": dec.topo_end,
            "node_start": dec.node_start,
            "node_end": dec.node_end,
            "edge_start": dec.edge_start,
            "edge_end": dec.edge_end,
            "selfies_start": dec.selfies_start,
            "selfies_end": dec.selfies_end,
            "cn_start": dec.cn_start,
            "cn_end": dec.cn_end,
        },
        "lr_token_id": int(dec.lr_id),
        "topo_cn_dict": {
            str(MOF_ENCODE_DICT[k]): [int(x) for x in v[0]] + [2] * int(v[1])
            for k, v in topo_cn_raw.items()
            if k in MOF_ENCODE_DICT
        },
        "bb_cn_dict": {
            str(MOF_ENCODE_DICT[k]): int(v)
            for k, v in bb_cn_raw.items()
            if k in MOF_ENCODE_DICT
        },
        "desc2mof_mean": [float(x) for x in np.asarray(egmof._desc2mof_scaler.mean).reshape(-1)],
        "desc2mof_std": [float(x) for x in np.asarray(egmof._desc2mof_scaler.std).reshape(-1)],
        "desc2mof_eps": float(egmof._desc2mof_scaler.eps),
        "prop2desc_scaler": {
            "mode": egmof.prop2desc.scaler.mode,
            "mean": [float(x) for x in np.asarray(egmof.prop2desc.scaler.mean).reshape(-1)],
            "std": [float(x) for x in np.asarray(egmof.prop2desc.scaler.std).reshape(-1)],
            "target_mean": float(egmof.prop2desc.scaler.target_mean),
            "target_std": float(egmof.prop2desc.scaler.target_std),
            "eps": float(egmof.prop2desc.scaler.eps),
        },
        "sk_scaler": {
            "mode": getattr(egmof._sk_scaler, "mode", "standard"),
            "mean": [float(x) for x in np.asarray(egmof._sk_scaler.mean).reshape(-1)],
            "std": [float(x) for x in np.asarray(egmof._sk_scaler.std).reshape(-1)],
            "target_mean": float(egmof._sk_scaler.target_mean),
            "target_std": float(egmof._sk_scaler.target_std),
            "eps": float(getattr(egmof._sk_scaler, "eps", 1e-6)),
        },
        "feature_importances": [float(x) for x in egmof._sk_feature_importances],
        "diffusion": {
            "timestep": int(egmof.prop2desc.timestep),
            "scheduler_mode": "linear",
            "beta_start": 0.0001,
            "beta_end": 0.02,
            "padded_dim": padded_dim,
        },
        "bb2selfies": {str(k): str(v) for k, v in bb2selfies_raw.items()},
        "selfies2bb": {str(k): str(v) for k, v in selfies2bb_raw.items()},
        "property": {"name": property_name, "unit": property_unit},
    }
    return meta


def _parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prop2desc-ckpt", type=Path, default=root / "checkpoints" / "prop2desc" / "h2uptake_18463_best.ckpt")
    p.add_argument("--prop2desc-config", type=Path, default=root / "config" / "h2uptake" / "18463.yaml")
    p.add_argument("--rf", type=Path, default=root / "checkpoints" / "rf" / "model_h2uptake_18463.pickle",
                   help="optional sklearn RandomForest pickle (skipped if missing)")
    p.add_argument("--out", type=Path, default=root / "egmof-rs" / "models")
    p.add_argument("--property-name", default="H2 uptake (77 K, 5 bar)")
    p.add_argument("--property-unit", default="g/L")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    prop_ckpt = args.prop2desc_ckpt
    prop_cfg = args.prop2desc_config
    rf_ckpt = args.rf

    egmof = EGMOF(
        load_pretrained_modules=True,
        prop2desc_ckpt_path=prop_ckpt,
        prop2desc_config_path=prop_cfg,
        skmodel_ckpt_dir=rf_ckpt if rf_ckpt.exists() else None,
        accelerator="cpu",
        devices=1,
    )

    # Every graph is re-exported on each run: the task-specific ones (UNet, RF) must match
    # this task's metadata, and older shared graphs may predate a wrapper fix.
    p2d_mod = egmof.prop2desc
    # Prop2Desc.parse_descriptor zero-pads the descriptor to a multiple of dim_mults[-1].
    padded_dim = p2d_mod.dim + (-p2d_mod.dim) % p2d_mod.dim_mults[-1]

    # 1. Prop2Desc UNet1D
    p2d_path = out_dir / "prop2desc_unet.onnx"
    p2d = Prop2DescWrapper(egmof.prop2desc.model).cpu().eval()
    x_dummy = torch.randn(2, 2, padded_dim, dtype=torch.float32)
    t_dummy = torch.tensor([500, 100], dtype=torch.int64)
    torch.onnx.export(
        p2d,
        (x_dummy, t_dummy),
        str(p2d_path),
        input_names=["x", "t"],
        output_names=["noise_pred"],
        dynamic_axes={"x": {0: "batch"}, "t": {0: "batch"}, "noise_pred": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    with torch.no_grad():
        _check_parity(
            p2d_path,
            {"x": x_dummy.numpy(), "t": t_dummy.numpy()},
            p2d(x_dummy, t_dummy),
            "prop2desc_unet",
        )

    # 2. Desc2MOF Encoder
    d2m_enc_path = out_dir / "desc2mof_encoder.onnx"
    d2m_dec_path = out_dir / "desc2mof_decoder.onnx"
    d2m_enc = Desc2MOFEncoderWrapper(egmof.desc2mof.model).cpu().eval()
    desc_dummy = torch.randn(2, 183, 1, dtype=torch.float32)
    torch.onnx.export(
        d2m_enc,
        (desc_dummy,),
        str(d2m_enc_path),
        input_names=["desc"],
        output_names=["memory"],
        dynamic_axes={"desc": {0: "batch"}, "memory": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    with torch.no_grad():
        mem_pt = d2m_enc(desc_dummy)
        _check_parity(d2m_enc_path, {"desc": desc_dummy.numpy()}, mem_pt, "desc2mof_encoder")

    d2m_dec = Desc2MOFDecoderWrapper(egmof.desc2mof.model).cpu().eval()
    tgt_dummy = torch.tensor([[SOS_TOKEN, 10, 1875, 1300], [SOS_TOKEN, 20, 1876, PAD_TOKEN]], dtype=torch.int64)
    torch.onnx.export(
        d2m_dec,
        (mem_pt, tgt_dummy),
        str(d2m_dec_path),
        input_names=["memory", "target_input"],
        output_names=["logits"],
        dynamic_axes={
            "memory": {0: "batch"},
            "target_input": {0: "batch", 1: "seq"},
            "logits": {0: "batch", 1: "seq"},
        },
        opset_version=17,
        dynamo=False,
    )
    with torch.no_grad():
        _check_parity(
            d2m_dec_path,
            {"memory": mem_pt.numpy(), "target_input": tgt_dummy.numpy()},
            d2m_dec(mem_pt, tgt_dummy),
            "desc2mof_decoder",
        )
        # Also verify dynamic batch=5, seq=1 (different from export dummy)
        mem_dyn = torch.randn(5, 183, 256, dtype=torch.float32)
        tgt_dyn = torch.full((5, 1), SOS_TOKEN, dtype=torch.int64)
        _check_parity(
            d2m_dec_path,
            {"memory": mem_dyn.numpy(), "target_input": tgt_dyn.numpy()},
            d2m_dec(mem_dyn, tgt_dyn),
            "desc2mof_decoder_dyn",
        )

    # 4. MOF2Desc Encoder
    m2d_path = out_dir / "mof2desc_encoder.onnx"
    m2d = MOF2DescWrapper(egmof.mof2desc.model).cpu().eval()
    ids_dummy = torch.tensor([[10, 1875, 1300, SEP_TOKEN, PAD_TOKEN], [20, 1876, 1301, SEP_TOKEN, 1825]], dtype=torch.int64)
    mask_dummy = (ids_dummy != PAD_TOKEN).to(torch.int64)
    torch.onnx.export(
        m2d,
        (ids_dummy, mask_dummy),
        str(m2d_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["desc_pred"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "desc_pred": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    with torch.no_grad():
        _check_parity(
            m2d_path,
            {"input_ids": ids_dummy.numpy(), "attention_mask": mask_dummy.numpy()},
            m2d(ids_dummy, mask_dummy),
            "mof2desc_encoder",
        )

    # 5. Optional RF ONNX via skl2onnx
    rf_path = out_dir / "rf_model.onnx"
    if rf_path.exists():
        rf_path.unlink()  # never leave another task's RF next to this task's metadata
    if egmof.sk_model is not None:
        try:
            from skl2onnx import convert_sklearn
            from skl2onnx.common.data_types import FloatTensorType

            rf_onnx = convert_sklearn(
                egmof.sk_model,
                initial_types=[("features", FloatTensorType([None, 183]))],
                target_opset=17,
            )
            rf_path = out_dir / "rf_model.onnx"
            rf_path.write_bytes(rf_onnx.SerializeToString())
            rand_feat = np.random.randn(4, 183).astype(np.float32)
            rf_pt = egmof.sk_model.predict(rand_feat).astype(np.float32)
            sess_rf = ort.InferenceSession(str(rf_path), providers=["CPUExecutionProvider"])
            rf_ort = sess_rf.run(None, {"features": rand_feat})[0].reshape(-1)
            print(f"[PARITY] {'rf_model':24s} max_abs_diff = {float(np.max(np.abs(rf_ort - rf_pt))):.2e} ({rf_path.stat().st_size / 1e6:.2f} MB)")
        except Exception as exc:
            print(f"[WARN] Skipping RF ONNX export: {exc}")

    # 6. Export metadata.json
    meta = build_metadata(egmof, args.property_name, args.property_unit)
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    print(f"[OK] Wrote {meta_path} ({meta_path.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
