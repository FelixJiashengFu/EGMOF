r"""Export EGMOF checkpoints to ONNX + metadata.json for the Rust engine (egmof-rs).

Every graph is checked against PyTorch or scikit-learn before publication.
Export replaces the model files and metadata in --out after successful validation.

Defaults reproduce the H2-uptake (18463) task; pass other paths for other tasks, e.g.::

    python scripts/export_onnx.py \
        --prop2desc-ckpt checkpoints/prop2desc/<task>_best.ckpt \
        --prop2desc-config config/various_dataset/<task>.yaml \
        --rf checkpoints/rf/model_<task>.pickle \
        --property-name "<task>" --property-unit "<unit>" --out egmof-rs/models-<task>

Load RF pickles with the version of scikit-learn used for training.
The published H2 forest requires scikit-learn 1.6.1.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from os import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnx import TensorProto, helper
from sklearn.ensemble import RandomForestRegressor

# Work from a plain checkout too (no `pip install -e .` needed).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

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
    def __init__(self, decoder_mod: nn.Module, *, include_cross_kv: bool = True) -> None:
        super().__init__()
        self.pos_encoder = decoder_mod.pos_encoder
        self.encoder = decoder_mod.encoder
        self.decoder = decoder_mod.decoder
        self.include_cross_kv = include_cross_kv

    def forward(self, desc: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        x = self.pos_encoder(desc)
        memory = self.encoder(x)
        if not self.include_cross_kv:
            return memory
        outputs: list[torch.Tensor] = [memory]
        for k, v in self.decoder.precompute_cross_kv(memory):
            outputs.append(k)
            outputs.append(v)
        return tuple(outputs)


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
    def __init__(self, decoder_mod: nn.Module, *, next_token_only: bool = True) -> None:
        super().__init__()
        self.token_embedding = decoder_mod.token_embedding
        self.pos_decoder = decoder_mod.pos_decoder
        self.decoder = decoder_mod.decoder
        self.output_head = decoder_mod.output_head
        self.pad_token = decoder_mod.pad_token
        self.next_token_only = next_token_only
        max_len = self.pos_decoder.pe.size(1)
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.full((max_len, max_len), float("-inf"), dtype=torch.float32), diagonal=1),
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
        if self.next_token_only:
            last_index = ((target_input != self.pad_token).sum(dim=1) - 1).clamp_min(0)
            indices = last_index[:, None, None].expand(-1, 1, x.size(-1))
            x = x.gather(1, indices).squeeze(1)
        return self.output_head(x)


class Desc2MOFKVCacheDecoderWrapper(nn.Module):
    """Single-step autoregressive decoder with dynamic self-attention KV cache and static cross-attention K/V."""

    def __init__(self, decoder_mod: nn.Module) -> None:
        super().__init__()
        self.token_embedding = decoder_mod.token_embedding
        self.pos_decoder = decoder_mod.pos_decoder
        self.decoder = decoder_mod.decoder
        self.output_head = decoder_mod.output_head
        self.num_layers = len(self.decoder.decoder.layers)

    def forward(
        self,
        target_input: torch.Tensor,
        key_padding_mask: torch.Tensor,
        *kv_args: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        tgt_embed = self.token_embedding(target_input)  # [B, 1, H]
        # Infer current decoding position directly from past_key_0's past_seq_len dimension.
        pos_idx = torch._shape_as_tensor(kv_args[2])[2:3]
        pos_emb = torch.index_select(self.pos_decoder.pe, 1, pos_idx)  # [1, 1, H]
        x = self.pos_decoder.dropout(tgt_embed + pos_emb)
        d_model = x.size(-1)
        key_pad_f = torch.where(key_padding_mask, float("-inf"), 0.0).to(x.dtype)

        present_outputs: list[torch.Tensor] = []
        for idx, layer in enumerate(self.decoder.decoder.layers):
            cross_k, cross_v, past_k, past_v = kv_args[4 * idx : 4 * idx + 4]

            # Self-attention with dynamic KV cache
            sa = layer.self_attn
            sa_heads = sa.num_heads
            sa_head_dim = d_model // sa_heads
            w = sa.in_proj_weight
            b = sa.in_proj_bias
            w_q, w_k, w_v = w[:d_model], w[d_model : 2 * d_model], w[2 * d_model :]
            if b is not None:
                b_q, b_k, b_v = b[:d_model], b[d_model : 2 * d_model], b[2 * d_model :]
            else:
                b_q = b_k = b_v = None

            q_proj = nn.functional.linear(x, w_q, b_q).view(-1, 1, sa_heads, sa_head_dim).transpose(1, 2)
            k_new = nn.functional.linear(x, w_k, b_k).view(-1, 1, sa_heads, sa_head_dim).transpose(1, 2)
            v_new = nn.functional.linear(x, w_v, b_v).view(-1, 1, sa_heads, sa_head_dim).transpose(1, 2)
            k = torch.cat([past_k, k_new], dim=2)
            v = torch.cat([past_v, v_new], dim=2)
            present_outputs.append(k)
            present_outputs.append(v)

            sa_scores = torch.matmul(q_proj, k.transpose(-2, -1)) * (sa_head_dim**-0.5)
            sa_scores = sa_scores + key_pad_f.unsqueeze(1).unsqueeze(2)
            sa_attn = torch.softmax(sa_scores, dim=-1)
            sa_out = torch.matmul(sa_attn, v).transpose(1, 2).contiguous().view(-1, 1, d_model)
            x = layer.norm1(x + sa.out_proj(sa_out))

            # Cross-attention reusing precomputed static K/V
            ca = layer.multihead_attn
            ca_heads = ca.num_heads
            ca_head_dim = d_model // ca_heads
            ca_w_q = ca.in_proj_weight[:d_model]
            ca_b_q = ca.in_proj_bias[:d_model] if ca.in_proj_bias is not None else None
            q_ca = nn.functional.linear(x, ca_w_q, ca_b_q).view(-1, 1, ca_heads, ca_head_dim).transpose(1, 2)
            ca_scores = torch.matmul(q_ca, cross_k.transpose(-2, -1)) * (ca_head_dim**-0.5)
            ca_attn = torch.softmax(ca_scores, dim=-1)
            ca_out = torch.matmul(ca_attn, cross_v).transpose(1, 2).contiguous().view(-1, 1, d_model)
            x = layer.norm2(x + ca.out_proj(ca_out))

            # Feedforward
            ff = layer.linear2(layer.activation(layer.linear1(x)))
            x = layer.norm3(x + ff)

        if self.decoder.decoder.norm is not None:
            x = self.decoder.decoder.norm(x)
        logits = self.output_head(x.squeeze(1))
        return (logits, *present_outputs)


class MOF2DescWrapper(nn.Module):
    def __init__(self, mof_encoder: nn.Module) -> None:
        super().__init__()
        self.mof_encoder = mof_encoder
        self.register_buffer("pos_arange", torch.arange(mof_encoder.pos_emb.num_embeddings))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        enc = self.mof_encoder
        input_ids = input_ids[:, : enc.max_len]
        attention_mask = attention_mask[:, : enc.max_len]
        bsz, t_len = input_ids.shape
        x = enc.tok_emb(input_ids)
        full_mask = attention_mask
        if enc.use_cls_token:
            cls = enc.cls.expand(bsz, 1, -1)
            x = torch.cat([cls, x], dim=1)
            cls_mask = torch.ones((bsz, 1), dtype=attention_mask.dtype, device=attention_mask.device)
            full_mask = torch.cat([cls_mask, attention_mask], dim=1)
            t_len = t_len + 1
        # Masked keys carry no weight. A finite minimum keeps all-PAD rows
        # numerically defined in the no-CLS model, where they pool to zero.
        key_pad_f = torch.where(full_mask == 0, torch.finfo(x.dtype).min, 0.0)
        pos_ids = self.pos_arange[:t_len].unsqueeze(0).expand(bsz, t_len)
        x = x + enc.pos_emb(pos_ids)

        for layer in enc.encoder.layers:
            nx = layer.norm1(x)
            x = x + _mha_forward(nx, nx, nx, layer.self_attn, key_padding_mask_f=key_pad_f)
            nx2 = layer.norm2(x)
            ff = layer.linear2(layer.activation(layer.linear1(nx2)))
            x = x + ff

        h = enc.norm(x)
        if enc.use_cls_token:
            pooled = h[:, 0, :]
        else:
            mask = (attention_mask == 1).unsqueeze(-1)
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        pooled = pooled + enc.mlp(pooled)
        return enc.regressor(pooled)


def check_parity(
    onnx_path: Path,
    ort_inputs: dict[str, np.ndarray],
    expected: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...],
    name: str,
    *,
    atol: float = 1e-2,
    rtol: float = 0,
) -> None:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
    actuals = sess.run(None, ort_inputs)
    expected_list = [expected] if isinstance(expected, np.ndarray) else list(expected)
    if len(actuals) < len(expected_list):
        raise RuntimeError(
            f"Parity check failed for {name}: expected {len(expected_list)} outputs, got {len(actuals)}"
        )
    max_diff = 0.0
    for idx, (actual, exp) in enumerate(zip(actuals, expected_list)):
        if actual.shape != exp.shape:
            raise RuntimeError(
                f"Parity check failed for {name} output {idx}: expected shape {exp.shape}, got {actual.shape}"
            )
        if not np.isfinite(actual).all() or not np.isfinite(exp).all():
            raise RuntimeError(f"Parity check failed for {name} output {idx}: non-finite model output")
        diff = float(np.max(np.abs(actual - exp)))
        max_diff = max(max_diff, diff)
        if not np.allclose(actual, exp, atol=atol, rtol=rtol):
            raise RuntimeError(f"Parity check failed for {name} output {idx}: max_abs_diff={diff}")
    print(f"[PARITY] {name:24s} max_abs_diff = {max_diff:.2e} ({onnx_path.stat().st_size / 1e6:.2f} MB)")


def _check_kv_decoder_multistep_parity(
    onnx_path: Path,
    decoder_mod: nn.Module,
    features: torch.Tensor,
    ids: torch.Tensor,
    name: str,
    *,
    atol: float = 1e-4,
) -> None:
    """Validate multi-step KV-cached ONNX decoding against full PyTorch forward."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])

    with torch.no_grad():
        memory = decoder_mod.encoder(decoder_mod.pos_encoder(features))
        cross_kv = decoder_mod.decoder.precompute_cross_kv(memory)
        expected_all = decoder_mod(features, ids).numpy()

    num_layers = len(cross_kv)
    bsz, seq_len = ids.shape
    num_heads = cross_kv[0][0].size(1)
    head_dim = cross_kv[0][0].size(3)
    cross_np = [(k.numpy(), v.numpy()) for k, v in cross_kv]
    past_np = [
        (
            np.empty((bsz, num_heads, 0, head_dim), dtype=np.float32),
            np.empty((bsz, num_heads, 0, head_dim), dtype=np.float32),
        )
        for _ in range(num_layers)
    ]

    max_diff = 0.0
    ids_np = ids.numpy()
    for step in range(seq_len):
        step_inputs: dict[str, np.ndarray] = {
            "target_input": ids_np[:, step : step + 1],
            "key_padding_mask": (ids_np[:, : step + 1] == decoder_mod.pad_token),
        }
        for idx in range(num_layers):
            step_inputs[f"cross_key_{idx}"] = cross_np[idx][0]
            step_inputs[f"cross_value_{idx}"] = cross_np[idx][1]
            step_inputs[f"past_key_{idx}"] = past_np[idx][0]
            step_inputs[f"past_value_{idx}"] = past_np[idx][1]

        outputs = sess.run(None, step_inputs)
        logits = outputs[0]
        expected_step = expected_all[:, step, :]
        if logits.shape != expected_step.shape:
            raise RuntimeError(
                f"Parity check failed for {name} step {step}: expected shape {expected_step.shape}, got {logits.shape}"
            )
        if not np.isfinite(logits).all() or not np.isfinite(expected_step).all():
            raise RuntimeError(f"Parity check failed for {name} step {step}: non-finite model output")
        diff = float(np.max(np.abs(logits - expected_step)))
        max_diff = max(max_diff, diff)
        if not np.allclose(logits, expected_step, atol=atol, rtol=0):
            raise RuntimeError(f"Parity check failed for {name} step {step}: max_abs_diff={diff}")

        past_np = [(outputs[1 + 2 * idx], outputs[2 + 2 * idx]) for idx in range(num_layers)]

    print(f"[PARITY] {name:24s} max_abs_diff = {max_diff:.2e} ({onnx_path.stat().st_size / 1e6:.2f} MB)")


def _scaler_metadata(scaler, name: str, dim: int) -> dict:
    if scaler is None or getattr(scaler, "mode", "standard") != "standard":
        raise ValueError(f"{name} must use standard scaling for the Rust engine")
    mean = np.asarray(scaler.mean, dtype=np.float32).reshape(-1)
    std = np.asarray(scaler.std, dtype=np.float32).reshape(-1)
    eps, target_mean, target_std = np.asarray(
        [float(scaler.eps), float(scaler.target_mean), float(scaler.target_std)], dtype=np.float32,
    )
    if mean.size != dim or std.size != dim:
        raise ValueError(f"{name} requires {dim} mean/std values, got {mean.size}/{std.size}")
    if not np.isfinite(mean).all() or not np.isfinite([eps, target_mean]).all():
        raise ValueError(f"{name} contains non-finite values")
    deviations = np.append(std, target_std)
    scaled = deviations + eps
    if eps < 0 or not np.all((deviations >= 0) & np.isfinite(scaled) & (scaled > 0)):
        raise ValueError(f"{name} has invalid standard deviations or epsilon")
    return {
        "mode": "standard",
        "mean": mean.tolist(),
        "std": std.tolist(),
        "target_mean": float(target_mean),
        "target_std": float(target_std),
        "eps": float(eps),
    }


def build_metadata(egmof, property_name: str, property_unit: str) -> dict:
    """metadata.json for egmof-rs: vocabulary, grammar tables, scalers, schedule, property.

    The parity fixtures call this with tiny models to exercise checkpoint-independent export.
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
    d2m = egmof.desc2mof
    dec = d2m.model
    m2d = egmof.mof2desc.model
    dim = p2d.dim
    if p2d.condition not in ("numeric", "binary"):
        raise ValueError("The Rust engine requires a Prop2Desc checkpoint with scalar conditioning")
    if dim != d2m.desc_dim or dim != m2d.regressor.out_features:
        raise ValueError(
            f"Descriptor sizes differ across checkpoints: Prop2Desc={dim}, "
            f"Desc2MOF={d2m.desc_dim}, MOF2Desc={m2d.regressor.out_features}"
        )
    if dec.total_vocab_size != vocab_size or m2d.tok_emb.num_embeddings != vocab_size:
        raise ValueError(f"Checkpoint vocabularies must match the {vocab_size}-token library")
    if dec.pos_encoder.pe is not None and dim > dec.pos_encoder.pe.size(0):
        raise ValueError(f"Desc2MOF positional encoding cannot represent {dim} features")
    padded_dim = p2d.parse_descriptor(torch.zeros(1, dim)).size(-1)
    betas = p2d.scheduler.betas.detach().cpu().numpy()
    if (
        betas.shape != (p2d.timestep + 1,)
        or betas.size < 2
        or betas[0] != 0
        or not np.all((betas[1:] > 0) & (betas[1:] < 1))
    ):
        raise ValueError("Prop2Desc checkpoint has an invalid beta schedule")
    betas = betas[1:]
    linear_schedule = np.allclose(betas, np.linspace(betas[0], betas[-1], betas.size), atol=1e-7, rtol=0)
    desc_scaler = _scaler_metadata(egmof._desc2mof_scaler, "Desc2MOF scaler", dim)
    prop_scaler = _scaler_metadata(p2d.scaler, "Prop2Desc scaler", dim)
    if egmof.sk_model is not None and egmof._sk_scaler is None:
        raise ValueError("Random forest export requires its training scaler in the task config")
    sk_scaler = _scaler_metadata(egmof._sk_scaler, "RF scaler", dim) if egmof._sk_scaler else prop_scaler
    raw_weights = egmof._sk_feature_importances
    if raw_weights is None:
        weights = np.ones(dim, dtype=np.float32)
        weight_source = "uniform"
    else:
        weights = np.asarray(raw_weights, dtype=np.float32)
        weight_source = "random_forest" if egmof.sk_model is not None else "config"
    if weights.shape != (dim,) or not np.all(np.isfinite(weights) & (weights >= 0)):
        raise ValueError(f"Feature importances must contain {dim} finite, nonnegative weights")

    vocab_decode = [MOF_DECODE_DICT.get(i, "") for i in range(vocab_size)]
    meta = {
        "vocab_size": vocab_size,
        "vocab_decode": vocab_decode,
        "decoder_max_positions": dec.pos_decoder.pe.size(1),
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
        "desc2mof_mean": desc_scaler["mean"],
        "desc2mof_std": desc_scaler["std"],
        "desc2mof_eps": desc_scaler["eps"],
        "prop2desc_scaler": prop_scaler,
        "sk_scaler": sk_scaler,
        "feature_importances": weights.tolist(),
        "feature_importances_source": weight_source,
        "diffusion": {
            "timestep": int(p2d.timestep),
            "scheduler_mode": "linear" if linear_schedule else "explicit",
            "beta_start": float(betas[0]),
            "beta_end": float(betas[-1]),
            "betas": betas.tolist(),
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
    rf = p.add_mutually_exclusive_group()
    rf.add_argument("--rf", type=Path, help="path to an sklearn RandomForest pickle")
    rf.add_argument("--no-rf", action="store_true", help="skip exporting the optional random forest")
    p.add_argument("--out", type=Path, default=root / "egmof-rs" / "models")
    p.add_argument("--property-name", default="H2 uptake (77 K, 5 bar)")
    p.add_argument("--property-unit", default="g/L")
    args = p.parse_args()
    if args.rf is not None and not args.rf.is_file():
        p.error(f"random forest checkpoint does not exist: {args.rf}")
    if args.rf is None and not args.no_rf:
        default_rf = root / "checkpoints" / "rf" / "model_h2uptake_18463.pickle"
        default_prop = p.get_default("prop2desc_ckpt")
        default_config = p.get_default("prop2desc_config")
        if (
            args.prop2desc_ckpt.resolve() == default_prop
            and args.prop2desc_config.resolve() == default_config
            and default_rf.is_file()
        ):
            args.rf = default_rf
    return args


def export_decoder(
    decoder_mod: nn.Module,
    path: Path,
    desc: torch.Tensor,
    *,
    next_token_only: bool = True,
    use_kv_cache: bool | None = None,
) -> None:
    """Export a dynamic batch/sequence decoder and check it against the original module."""
    if use_kv_cache is None:
        use_kv_cache = next_token_only

    if use_kv_cache:
        decoder = Desc2MOFKVCacheDecoderWrapper(decoder_mod).eval()
        with torch.no_grad():
            memory = decoder_mod.encoder(decoder_mod.pos_encoder(desc))
            cross_kv = decoder_mod.decoder.precompute_cross_kv(memory)
        num_layers = len(cross_kv)
        bsz = desc.size(0)
        num_heads = cross_kv[0][0].size(1)
        head_dim = cross_kv[0][0].size(3)
        dummy_past_len = 2

        dummy_tok = torch.full((bsz, 1), SOS_TOKEN, dtype=torch.int64)
        dummy_pad_mask = torch.zeros((bsz, dummy_past_len + 1), dtype=torch.bool)
        dummy_args: list[torch.Tensor] = [dummy_tok, dummy_pad_mask]
        input_names = ["target_input", "key_padding_mask"]
        output_names = ["logits"]
        axes: dict[str, dict[int, str]] = {
            "target_input": {0: "batch"},
            "key_padding_mask": {0: "batch", 1: "total_seq_len"},
            "logits": {0: "batch"},
        }
        for idx, (cross_k, cross_v) in enumerate(cross_kv):
            past_k = torch.zeros((bsz, num_heads, dummy_past_len, head_dim), dtype=cross_k.dtype)
            past_v = torch.zeros((bsz, num_heads, dummy_past_len, head_dim), dtype=cross_v.dtype)
            dummy_args.extend([cross_k, cross_v, past_k, past_v])
            input_names.extend([f"cross_key_{idx}", f"cross_value_{idx}", f"past_key_{idx}", f"past_value_{idx}"])
            output_names.extend([f"present_key_{idx}", f"present_value_{idx}"])
            axes[f"cross_key_{idx}"] = {0: "batch"}
            axes[f"cross_value_{idx}"] = {0: "batch"}
            axes[f"past_key_{idx}"] = {0: "batch", 2: "past_seq_len"}
            axes[f"past_value_{idx}"] = {0: "batch", 2: "past_seq_len"}
            axes[f"present_key_{idx}"] = {0: "batch", 2: "total_seq_len"}
            axes[f"present_value_{idx}"] = {0: "batch", 2: "total_seq_len"}

        torch.onnx.export(
            decoder,
            tuple(dummy_args),
            str(path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=axes,
            opset_version=17,
            dynamo=False,
        )

        # Multi-step parity probes: one with interior [PAD] tokens and another with a different batch size.
        target = torch.tensor([[SOS_TOKEN, 10, 1875, PAD_TOKEN], [SOS_TOKEN, 20, PAD_TOKEN, 1876]])
        desc_dyn = torch.randn(5, *desc.shape[1:], dtype=desc.dtype)
        tgt_dyn = torch.tensor(
            [[SOS_TOKEN, 10 + i, 20 + i] for i in range(5)], dtype=torch.int64
        )
        _check_kv_decoder_multistep_parity(
            path, decoder_mod, desc, target, f"{path.stem} b={target.size(0)} t={target.size(1)}"
        )
        _check_kv_decoder_multistep_parity(
            path, decoder_mod, desc_dyn, tgt_dyn, f"{path.stem} b={tgt_dyn.size(0)} t={tgt_dyn.size(1)}"
        )
        return

    decoder = Desc2MOFDecoderWrapper(decoder_mod, next_token_only=next_token_only).eval()
    with torch.no_grad():
        memory = decoder_mod.encoder(decoder_mod.pos_encoder(desc))
    target = torch.tensor([[SOS_TOKEN, 10, 1875, PAD_TOKEN], [SOS_TOKEN, 20, PAD_TOKEN, 1876]])
    axes = {"memory": {0: "batch"}, "target_input": {0: "batch", 1: "seq"}, "logits": {0: "batch"}}
    if not next_token_only:
        axes["logits"][1] = "seq"
    torch.onnx.export(
        decoder,
        (memory, target),
        str(path),
        input_names=["memory", "target_input"],
        output_names=["logits"],
        dynamic_axes=axes,
        opset_version=17,
        dynamo=False,
    )
    # The dummy rows include interior PAD. A second probe covers the first beam-search
    # step with a different batch/sequence shape, using checkpoint-sized encoder memory.
    desc_dyn = torch.randn(5, *desc.shape[1:], dtype=desc.dtype)
    tgt_dyn = torch.full((5, 1), SOS_TOKEN, dtype=torch.int64)
    with torch.no_grad():
        mem_dyn = decoder_mod.encoder(decoder_mod.pos_encoder(desc_dyn))
        for features, mem, ids in [(desc, memory, target), (desc_dyn, mem_dyn, tgt_dyn)]:
            logits = decoder_mod(features, ids)
            if next_token_only:
                last_index = ((ids != PAD_TOKEN).sum(dim=1) - 1).clamp_min(0)
                logits = logits[torch.arange(ids.size(0)), last_index]
            check_parity(
                path, {"memory": mem.numpy(), "target_input": ids.numpy()}, logits.numpy(),
                f"{path.stem} b={ids.size(0)} t={ids.size(1)}",
            )


def export_neural_graphs(egmof, out_dir: Path, meta: dict) -> None:
    """Export the four neural networks with checkpoint-derived input dimensions."""
    prop2desc = egmof.prop2desc.cpu().eval()
    p2d_path = out_dir / "prop2desc_unet.onnx"
    p2d = Prop2DescWrapper(prop2desc.model).eval()
    x = torch.randn(2, 2, meta["diffusion"]["padded_dim"])
    t = torch.tensor([prop2desc.timestep, 1], dtype=torch.int64)
    torch.onnx.export(
        p2d,
        (x, t),
        str(p2d_path),
        input_names=["x", "t"],
        output_names=["noise_pred"],
        dynamic_axes={"x": {0: "batch"}, "t": {0: "batch"}, "noise_pred": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    with torch.no_grad():
        check_parity(
            p2d_path, {"x": x.numpy(), "t": t.numpy()},
            prop2desc(x[:, :1], t, cond=x[:, 1:]).numpy(), p2d_path.stem,
        )

    decoder = egmof.desc2mof.model.cpu().eval()
    enc_path = out_dir / "desc2mof_encoder.onnx"
    enc = Desc2MOFEncoderWrapper(decoder, include_cross_kv=True).eval()
    desc = torch.randn(2, egmof.desc2mof.desc_dim, 1)
    num_layers = len(decoder.decoder.decoder.layers)
    enc_output_names = ["memory"]
    enc_axes: dict[str, dict[int, str]] = {"desc": {0: "batch"}, "memory": {0: "batch"}}
    for idx in range(num_layers):
        enc_output_names.extend([f"cross_key_{idx}", f"cross_value_{idx}"])
        enc_axes[f"cross_key_{idx}"] = {0: "batch"}
        enc_axes[f"cross_value_{idx}"] = {0: "batch"}
    torch.onnx.export(
        enc,
        (desc,),
        str(enc_path),
        input_names=["desc"],
        output_names=enc_output_names,
        dynamic_axes=enc_axes,
        opset_version=17,
        dynamo=False,
    )
    with torch.no_grad():
        expected_enc = [t.numpy() for t in enc(desc)]
        check_parity(enc_path, {"desc": desc.numpy()}, expected_enc, enc_path.stem)
    export_decoder(decoder, out_dir / "desc2mof_decoder.onnx", desc)

    mof_encoder = egmof.mof2desc.model.cpu().eval()
    m2d_path = out_dir / "mof2desc_encoder.onnx"
    m2d = MOF2DescWrapper(mof_encoder).eval()
    ids = torch.tensor([[10, 1875, 1300, SEP_TOKEN, PAD_TOKEN], [20, 1876, 1301, SEP_TOKEN, 1825]])
    mask = (ids != PAD_TOKEN).to(torch.int64)
    torch.onnx.export(
        m2d,
        (ids, mask),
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
        for probe in (ids, ids[:1, :3]):
            probe_mask = (probe != PAD_TOKEN).to(torch.int64)
            check_parity(
                m2d_path, {"input_ids": probe.numpy(), "attention_mask": probe_mask.numpy()},
                mof_encoder(probe, probe_mask).numpy(), f"{m2d_path.stem} b={probe.size(0)} t={probe.size(1)}",
            )


def export_random_forest(model: RandomForestRegressor, path: Path, dim: int) -> None:
    if not isinstance(model, RandomForestRegressor) or model.n_features_in_ != dim or model.n_outputs_ != 1:
        raise ValueError(f"Expected a fitted RandomForestRegressor with {dim} features and one property")

    tree_ids, node_ids, features, modes, thresholds, left, right = ([] for _ in range(7))
    leaf_tree_ids, leaf_ids, leaf_values = [], [], []
    for tree_id, estimator in enumerate(model.estimators_):
        tree = estimator.tree_
        leaves = tree.children_left < 0
        leaf_nodes = np.flatnonzero(leaves)
        n = tree.node_count
        tree_ids.extend([tree_id] * n)
        node_ids.extend(range(n))
        features.extend(np.where(leaves, 0, tree.feature).tolist())
        modes.extend(np.where(leaves, "LEAF", "BRANCH_LEQ").tolist())
        # scikit-learn compares float32 features to double thresholds. Round
        # the thresholds down so the ONNX float32 comparison agrees at the split.
        values = tree.threshold.astype(np.float32)
        np.nextafter(values, np.float32(-np.inf), out=values, where=values > tree.threshold)
        thresholds.extend(np.where(leaves, 0, values).tolist())
        left.extend(np.where(leaves, 0, tree.children_left).tolist())
        right.extend(np.where(leaves, 0, tree.children_right).tolist())
        leaf_tree_ids.extend([tree_id] * len(leaf_nodes))
        leaf_ids.extend(leaf_nodes.tolist())
        leaf_values.extend(tree.value[leaf_nodes, 0, 0].tolist())

    forest = helper.make_node(
        "TreeEnsembleRegressor", ["features"], ["prediction"], domain="ai.onnx.ml",
        aggregate_function="AVERAGE", n_targets=1,
        nodes_treeids=tree_ids, nodes_nodeids=node_ids, nodes_featureids=features,
        nodes_modes=modes, nodes_values=thresholds, nodes_truenodeids=left, nodes_falsenodeids=right,
        target_treeids=leaf_tree_ids, target_nodeids=leaf_ids, target_ids=[0] * len(leaf_ids),
        target_weights=leaf_values,
    )
    graph = helper.make_graph(
        [forest], "random_forest",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", dim])],
        [helper.make_tensor_value_info("prediction", TensorProto.FLOAT, ["batch", 1])],
    )
    onnx.save_model(
        helper.make_model(
            graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", 1)],
        ),
        path,
    )
    features = np.random.default_rng(0).normal(size=(16, dim)).astype(np.float32)
    expected = model.predict(features).astype(np.float32).reshape(-1, 1)
    check_parity(path, {"features": features}, expected, path.stem, atol=1e-4, rtol=1e-5)


def export_bundle(egmof, out_dir: Path, property_name: str, property_unit: str) -> None:
    meta = build_metadata(egmof, property_name, property_unit)
    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".export-", dir=out_dir) as tmp:
        stage = Path(tmp)
        export_neural_graphs(egmof, stage, meta)
        if egmof.sk_model is not None:
            export_random_forest(egmof.sk_model, stage / "rf_model.onnx", egmof.prop2desc.dim)
        (stage / "metadata.json").write_text(json.dumps(meta, allow_nan=False), encoding="utf-8")

        for path in stage.iterdir():
            if path.name != "metadata.json":
                replace(path, out_dir / path.name)
        if egmof.sk_model is None:
            (out_dir / "rf_model.onnx").unlink(missing_ok=True)
        replace(stage / "metadata.json", out_dir / "metadata.json")
    print(f"[OK] Wrote model bundle to {out_dir}")


def main() -> None:
    args = _parse_args()
    egmof = EGMOF(
        load_pretrained_modules=True,
        prop2desc_ckpt_path=args.prop2desc_ckpt,
        prop2desc_config_path=args.prop2desc_config,
        skmodel_ckpt_dir=args.rf,
        accelerator="cpu",
        devices=1,
    )
    export_bundle(egmof, args.out, args.property_name, args.property_unit)


if __name__ == "__main__":
    main()
