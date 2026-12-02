"""Generate Python-vs-Rust parity fixtures for egmof-rs, from the ORIGINAL Python code.

Two fixture sets:

* ``grammar`` (small, committed as ``egmof-rs/tests/data/grammar_golden.json``):
  token sequences built from the real vocabulary and building-block library, plus
  systematic corruptions of them, together with the verdicts and names returned by the
  original ``egmof.desc2mof.utils.is_valid`` and ``decode_token2mof``. Needs torch only
  because importing ``egmof`` does; no checkpoints.

* ``onnx`` (generated on the fly, not committed): tiny, randomly initialised
  ``Desc2MOF``, ``Prop2Desc`` and ``MOFEncoder`` models (the real classes), exported with
  the real ``scripts/export_onnx.py`` wrappers, a ``metadata.json`` written by the real
  ``export_onnx.build_metadata``, and the
  sequences that the original ``Decoder.generate_beam`` returns for random descriptors.
  A second decoder (``desc2mof_decoder_pad.onnx``), identical except for a bias towards
  ``[PAD]``, covers live beams that emit ``[PAD]``.
  ``cargo test --test parity`` replays the search through ONNX Runtime and must reproduce
  every sequence token for token; the same directory also works as ``--models-dir`` for
  an ``egmof-rs generate`` smoke run. That run only checks that every stage runs: random
  weights give no grammar-valid MOF, and there is no ``rf_model.onnx``, so the RF stage
  and the rows of passing MOFs are not exercised.

Usage (from the repository root)::

    python egmof-rs/tests/parity/make_fixtures.py grammar egmof-rs/tests/data
    python egmof-rs/tests/parity/make_fixtures.py onnx    /tmp/egmof-parity
    cd egmof-rs
    EGMOF_PARITY_DIR=/tmp/egmof-parity cargo test --release --test parity
    cargo run --release -- generate --models-dir /tmp/egmof-parity --num-samples 4 --steps 5
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

# Importing `egmof` pulls in the descriptor pipeline (molSimplify, Zeo++); stub it out,
# exactly as scripts/export_onnx.py does.
_stub = types.ModuleType("egmof.descriptors.get_all_descriptors")
_stub.get_all_descriptors = None
sys.modules.setdefault("egmof.descriptors.get_all_descriptors", _stub)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from egmof.desc2mof import dataset as ds  # noqa: E402
from egmof.desc2mof.utils import decode_token2mof, is_valid  # noqa: E402

VOCAB_FILES = ["topology.txt", "metal_node.txt", "metal_edge.txt", "selfies.txt", "cn.txt"]


def _ranges() -> dict[str, int]:
    """Token-id ranges, computed the way Desc2MOF/Decoder.__init__ computes them."""
    data = ROOT / "src" / "egmof" / "desc2mof" / "data"
    sizes = [len((data / f).read_text().split()) for f in VOCAB_FILES]
    start = 4
    out: dict[str, int] = {}
    for name, size in zip(["topo", "node", "edge", "selfies", "cn"], sizes):
        out[f"{name}_start"], out[f"{name}_end"] = start, start + size
        start += size
    return out


def build_metadata(dim: int = 2) -> dict:
    """metadata.json subset with the real vocabulary/grammar and dummy scalers."""
    import pickle

    data = ROOT / "src" / "egmof" / "desc2mof" / "data"
    with open(data / "mof_topo_cn_dict.pkl", "rb") as f:
        topo_cn_raw = pickle.load(f)
    enc = ds.MOF_ENCODE_DICT
    vocab_size = max(enc.values()) + 1
    dummy = {"mode": "standard", "mean": [0.0] * dim, "std": [1.0] * dim, "target_mean": 0.0, "target_std": 1.0}
    return {
        "vocab_size": vocab_size,
        "vocab_decode": [ds.MOF_DECODE_DICT.get(i, "") for i in range(vocab_size)],
        "special_tokens": {"pad": ds.PAD_TOKEN, "sos": ds.SOS_TOKEN, "eos": ds.EOS_TOKEN, "sep": ds.SEP_TOKEN},
        "ranges": _ranges(),
        "lr_token_id": enc["[Lr]"],
        "topo_cn_dict": {
            str(enc[k]): [int(x) for x in v[0]] + [2] * int(v[1]) for k, v in topo_cn_raw.items() if k in enc
        },
        "bb_cn_dict": {str(enc[k]): int(v) for k, v in ds.bb_cn_dict.items() if k in enc},
        "desc2mof_mean": [0.0] * dim,
        "desc2mof_std": [1.0] * dim,
        "prop2desc_scaler": dummy,
        "sk_scaler": dummy,
        "feature_importances": [1.0] * dim,
        "diffusion": {"timestep": 10, "scheduler_mode": "linear", "beta_start": 1e-4, "beta_end": 0.02, "padded_dim": dim},
        "bb2selfies": {str(k): str(v) for k, v in ds.bb2selfies.items()},
        "selfies2bb": {str(k): str(v) for k, v in ds.selfies2bb.items()},
    }


# ----------------------------------------------------------------------------- grammar


def _random_mof(rng: random.Random, topo_cn: dict, by_cn: dict[int, list[str]]) -> list[int] | None:
    enc = ds.MOF_ENCODE_DICT
    topo = rng.choice(sorted(topo_cn))
    node_cns, n_edge = topo_cn[topo]
    names = []
    for cn in [int(x) for x in node_cns] + [2] * int(n_edge):
        pool = by_cn.get(cn)
        if not pool:
            return None
        names.append(rng.choice(pool))
    toks = [topo]
    for bb in names:
        toks += ds.bb2tkn(bb, enc)
    return [enc[t] for t in toks]


def make_grammar(out_dir: Path, n_base: int = 40, seed: int = 0) -> None:
    import pickle

    rng = random.Random(seed)
    # Cases 9-11 draw from their own stream so that cases 1-8 stay byte-identical.
    rng2 = random.Random(seed + 1)
    data = ROOT / "src" / "egmof" / "desc2mof" / "data"
    with open(data / "mof_topo_cn_dict.pkl", "rb") as f:
        topo_cn = {k: v for k, v in pickle.load(f).items() if k in ds.MOF_ENCODE_DICT}
    by_cn: dict[int, list[str]] = {}
    for bb, cn in ds.bb_cn_dict.items():
        if bb in ds.MOF_ENCODE_DICT or bb in ds.bb2selfies:
            by_cn.setdefault(int(cn), []).append(bb)
    for v in by_cn.values():
        v.sort()

    enc = ds.MOF_ENCODE_DICT
    r = _ranges()
    sep, eos, pad = ds.SEP_TOKEN, ds.EOS_TOKEN, ds.PAD_TOKEN
    lr = enc["[Lr]"]
    selfies_ids = list(range(r["selfies_start"], r["selfies_end"]))
    node_ids = list(range(r["node_start"], r["node_end"]))

    cases: list[tuple[str, list[int]]] = []
    while len([c for c in cases if c[0] == "library"]) < n_base:
        seq = _random_mof(rng, topo_cn, by_cn)
        if seq is None:
            continue
        cases.append(("library", seq + [eos] + [pad] * 3))
        segs = [i for i, t in enumerate(seq) if t == sep]
        # 1. drop the last segment
        if len(segs) >= 2:
            cases.append(("drop_segment", seq[: segs[-2] + 1] + [eos]))
        # 2. extra [SEP] (empty segment must be ignored)
        cases.append(("double_sep", seq[: segs[0] + 1] + [sep] + seq[segs[0] + 1 :] + [eos]))
        # 3. swap a single-token node for a random node (CN may mismatch)
        singles = [i for i in range(1, len(seq)) if r["node_start"] <= seq[i] < r["edge_end"]]
        if singles:
            s = seq.copy()
            s[rng.choice(singles)] = rng.choice(node_ids)
            cases.append(("swap_bb", s + [eos]))
        # 4. first token is not a topology
        cases.append(("bad_topology", [rng.choice(node_ids)] + seq[1:] + [eos]))
        # 5. truncated to 64 tokens (the old egmof-rs default max_len)
        if len(seq) > 64:
            cases.append(("truncated_64", seq[:64]))
        # 6. SELFIES segment: remove one [Lr]
        lrs = [i for i, t in enumerate(seq) if t == lr]
        if lrs:
            s = seq.copy()
            del s[rng.choice(lrs)]
            cases.append(("lr_removed", s + [eos]))
        # 7. SELFIES segment: mutate a non-[Lr] symbol (keeps the [Lr] count; round trip may fail)
        sf = [i for i, t in enumerate(seq) if r["selfies_start"] <= t < r["selfies_end"] and t != lr]
        if sf:
            s = seq.copy()
            s[rng.choice(sf)] = rng.choice([t for t in selfies_ids if t != lr])
            cases.append(("selfies_mutated", s + [eos]))
        # 8. CN tokens are ignored by the grammar: replace them all by [CN_2]
        cn2 = enc["[CN_2]"]
        cases.append(("cn_relabel", [cn2 if r["cn_start"] <= t < r["cn_end"] else t for t in seq] + [eos]))
        # 9. a single-token slot holds a SELFIES symbol, which is not a building block
        if singles:
            s = seq.copy()
            s[rng2.choice(singles)] = rng2.choice(selfies_ids)
            cases.append(("unknown_bb", s + [eos]))
        # 10. a node token inside a SELFIES segment (Rust: NonSelfiesToken; Python: SELFIES failure)
        if sf:
            s = seq.copy()
            s.insert(rng2.choice(sf), rng2.choice(node_ids))
            cases.append(("foreign_in_linker", s + [eos]))
        # 11. [SOS] after position 0: Python keeps it as an ordinary token, so Rust must too
        s = seq.copy()
        s.insert(rng2.randint(1, len(seq)), ds.SOS_TOKEN)
        cases.append(("stray_sos", s + [eos]))
    cases.append(("empty", [eos, pad, pad]))
    cases.append(("only_topology", [enc["pcu"], eos]))

    seqs = [c[1] for c in cases]
    valid, logs = is_valid(seqs, sep)
    names = decode_token2mof(seqs)
    out = []
    fail_iter = iter(logs)
    for (kind, seq), ok, name in zip(cases, valid, names):
        reason = "" if ok else next(fail_iter)[1]
        out.append({"kind": kind, "tokens": seq, "valid": bool(ok), "reason": reason, "name": str(name)})

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "grammar_golden.json"
    path.write_text(json.dumps({"metadata": build_metadata(), "cases": out}, separators=(",", ":")))
    kinds: dict[str, list[int]] = {}
    for c in out:
        kinds.setdefault(c["kind"], [0, 0])[0 if c["valid"] else 1] += 1
    print(f"[OK] {path} ({path.stat().st_size / 1e3:.0f} KB, {len(out)} cases)")
    for k, (v, iv) in sorted(kinds.items()):
        print(f"     {k:16s} valid={v:4d} invalid={iv:4d}")


# ----------------------------------------------------------------------------- beam


def make_onnx(out_dir: Path, seed: int = 0) -> None:
    import onnxruntime as ort

    from egmof.desc2mof.model import Desc2MOF
    from egmof.mof2desc.model.model import MOFEncoder
    from egmof.prop2desc.model import Prop2Desc
    from egmof.desc2mof.dataset import Scaler as Desc2MOFScaler
    from export_onnx import (
        Desc2MOFDecoderWrapper,
        Desc2MOFEncoderWrapper,
        MOF2DescWrapper,
        Prop2DescWrapper,
        build_metadata as export_metadata,
    )

    import copy

    torch.manual_seed(seed)
    cfg = {
        "hid_dim": 32, "num_heads": 4, "num_layers": 1, "dropout": 0.0, "feature_size": 183,
        "learning_rate": 1e-3, "warmup_steps": 0.1, "topo_size": 1286, "metal_node_size": 534,
        "metal_edge_size": 20, "selfies_size": 30, "cn_size": 11, "max_token_len": 512,
    }
    dec = Desc2MOF(cfg).model.eval()
    probe_desc = torch.randn(16, 183, 1)
    probe_tgt = torch.randint(4, 1885, (16, 24))
    probe_tgt[:, 0] = ds.SOS_TOKEN

    def argmax_shift(model: torch.nn.Module, token: int, share: float) -> torch.Tensor:
        """Bias that makes `token` the arg-max in about `share` of random decoding states."""
        mem = model.encoder(model.pos_encoder(probe_desc))
        h = model.decoder(model.pos_decoder(model.token_embedding(probe_tgt)), mem,
                          tgt_mask=torch.triu(torch.full((24, 24), float("-inf")), diagonal=1))
        logits = model.output_head(h).reshape(-1, model.total_vocab_size)
        others = logits.clone()
        others[:, token] = -float("inf")
        return torch.quantile(others.max(dim=1).values - logits[:, token], share)

    with torch.no_grad():
        # Untrained heads give nearly uniform logits; sharpen them so beams are well separated
        # and float32 rounding (torch vs ONNX Runtime) cannot reorder candidates.
        dec.output_head.weight.mul_(8.0)
        # Random cross-attention barely moves the logits, so without this most samples decode
        # to identical beams and per-sample bugs (wrong memory row, length off by a constant)
        # go unseen. Scaling it makes the descriptor matter.
        for layer in dec.decoder.decoder.layers:
            layer.multihead_attn.out_proj.weight.mul_(10.0)
        # Make EOS the arg-max in ~4% of decoding states, so that beams finish at different
        # lengths (exercises EOS locking and, with GNMT, the length penalty).
        dec.output_head.bias[ds.EOS_TOKEN] += argmax_shift(dec, ds.EOS_TOKEN, 0.04)
        # A second decoder, identical except that [PAD] is the arg-max in ~10% of states, so
        # that live beams emit [PAD]. Exercises the PAD key mask and the read of Python's
        # next_logits at index (number of non-PAD tokens - 1), which is not the rightmost
        # non-PAD position once a PAD sits mid-row; a trained model rarely gets there.
        dec_pad = copy.deepcopy(dec).eval()
        dec_pad.output_head.bias[ds.PAD_TOKEN] += argmax_shift(dec_pad, ds.PAD_TOKEN, 0.10)

    out_dir.mkdir(parents=True, exist_ok=True)
    enc_path = out_dir / "desc2mof_encoder.onnx"
    enc_w = Desc2MOFEncoderWrapper(dec).eval()
    desc_dummy = torch.randn(2, 183, 1)
    with torch.no_grad():
        mem = enc_w(desc_dummy)
    torch.onnx.export(enc_w, (desc_dummy,), str(enc_path), input_names=["desc"], output_names=["memory"],
                      dynamic_axes={"desc": {0: "batch"}, "memory": {0: "batch"}}, opset_version=17, dynamo=False)
    tgt_dummy = torch.tensor([[1, 10, 1875, 0], [1, 20, 0, 1876]])
    for model, fname in [(dec, "desc2mof_decoder.onnx"), (dec_pad, "desc2mof_decoder_pad.onnx")]:
        dec_w = Desc2MOFDecoderWrapper(model).eval()
        torch.onnx.export(dec_w, (mem, tgt_dummy), str(out_dir / fname), input_names=["memory", "target_input"],
                          output_names=["logits"],
                          dynamic_axes={"memory": {0: "batch"}, "target_input": {0: "batch", 1: "seq"},
                                        "logits": {0: "batch", 1: "seq"}}, opset_version=17, dynamo=False)
        # Sanity: the exported decoder reproduces the module's logits (dummy rows contain PAD).
        sess = ort.InferenceSession(str(out_dir / fname), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            ref = dec_w(mem, tgt_dummy).numpy()
        got = sess.run(None, {"memory": mem.numpy(), "target_input": tgt_dummy.numpy()})[0]
        print(f"[PARITY] {fname} max|diff| = {np.abs(ref - got).max():.2e}")

    runs, stats = [], []
    g = torch.Generator().manual_seed(seed + 1)
    for name, model, fname, n, k, temp, max_len, alpha in [
        ("default_k5", dec, "desc2mof_decoder.onnx", 6, 5, 1.0, 96, 0.0),
        ("gnmt_k3", dec, "desc2mof_decoder.onnx", 4, 3, 1.0, 96, 0.6),
        ("gnmt_strong_k5", dec, "desc2mof_decoder.onnx", 8, 5, 1.3, 64, 2.0),
        ("hot_k4", dec, "desc2mof_decoder.onnx", 4, 4, 1.7, 64, 0.0),
        ("k1_greedy", dec, "desc2mof_decoder.onnx", 6, 1, 1.0, 48, 0.0),
        ("capped_k3", dec, "desc2mof_decoder.onnx", 3, 3, 1.0, 5, 0.0),
        ("pad_k3", dec_pad, "desc2mof_decoder_pad.onnx", 4, 3, 1.0, 40, 0.0),
        ("pad_gnmt_k5", dec_pad, "desc2mof_decoder_pad.onnx", 6, 5, 1.0, 40, 2.0),
    ]:
        desc = torch.randn(n, 183, 1, generator=g)
        with torch.no_grad():
            seqs, raw, final, lens = model.generate_beam(
                desc, beam_width=k, temperature=temp, max_token_len=max_len,
                use_gnmt_length_penalty=alpha > 0, length_penalty_alpha=alpha if alpha > 0 else 0.6,
            )
        runs.append({
            "name": name, "decoder": fname, "num_samples": n, "beam_width": k, "temperature": temp,
            "max_len": max_len, "length_penalty_alpha": alpha,
            "desc": desc.reshape(-1).tolist(),
            "expected": seqs.reshape(n * k, -1).tolist(),
            "raw_scores": raw.reshape(-1).tolist(),
        })
        flat = seqs.reshape(n * k, -1).tolist()
        bodies = [s[: s.index(ds.EOS_TOKEN)] if ds.EOS_TOKEN in s else s for s in flat]
        finished = sum(1 for s in flat if ds.EOS_TOKEN in s)
        # Python only right-pads after an early stop, when every beam already ended with EOS,
        # so any [PAD] before the first EOS (or in a beam without EOS) was emitted by a live beam.
        body_pad = sum(b.count(ds.PAD_TOKEN) for b in bodies)
        distinct = len({tuple(map(tuple, flat[i * k : (i + 1) * k])) for i in range(n)})
        stats.append((name, n, finished, body_pad, distinct))
        print(f"     {name:14s} beams={n * k:3d} finished_with_eos={finished:3d} "
              f"pad_in_body={body_pad:4d} distinct_samples={distinct}/{n}")
    # Guard against degenerate fixtures that would let real bugs through unnoticed.
    assert sum(st[2] for st in stats) > 0, "no beam finished with EOS"
    assert sum(st[3] for st in stats if st[0].startswith("pad_")) > 0, "no live beam emitted [PAD]"
    # Greedy decoding of random weights picks the same tokens whatever the descriptor, so the
    # per-sample check applies to the beam runs (k > 1), which cover per-sample bookkeeping.
    for (name, n, _, _, distinct), run in zip(stats, runs):
        if n > 1 and run["beam_width"] > 1:
            assert distinct > 1, f"{name}: every sample decoded to the same beams"
    # --- tiny Prop2Desc and MOF2Desc so the directory is a complete --models-dir -------
    rng = np.random.default_rng(seed)
    mean = rng.normal(size=183).tolist()
    std = np.abs(rng.normal(1.0, 0.2, size=183))
    std[:5] = 0.0  # like the 27 constant RAC columns: exercises the eps guard
    scaler = {"mean": mean, "std": std.tolist(), "target_mean": 15.0, "target_std": 7.5}
    p2d = Prop2Desc(in_channels=8, timestep=20, lr=1e-3, dim=183, dim_mults=[1, 2],
                    condition="numeric", scaler_mode="standard", scaler_value=scaler).eval()
    p2d_w = Prop2DescWrapper(p2d.model).eval()
    x_dummy, t_dummy = torch.randn(2, 2, 184), torch.tensor([10, 3])
    torch.onnx.export(p2d_w, (x_dummy, t_dummy), str(out_dir / "prop2desc_unet.onnx"), input_names=["x", "t"],
                      output_names=["noise_pred"],
                      dynamic_axes={"x": {0: "batch"}, "t": {0: "batch"}, "noise_pred": {0: "batch"}},
                      opset_version=17, dynamo=False)
    m2d = MOFEncoder(vocab_size=1885, target_dim=183, d_model=32, nhead=4, num_layers=1,
                     dim_feedforward=64, mlp_hidden=32).eval()
    m2d_w = MOF2DescWrapper(m2d).eval()
    ids = torch.tensor([[10, 1875, 1300, 3, 0], [20, 1876, 1301, 3, 1825]])
    torch.onnx.export(m2d_w, (ids, (ids != 0).long()), str(out_dir / "mof2desc_encoder.onnx"),
                      input_names=["input_ids", "attention_mask"], output_names=["desc_pred"],
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                    "desc_pred": {0: "batch"}}, opset_version=17, dynamo=False)

    # metadata.json comes from the real export script, so CI exercises it too.
    stub = types.SimpleNamespace(
        prop2desc=p2d,
        desc2mof=types.SimpleNamespace(model=dec),
        _desc2mof_scaler=Desc2MOFScaler(mean, std.tolist(), 0.0, 1.0),
        _sk_scaler=Desc2MOFScaler(mean, std.tolist(), scaler["target_mean"], scaler["target_std"]),
        _sk_feature_importances=rng.dirichlet(np.ones(183)).tolist(),
    )
    meta = export_metadata(stub, "random-weights smoke test", "a.u.")
    (out_dir / "metadata.json").write_text(json.dumps(meta))
    (out_dir / "beam_runs.json").write_text(json.dumps(runs))
    print(f"[OK] ONNX fixtures (encoder, decoder, prop2desc, mof2desc, metadata) in {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["grammar", "onnx"])
    p.add_argument("out_dir", type=Path)
    a = p.parse_args()
    (make_grammar if a.what == "grammar" else make_onnx)(a.out_dir)


if __name__ == "__main__":
    main()
