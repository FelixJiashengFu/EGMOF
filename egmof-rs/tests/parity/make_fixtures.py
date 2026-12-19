"""Generate Python-vs-Rust parity fixtures for egmof-rs, from the ORIGINAL Python code.

Two fixture sets:

* ``grammar`` (small, committed as ``egmof-rs/tests/data/grammar_golden.json``):
  token sequences built from the real vocabulary and building-block library, plus
  systematic corruptions of them, together with the verdicts and names returned by the
  original ``egmof.desc2mof.utils.is_valid`` and ``decode_token2mof``.

* ``onnx`` (generated on the fly, not committed): tiny, randomly initialised
  ``Desc2MOF``, ``Prop2Desc`` and ``MOFEncoder`` models (the real classes), exported with
  the real ``scripts/export_onnx.py`` wrappers, a ``metadata.json`` written by the real
  ``export_onnx.build_metadata``, and the
  sequences that the original ``Decoder.generate_beam`` returns for random descriptors.
  A second decoder (``desc2mof_decoder_pad.onnx``) emits ``[PAD]`` more often and
  uses the legacy full-sequence output signature.
  ``cargo test --test parity`` replays the search through ONNX Runtime and must reproduce
  every sequence token for token. The same directory works as ``--models-dir``
  for a smoke run. The ``selection`` subdirectory uses a deterministic decoder
  and a fitted random forest to verify CSV output for a grammar-valid MOF.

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
import shutil
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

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
    import copy

    from egmof.desc2mof.model import Desc2MOF
    from egmof.mof2desc.model.model import MOFEncoder
    from egmof.prop2desc.model import Prop2Desc
    from egmof.prop2desc.scheduler import BetaScheduler
    from export_onnx import export_bundle, export_decoder

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    dim = 17  # Catch fixed 183-feature assumptions in export and Rust inference.
    cfg = {
        "hid_dim": 32, "num_heads": 4, "num_layers": 1, "dropout": 0.0, "feature_size": dim,
        "learning_rate": 1e-3, "warmup_steps": 0.1, "topo_size": 1286, "metal_node_size": 534,
        "metal_edge_size": 20, "selfies_size": 30, "cn_size": 11, "max_token_len": 512,
    }
    d2m = Desc2MOF(cfg).eval()
    dec = d2m.model
    probe_desc = torch.randn(16, dim, 1)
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
        desc = torch.randn(n, dim, 1, generator=g)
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
    rng = np.random.default_rng(seed)
    mean = rng.normal(size=dim).astype(np.float32)
    std = np.abs(rng.normal(1.0, 0.2, size=dim)).astype(np.float32)
    std[:5] = 0.0  # Like constant RAC columns, exercises the epsilon guard.
    scaler = {"mean": mean.tolist(), "std": std.tolist(), "target_mean": 15.0, "target_std": 7.5}
    p2d = Prop2Desc(in_channels=8, timestep=20, lr=1e-3, dim=dim, dim_mults=[1, 2],
                    condition="numeric", scaler_mode="standard", scaler_value=scaler).eval()
    p2d.scheduler = BetaScheduler(timestep=p2d.timestep, scheduler_mode="cosine")
    m2d = MOFEncoder(vocab_size=1885, target_dim=dim, d_model=32, nhead=4, num_layers=1,
                     dim_feedforward=64, mlp_hidden=32).eval()
    stub = types.SimpleNamespace(
        prop2desc=p2d,
        desc2mof=d2m,
        mof2desc=types.SimpleNamespace(model=m2d),
        _desc2mof_scaler=ds.Scaler(mean, std, 0.0, 1.0),
        _sk_scaler=None,
        _sk_feature_importances=None,
        sk_model=None,
    )
    export_bundle(stub, out_dir, "random-weights smoke test", "a.u.")
    export_decoder(dec_pad, out_dir / "desc2mof_decoder_pad.onnx", torch.randn(2, dim, 1), next_token_only=False)
    export_decoder(dec_pad, out_dir / "desc2mof_decoder_pad_kv.onnx", torch.randn(2, dim, 1), use_kv_cache=True)
    # Also export a legacy stateless encoder + decoder bundle for backward-compatibility tests.
    legacy_dir = out_dir / "legacy"
    legacy_dir.mkdir(exist_ok=True)
    for name in ("prop2desc_unet.onnx", "mof2desc_encoder.onnx", "metadata.json"):
        shutil.copyfile(out_dir / name, legacy_dir / name)
    from export_onnx import Desc2MOFEncoderWrapper

    legacy_enc = Desc2MOFEncoderWrapper(dec, include_cross_kv=False).eval()
    legacy_desc = torch.randn(2, dim, 1)
    torch.onnx.export(
        legacy_enc,
        (legacy_desc,),
        str(legacy_dir / "desc2mof_encoder.onnx"),
        input_names=["desc"],
        output_names=["memory"],
        dynamic_axes={"desc": {0: "batch"}, "memory": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    export_decoder(dec, legacy_dir / "desc2mof_decoder.onnx", legacy_desc, next_token_only=True, use_kv_cache=False)
    (out_dir / "beam_runs.json").write_text(json.dumps(runs))
    make_selection_bundle(stub, rng, out_dir)


def make_selection_bundle(stub, rng, out_dir: Path) -> None:
    """Run selection and property prediction on a known grammatical library MOF."""
    from sklearn.ensemble import RandomForestRegressor

    from export_onnx import build_metadata, export_random_forest

    golden_path = ROOT / "egmof-rs" / "tests" / "data" / "grammar_golden.json"
    cases = json.loads(golden_path.read_text())["cases"]
    case = min((case for case in cases if case["kind"] == "library" and case["valid"]),
               key=lambda case: len(case["tokens"]))
    tokens = case["tokens"][:case["tokens"].index(ds.EOS_TOKEN) + 1]
    vocab_size = stub.desc2mof.model.total_vocab_size

    class FixedSequenceDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("script", torch.tensor(tokens))

        def forward(self, memory, target_input):
            step = torch._shape_as_tensor(target_input)[1] - 1
            token = self.script[step.clamp_max(len(tokens) - 1)].expand(target_input.size(0))
            # Keep both decoder inputs in the exported signature.
            return torch.nn.functional.one_hot(token, vocab_size).float() * 20 + memory[:, 0, :1] * 0

    selection_dir = out_dir / "selection"
    selection_dir.mkdir(exist_ok=True)
    for name in ("prop2desc_unet.onnx", "desc2mof_encoder.onnx", "mof2desc_encoder.onnx"):
        shutil.copyfile(out_dir / name, selection_dir / name)
    dim = stub.prop2desc.dim
    memory = torch.randn(2, dim, stub.desc2mof.model.hid_dim)
    target = torch.full((2, 2), ds.SOS_TOKEN, dtype=torch.int64)
    torch.onnx.export(
        FixedSequenceDecoder().eval(), (memory, target), str(selection_dir / "desc2mof_decoder.onnx"),
        input_names=["memory", "target_input"], output_names=["logits"],
        dynamic_axes={"memory": {0: "batch"}, "target_input": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    train_x = rng.normal(size=(32, dim)).astype(np.float32)
    forest = RandomForestRegressor(n_estimators=5, max_depth=3, random_state=0).fit(train_x, train_x[:, 0])
    sk_scaler = ds.Scaler(
        rng.normal(size=dim).astype(np.float32), rng.uniform(0.5, 1.5, dim).astype(np.float32), 9.0, 2.5,
    )
    stub._sk_scaler = sk_scaler
    stub._sk_feature_importances = forest.feature_importances_
    stub.sk_model = forest
    meta = build_metadata(stub, "selection fixture", "a.u.")
    (selection_dir / "metadata.json").write_text(json.dumps(meta, allow_nan=False))
    export_random_forest(forest, selection_dir / "rf_model.onnx", dim)
    ids = torch.tensor([tokens[:-1]])
    with torch.no_grad():
        scaled_desc = stub.mof2desc.model(ids, torch.ones_like(ids)).numpy()
    raw_desc = stub._desc2mof_scaler.decode(scaled_desc)
    prediction = sk_scaler.decode_target(forest.predict(sk_scaler.encode(raw_desc)))[0]
    expected = {"filename": case["name"], "pred_value": float(prediction)}
    (selection_dir / "expected.json").write_text(json.dumps(expected))
    print(f"[OK] selection fixture for {case['name']}: expected property {prediction:.6f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["grammar", "onnx"])
    p.add_argument("out_dir", type=Path)
    a = p.parse_args()
    (make_grammar if a.what == "grammar" else make_onnx)(a.out_dir)


if __name__ == "__main__":
    main()
