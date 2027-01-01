"""CPU benchmark comparing fixed 512-token padding vs dynamic padding for MOFEncoder."""

from __future__ import annotations

import argparse
import time

import torch

from egmof.desc2mof import EOS_TOKEN, PAD_TOKEN, SOS_TOKEN
from egmof.mof2desc.model.dataset import Desc2MOFOutputDataset
from egmof.mof2desc.model.model import MOFEncoder


def _attention_matrix_bytes(batch_size: int, nhead: int, seq_len: int, use_cls: bool = True) -> int:
    width = seq_len + (1 if use_cls else 0)
    return batch_size * nhead * width * width * 4  # float32


def _bench_forward(
    encoder: MOFEncoder,
    token_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    warmup: int,
    iters: int,
) -> tuple[float, torch.Tensor]:
    with torch.no_grad():
        for _ in range(warmup):
            _ = encoder(token_ids, attention_mask)
        t0 = time.perf_counter()
        out = None
        for _ in range(iters):
            out = encoder(token_ids, attention_mask)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters
    assert out is not None
    return elapsed_ms, out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark fixed 512-token padding vs dynamic padding on CPU for MOFEncoder."
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dim-feedforward", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    encoder = MOFEncoder(
        vocab_size=args.vocab_size,
        target_dim=183,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=0.0,
        pad_token_id=PAD_TOKEN,
        max_len=args.max_len,
        use_cls_token=True,
        mlp_hidden=args.d_model,
        mlp_dropout=0.0,
    ).eval()

    # Create synthetic variable-length sequences up to args.seq_len
    min_token = max(PAD_TOKEN, SOS_TOKEN, EOS_TOKEN) + 1
    lengths = torch.randint(
        max(4, args.seq_len // 2), args.seq_len + 1, (args.batch_size,)
    ).tolist()
    lengths[0] = args.seq_len
    raw_seqs = [
        [SOS_TOKEN]
        + torch.randint(min_token, args.vocab_size, (length,)).tolist()
        + [EOS_TOKEN]
        for length in lengths
    ]
    dummy_x = torch.zeros((args.batch_size, 183), dtype=torch.float32)

    ds_dyn = Desc2MOFOutputDataset(raw_seqs, dummy_x, max_len=args.max_len)
    dyn_ids, dyn_mask = ds_dyn.token_ids, ds_dyn.attention_mask
    dyn_len = dyn_ids.shape[1]

    pad_extra = args.max_len - dyn_len
    fixed_ids = torch.cat(
        [dyn_ids, torch.full((args.batch_size, pad_extra), PAD_TOKEN, dtype=torch.long)],
        dim=1,
    )
    fixed_mask = torch.cat(
        [dyn_mask, torch.zeros((args.batch_size, pad_extra), dtype=torch.long)],
        dim=1,
    )

    fixed_ms, out_fixed = _bench_forward(encoder, fixed_ids, fixed_mask, args.warmup, args.iters)
    dyn_ms, out_dyn = _bench_forward(encoder, dyn_ids, dyn_mask, args.warmup, args.iters)

    fixed_attn_mb = _attention_matrix_bytes(args.batch_size, args.nhead, args.max_len) / (1024**2)
    dyn_attn_mb = _attention_matrix_bytes(args.batch_size, args.nhead, dyn_len) / (1024**2)
    max_abs_diff = (out_fixed - out_dyn).abs().max().item()
    allclose = torch.allclose(out_fixed, out_dyn, atol=1e-5)

    print(f"MOFEncoder CPU benchmark (B={args.batch_size}, dynamic T={dyn_len} vs fixed T={args.max_len})")
    print(f"  Fixed   (T={args.max_len:>3d}): {fixed_ms:8.2f} ms/iter | attn tensor: {fixed_attn_mb:7.2f} MiB")
    print(f"  Dynamic (T={dyn_len:>3d}): {dyn_ms:8.2f} ms/iter | attn tensor: {dyn_attn_mb:7.2f} MiB")
    print(f"  Speedup         : {fixed_ms / dyn_ms:.2f}x")
    print(f"  Attn mem savings: {fixed_attn_mb / dyn_attn_mb:.2f}x")
    print(f"  Max abs diff    : {max_abs_diff:.2e} (torch.allclose={allclose})")

    if not allclose:
        raise SystemExit("Output equivalence check failed!")


if __name__ == "__main__":
    main()
