from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .dataset import (
    CN_IDS,
    EOS_TOKEN,
    MOF_DECODE_DICT,
    MOF_ENCODE_DICT,
    PAD_TOKEN,
    SEP_TOKEN,
)
from .utils import bb_cn_dict, topo_cn_dict

_DEFAULT_COMB_META = None

_METRIC_SUFFIXES = ("", "_top1", "_top5")
_RATIO_SPEC: tuple[tuple[str, str, str, bool], ...] = (
    ("token_acc", "token_correct", "token_total", True),
    ("all_correct", "all_correct", "batch_size", True),
    ("topo_acc", "topo_correct", "topo_total", False),
    ("node_acc", "node_correct", "node_total", False),
    ("edge_acc", "edge_correct", "edge_total", False),
    ("selfies_acc", "selfies_correct", "selfies_total", False),
    ("cn_acc", "cn_correct", "cn_total", False),
    ("node_all_acc", "node_all_correct", "node_all_total", False),
    ("edge_all_acc", "edge_all_correct", "edge_all_total", False),
)

TEST_BASE_TOTAL_KEYS: tuple[str, ...] = (
    "test_loss",
    "batch_size",
    "token_total",
    "topo_total",
    "node_total",
    "edge_total",
    "selfies_total",
    "cn_total",
    "node_all_total",
    "edge_all_total",
)

TEST_AGGREGATE_KEYS: tuple[str, ...] = TEST_BASE_TOTAL_KEYS + tuple(
    f"{num_key}{suffix}"
    for suffix in _METRIC_SUFFIXES
    for _, num_key, _, _ in _RATIO_SPEC
)


@dataclass(frozen=True)
class VocabRanges:
    """Contiguous token ID ranges for each MOF token category."""

    topo_start: int
    topo_end: int
    node_start: int
    node_end: int
    edge_start: int
    edge_end: int
    selfies_start: int
    selfies_end: int
    cn_start: int
    cn_end: int


def _build_combination_mask_metadata(
    total_vocab_size: int,
    topo_start: int,
    topo_end: int,
    selfies_start: int,
    selfies_end: int,
    pad_token: int = PAD_TOKEN,
    sep_token: int = SEP_TOKEN,
    eos_token: int = EOS_TOKEN,
) -> tuple[torch.Tensor, dict[int, int], dict[int, int], dict[int, int]]:
    """Build valid-token mask table and CN lookup dictionaries for combination loss."""
    cn_id_to_val: dict[int, int] = {}
    for cn_id in CN_IDS:
        tkn = MOF_DECODE_DICT[cn_id]
        cn_id_to_val[cn_id] = int(tkn.split("_")[-1][:-1])

    all_cns = sorted(set(cn_id_to_val.values()) | set(bb_cn_dict.values()))

    rows: list[torch.Tensor] = []
    # Row 0: PAD / fallback (all tokens valid -> zero penalty)
    rows.append(torch.ones(total_vocab_size, dtype=torch.bool))

    # Row 1: Topology position
    topo_mask = torch.zeros(total_vocab_size, dtype=torch.bool)
    topo_mask[topo_start:topo_end] = True
    rows.append(topo_mask)

    # Row 2: [SEP] position
    sep_mask = torch.zeros(total_vocab_size, dtype=torch.bool)
    sep_mask[sep_token] = True
    rows.append(sep_mask)

    # Row 3: [EOS] position
    eos_mask = torch.zeros(total_vocab_size, dtype=torch.bool)
    eos_mask[eos_token] = True
    rows.append(eos_mask)

    cn_row_idx: dict[int, int] = {}
    bb_row_idx: dict[int, int] = {}

    for cn_val in all_cns:
        cn_token = f"[CN_{cn_val}]"
        cn_row = torch.zeros(total_vocab_size, dtype=torch.bool)
        if cn_token in MOF_ENCODE_DICT:
            cn_row[MOF_ENCODE_DICT[cn_token]] = True
        else:
            cn_row[:] = True
        cn_row_idx[cn_val] = len(rows)
        rows.append(cn_row)

        bb_row = torch.zeros(total_vocab_size, dtype=torch.bool)
        bb_row[selfies_start:selfies_end] = True
        for tok_id, tok_cn in bb_cn_dict.items():
            if tok_cn == cn_val and 0 <= tok_id < total_vocab_size:
                bb_row[tok_id] = True
        bb_row_idx[cn_val] = len(rows)
        rows.append(bb_row)

    mask_table = torch.stack(rows, dim=0)
    return mask_table, cn_id_to_val, cn_row_idx, bb_row_idx


def _default_vocab_bounds() -> tuple[int, int, int, int, int]:
    """Infer default vocab bounds directly from ``MOF_ENCODE_DICT`` and ``topo_cn_dict``."""
    total_vocab = len(MOF_ENCODE_DICT)
    topo_start = 4
    topo_end = topo_start + len(topo_cn_dict)
    cn_start = min(CN_IDS)
    selfies_tokens = [
        idx
        for name, idx in MOF_ENCODE_DICT.items()
        if idx >= topo_end
        and idx < cn_start
        and name.startswith("[")
        and name.endswith("]")
    ]
    selfies_start = min(selfies_tokens)
    selfies_end = max(selfies_tokens) + 1
    return total_vocab, topo_start, topo_end, selfies_start, selfies_end


def cal_combination_loss(
    logits: torch.Tensor,
    target_output: torch.Tensor,
    *,
    mask_table: torch.Tensor | None = None,
    cn_id_to_val: dict[int, int] | None = None,
    cn_row_idx: dict[int, int] | None = None,
    bb_row_idx: dict[int, int] | None = None,
    pad_token: int = PAD_TOKEN,
    sep_token: int = SEP_TOKEN,
    eos_token: int = EOS_TOKEN,
) -> torch.Tensor:
    """Compute structural combination penalty over invalid token probabilities.

    Implements:
        L_comb = (1 / B) * sum_i sum_t sum_{v not in V_{i,t}} p_{i,t,v}
    using ``mof_topo_cn_dict.pkl`` and ``bb_cn_dict.pkl`` to determine the
    valid token set ``V_{i,t}`` for the ground-truth topology and CN segment.
    """
    global _DEFAULT_COMB_META
    if (
        mask_table is None
        or cn_id_to_val is None
        or cn_row_idx is None
        or bb_row_idx is None
    ):
        if _DEFAULT_COMB_META is None:
            total_vocab, topo_start, topo_end, selfies_start, selfies_end = (
                _default_vocab_bounds()
            )
            _DEFAULT_COMB_META = _build_combination_mask_metadata(
                total_vocab_size=total_vocab,
                topo_start=topo_start,
                topo_end=topo_end,
                selfies_start=selfies_start,
                selfies_end=selfies_end,
                pad_token=pad_token,
                sep_token=sep_token,
                eos_token=eos_token,
            )
        mask_table, cn_id_to_val, cn_row_idx, bb_row_idx = _DEFAULT_COMB_META

    bsz, seq_len = target_output.shape
    row_indices = torch.zeros((bsz, seq_len), dtype=torch.long)

    target_cpu = target_output.detach().cpu().tolist()
    for i, seq in enumerate(target_cpu):
        topo_id = seq[0]
        if topo_id == pad_token:
            continue
        row_indices[i, 0] = 1  # topology token

        if topo_id in topo_cn_dict:
            node_cns_arr, edge_count = topo_cn_dict[topo_id]
            expected_cns = [int(x) for x in node_cns_arr] + [2] * int(edge_count)
        else:
            expected_cns = []

        seg_idx = 0
        for t in range(1, seq_len):
            tok = seq[t]
            if tok == pad_token:
                break
            if tok == eos_token:
                row_indices[i, t] = 3
                break
            if tok == sep_token:
                row_indices[i, t] = 2
                seg_idx += 1
                continue

            if tok in cn_id_to_val:
                exp_cn = (
                    expected_cns[seg_idx]
                    if seg_idx < len(expected_cns)
                    else cn_id_to_val[tok]
                )
                row_indices[i, t] = cn_row_idx.get(exp_cn, 0)
            else:
                exp_cn = (
                    expected_cns[seg_idx]
                    if seg_idx < len(expected_cns)
                    else bb_cn_dict.get(tok)
                )
                row_indices[i, t] = (
                    bb_row_idx.get(exp_cn, 0) if exp_cn is not None else 0
                )

    mask_table_dev = mask_table.to(logits.device)
    row_indices = row_indices.to(logits.device)
    invalid_mask = ~mask_table_dev[row_indices]
    probs = F.softmax(logits, dim=-1)
    return (probs * invalid_mask.to(probs.dtype)).sum(dim=(1, 2)).mean()


def topk_token_metrics(
    logits: torch.Tensor,
    target_output: torch.Tensor,
    pad_token: int,
    k: int = 5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute top-k token and sequence accuracy metrics ignoring PAD positions."""
    with torch.no_grad():
        mask = target_output != pad_token
        topk_idx = logits.topk(k, dim=-1).indices
        correct_topk = (topk_idx == target_output.unsqueeze(-1)).any(dim=-1) & mask
        tok_acc_topk = correct_topk.sum().float() / mask.sum().float().clamp_min(1)
        seq_all_topk = (correct_topk | ~mask).all(dim=1).float().mean()
    return tok_acc_topk, seq_all_topk, correct_topk, mask


def build_class_masks(
    target_output: torch.Tensor,
    mask: torch.Tensor,
    vocab_ranges: VocabRanges,
) -> dict[str, torch.Tensor]:
    """Build boolean masks for topology, node, edge, SELFIES, and CN tokens."""
    return {
        "topo": (target_output >= vocab_ranges.topo_start)
        & (target_output < vocab_ranges.topo_end)
        & mask,
        "node": (target_output >= vocab_ranges.node_start)
        & (target_output < vocab_ranges.node_end)
        & mask,
        "edge": (target_output >= vocab_ranges.edge_start)
        & (target_output < vocab_ranges.edge_end)
        & mask,
        "selfies": (target_output >= vocab_ranges.selfies_start)
        & (target_output < vocab_ranges.selfies_end)
        & mask,
        "cn": (target_output >= vocab_ranges.cn_start)
        & (target_output < vocab_ranges.cn_end)
        & mask,
    }


def compute_block_all_correct_total(
    correct_matrix: torch.Tensor,
    tgt_ids: torch.Tensor,
    cn_ids: torch.Tensor,
    sep_token: int,
    pad_token: int,
    max_blocks: int = 2,
) -> tuple[float, float]:
    """Count CN-delimited ``[CN, ..., SEP]`` blocks where every token is correct.

    Args:
        correct_matrix: Boolean correctness matrix of shape ``[B, T]``.
        tgt_ids: Ground-truth token IDs of shape ``[B, T]``.
        cn_ids: 1D tensor of CN token IDs defining block starts.
        sep_token: ``[SEP]`` token ID.
        pad_token: ``[PAD]`` token ID.
        max_blocks: Maximum number of blocks per sequence to evaluate.

    Returns:
        Tuple of ``(all_correct_blocks, total_blocks)`` as floats.
    """
    device = tgt_ids.device
    bsz, seq_len = tgt_ids.shape
    cn_ids = cn_ids.to(device)

    idx = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, seq_len)
    is_pad = tgt_ids == pad_token
    has_pad = is_pad.any(dim=1)
    first_pad = is_pad.float().argmax(dim=1)
    first_pad = torch.where(has_pad, first_pad, torch.full_like(first_pad, seq_len))

    valid_pos = idx < first_pad.unsqueeze(1)
    is_sep = (tgt_ids == sep_token) & valid_pos
    is_cn = (tgt_ids.unsqueeze(-1) == cn_ids.view(1, 1, -1)).any(dim=-1) & valid_pos

    start_candidates = torch.where(is_cn, idx, torch.full_like(idx, seq_len))
    starts, _ = torch.topk(start_candidates, k=max_blocks, largest=False, dim=1)
    valid_block = starts < first_pad.unsqueeze(1)

    after_start = idx.unsqueeze(1) > starts.unsqueeze(-1)
    sep_after = after_start & is_sep.unsqueeze(1)
    has_sep_after = sep_after.any(dim=-1)
    ends = sep_after.float().argmax(dim=-1)
    ends = torch.where(has_sep_after, ends, torch.full_like(ends, seq_len))

    pos = idx.unsqueeze(1)
    block_mask = (pos >= starts.unsqueeze(-1)) & (pos <= ends.unsqueeze(-1))
    block_mask = block_mask & valid_block.unsqueeze(-1)

    eq = (correct_matrix & valid_pos).unsqueeze(1)
    block_ok = (eq | ~block_mask).all(dim=-1)

    correct = (block_ok & valid_block).sum().item()
    total = valid_block.sum().item()
    return float(correct), float(total)


def compute_edge_all_correct_total(
    correct_matrix: torch.Tensor,
    tgt_ids: torch.Tensor,
    sep_token: int,
    eos_token: int,
) -> tuple[float, float]:
    """Count edge segments between ``[SEP]`` and ``[EOS]`` that are all correct."""
    bsz = tgt_ids.size(0)
    edge_all_correct = 0.0
    edge_all_total = 0.0

    for b in range(bsz):
        tgt = tgt_ids[b]
        cor = correct_matrix[b]

        sep_pos = (tgt == sep_token).nonzero(as_tuple=False).view(-1)
        eos_pos = (tgt == eos_token).nonzero(as_tuple=False).view(-1)
        if sep_pos.numel() < 2 or eos_pos.numel() < 1:
            continue

        sep1 = sep_pos[0].item()
        sep2 = sep_pos[1].item()
        eos = eos_pos[0].item()

        edge_all_total += 1.0
        edge1_ok = cor[sep1 + 1 : sep2].all().item() if (sep2 > sep1 + 1) else True
        if edge1_ok:
            edge_all_correct += 1.0

        if eos > sep2 + 1:
            edge_all_total += 1.0
            if cor[sep2 + 1 : eos].all().item():
                edge_all_correct += 1.0

    return edge_all_correct, edge_all_total


def compute_prediction_metrics(
    correct_matrix: torch.Tensor,
    mask: torch.Tensor,
    class_masks: dict[str, torch.Tensor],
    target_output: torch.Tensor,
    node_cn_ids: torch.Tensor,
    edge_cn_ids: torch.Tensor,
    sep_token: int,
    pad_token: int,
    suffix: str = "",
) -> tuple[dict[str, float | int], float, float]:
    """Compute token, class, sequence, and block-level accuracy counts."""
    node_all_correct, node_all_total = compute_block_all_correct_total(
        correct_matrix, target_output, node_cn_ids, sep_token, pad_token
    )
    edge_all_correct, edge_all_total = compute_block_all_correct_total(
        correct_matrix, target_output, edge_cn_ids, sep_token, pad_token
    )

    metrics: dict[str, float | int] = {
        f"token_correct{suffix}": correct_matrix.sum().item(),
        f"all_correct{suffix}": (correct_matrix | ~mask)
        .all(dim=1)
        .float()
        .sum()
        .item(),
        f"topo_correct{suffix}": (correct_matrix & class_masks["topo"]).sum().item(),
        f"node_correct{suffix}": (correct_matrix & class_masks["node"]).sum().item(),
        f"edge_correct{suffix}": (correct_matrix & class_masks["edge"]).sum().item(),
        f"selfies_correct{suffix}": (correct_matrix & class_masks["selfies"])
        .sum()
        .item(),
        f"cn_correct{suffix}": (correct_matrix & class_masks["cn"]).sum().item(),
        f"node_all_correct{suffix}": node_all_correct,
        f"edge_all_correct{suffix}": edge_all_correct,
    }
    return metrics, node_all_total, edge_all_total


def _safe_div(num: float, den: float) -> float:
    """Divide ``num`` by ``den``, returning ``0.0`` when ``den <= 0``."""
    return float(num / den) if den and den > 0 else 0.0


def aggregate_test_epoch_metrics(
    test_outputs: list[dict],
) -> list[tuple[str, float, bool]]:
    """Aggregate per-batch test step outputs into ``(log_name, value, prog_bar)`` tuples."""
    totals = {
        k: sum(x[k] for x in test_outputs)
        for k in TEST_AGGREGATE_KEYS
    }

    logged: list[tuple[str, float, bool]] = [
        (
            "test/avg_test_loss",
            _safe_div(totals["test_loss"], totals["batch_size"]),
            True,
        )
    ]
    for suffix in _METRIC_SUFFIXES:
        for metric_name, num_key, den_key, prog_bar in _RATIO_SPEC:
            value = _safe_div(totals[f"{num_key}{suffix}"], totals[den_key])
            logged.append((f"test/avg_{metric_name}{suffix}", value, prog_bar))
    return logged
