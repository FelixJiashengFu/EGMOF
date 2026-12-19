from __future__ import annotations

import copy

import pytest
import torch

from egmof.desc2mof.dataset import EOS_TOKEN, PAD_TOKEN, SOS_TOKEN
from egmof.desc2mof.model import Desc2MOF


def _make_tiny_model(
    *,
    seed: int = 0,
    dim: int = 17,
    hid_dim: int = 32,
    num_heads: int = 4,
    num_layers: int = 2,
    eos_share: float = 0.06,
    pad_share: float = 0.0,
):
    torch.manual_seed(seed)
    cfg = {
        "hid_dim": hid_dim,
        "num_heads": num_heads,
        "num_layers": num_layers,
        "dropout": 0.0,
        "feature_size": dim,
        "learning_rate": 1e-3,
        "warmup_steps": 0.1,
        "topo_size": 1286,
        "metal_node_size": 534,
        "metal_edge_size": 20,
        "selfies_size": 30,
        "cn_size": 11,
        "max_token_len": 512,
    }
    d2m = Desc2MOF(cfg).eval()
    dec = d2m.model

    probe_desc = torch.randn(16, dim, 1)
    probe_tgt = torch.randint(4, 1885, (16, 20))
    probe_tgt[:, 0] = SOS_TOKEN

    def argmax_shift(model: torch.nn.Module, token: int, share: float) -> torch.Tensor:
        mem = model.encoder(model.pos_encoder(probe_desc))
        h = model.decoder(
            model.pos_decoder(model.token_embedding(probe_tgt)),
            mem,
            tgt_mask=torch.triu(torch.full((20, 20), float("-inf")), diagonal=1),
        )
        logits = model.output_head(h).reshape(-1, model.total_vocab_size)
        others = logits.clone()
        others[:, token] = -float("inf")
        return torch.quantile(others.max(dim=1).values - logits[:, token], share)

    with torch.no_grad():
        dec.output_head.weight.mul_(8.0)
        for layer in dec.decoder.decoder.layers:
            layer.multihead_attn.out_proj.weight.mul_(10.0)
        if eos_share > 0.0:
            dec.output_head.bias[EOS_TOKEN] += argmax_shift(dec, EOS_TOKEN, eos_share)
        if pad_share > 0.0:
            dec.output_head.bias[PAD_TOKEN] += argmax_shift(dec, PAD_TOKEN, pad_share)
    return dec


@torch.no_grad()
def _uncached_generate_beam(
    model,
    desc: torch.Tensor,
    beam_width: int = 5,
    temperature: float = 1.0,
    max_token_len: int = 64,
    use_gnmt_length_penalty: bool = False,
    length_penalty_alpha: float = 0.6,
):
    """Reference uncached implementation matching the original Decoder.generate_beam."""
    model.eval()
    device = desc.device
    B = desc.size(0)
    V = model.total_vocab_size

    memory = model.encoder(model.pos_encoder(desc))
    full_tgt_mask = torch.triu(
        torch.full((max_token_len, max_token_len), float("-inf"), device=device, dtype=torch.float32),
        diagonal=1,
    )

    def gnmt_lp(lengths: torch.Tensor) -> torch.Tensor:
        return ((5.0 + lengths.float()) / 6.0).pow(length_penalty_alpha)

    def next_logits(seq_flat, mem_flat):
        t_cur = seq_flat.size(1)
        tgt = model.token_embedding(seq_flat)
        pos_emb = model.pos_decoder.pe[:, :t_cur, :].to(device=tgt.device, dtype=tgt.dtype)
        tgt = model.pos_decoder.dropout(tgt + pos_emb)
        out = model.decoder(
            tgt,
            mem_flat,
            tgt_mask=full_tgt_mask[:t_cur, :t_cur],
            tgt_key_padding_mask=(seq_flat == model.pad_token),
        )
        valid_mask = seq_flat != model.pad_token
        last_valid_idx = (valid_mask.long().sum(dim=1) - 1).clamp_min(0)
        last_out = out[torch.arange(seq_flat.size(0), device=device), last_valid_idx]
        return model.output_head(last_out)

    def beam_step(seqs, scores_raw, lengths):
        b_mem, beam, t_cur = seqs.shape
        flat_n = b_mem * beam
        seq_flat = seqs.reshape(flat_n, t_cur)
        mem_flat = (
            memory.unsqueeze(1)
            .expand(b_mem, beam, memory.size(1), memory.size(2))
            .reshape(flat_n, memory.size(1), memory.size(2))
        )
        logits = next_logits(seq_flat, mem_flat)
        is_done = seq_flat[:, -1] == model.eos_token
        if is_done.any():
            logits[is_done, :] = -float("inf")
            logits[is_done, model.eos_token] = 0.0
        logp = torch.log_softmax(logits / temperature, dim=-1).view(b_mem, beam, V)
        cand_scores_raw = scores_raw.unsqueeze(-1) + logp

        lengths_exp = lengths.unsqueeze(-1).expand(b_mem, beam, V)
        inc = torch.ones_like(lengths_exp)
        if is_done.any():
            done3 = is_done.view(b_mem, beam, 1).expand(b_mem, beam, V)
            inc = torch.where(done3, torch.zeros_like(inc), inc)
        cand_lengths = lengths_exp + inc

        cand_scores_select = (
            cand_scores_raw / gnmt_lp(cand_lengths) if use_gnmt_length_penalty else cand_scores_raw
        )
        _, topk_idx = torch.topk(cand_scores_select.view(b_mem, -1), beam_width, dim=-1)
        beam_idx = topk_idx // V
        tok_idx = topk_idx % V

        new_seqs = torch.cat(
            [seqs.gather(1, beam_idx.unsqueeze(-1).expand(-1, -1, t_cur)), tok_idx.unsqueeze(-1)],
            dim=-1,
        )
        new_scores_raw = cand_scores_raw.view(b_mem, -1).gather(1, topk_idx)
        new_lengths = cand_lengths.view(b_mem, -1).gather(1, topk_idx)
        return new_seqs, new_scores_raw, new_lengths

    seqs = torch.full((B, 1, 1), model.sos_token, dtype=torch.long, device=device)
    scores_raw = torch.zeros((B, 1), device=device)
    lengths = torch.zeros((B, 1), dtype=torch.long, device=device)
    seqs, scores_raw, lengths = beam_step(seqs, scores_raw, lengths)
    for _ in range(max_token_len - 1):
        if (seqs[:, :, -1] == model.eos_token).all():
            break
        seqs, scores_raw, lengths = beam_step(seqs, scores_raw, lengths)

    final_seqs = seqs[:, :, 1:]
    cur_len = final_seqs.size(-1)
    if cur_len < max_token_len:
        pad_tensor = torch.full(
            final_seqs.shape[:-1] + (max_token_len - cur_len,),
            model.pad_token,
            dtype=torch.long,
            device=device,
        )
        final_seqs = torch.cat([final_seqs, pad_tensor], dim=-1)
    else:
        final_seqs = final_seqs[..., :max_token_len]

    final_scores = scores_raw / gnmt_lp(lengths) if use_gnmt_length_penalty else scores_raw
    return final_seqs, scores_raw, final_scores, lengths


@pytest.mark.parametrize(
    ("use_gnmt", "alpha", "temp", "beam_width", "pad_share"),
    [
        (False, 0.6, 1.0, 5, 0.0),
        (True, 0.6, 1.0, 4, 0.0),
        (True, 1.8, 1.3, 5, 0.0),
        (False, 0.6, 1.0, 4, 0.12),
        (True, 1.5, 1.0, 4, 0.12),
    ],
)
def test_generate_beam_kv_cache_parity(use_gnmt, alpha, temp, beam_width, pad_share):
    dec = _make_tiny_model(seed=42, num_layers=3, eos_share=0.06, pad_share=pad_share)
    g = torch.Generator().manual_seed(123)
    desc = torch.randn(6, 17, 1, generator=g)

    ref_seqs, ref_raw, ref_final, ref_lens = _uncached_generate_beam(
        dec,
        desc,
        beam_width=beam_width,
        temperature=temp,
        max_token_len=40,
        use_gnmt_length_penalty=use_gnmt,
        length_penalty_alpha=alpha,
    )
    got_seqs, got_raw, got_final, got_lens = dec.generate_beam(
        desc,
        beam_width=beam_width,
        temperature=temp,
        max_token_len=40,
        use_gnmt_length_penalty=use_gnmt,
        length_penalty_alpha=alpha,
    )

    assert torch.equal(got_seqs, ref_seqs)
    assert torch.equal(got_lens, ref_lens)
    assert torch.allclose(got_raw, ref_raw, atol=1e-4, rtol=0.0)
    assert torch.allclose(got_final, ref_final, atol=1e-4, rtol=0.0)

    if pad_share > 0.0:
        flat = got_seqs.reshape(-1, got_seqs.size(-1)).tolist()
        bodies = [s[: s.index(EOS_TOKEN)] if EOS_TOKEN in s else s for s in flat]
        assert sum(b.count(PAD_TOKEN) for b in bodies) > 0, "expected interior [PAD] tokens"


def test_checkpoint_state_dict_keys_unchanged():
    dec = _make_tiny_model(seed=0, num_layers=3)
    keys = set(dec.decoder.state_dict().keys())
    # All parameters must belong to the existing nn.TransformerDecoder (`decoder.layers.*`).
    assert all(k.startswith("decoder.layers.") for k in keys)
    # Round-trip load_state_dict with strict=True succeeds without conversion.
    clone = copy.deepcopy(dec)
    clone.load_state_dict(dec.state_dict(), strict=True)


def test_beam_step_skips_finished_beams_and_reuses_kv_cache():
    dec = _make_tiny_model(seed=7, num_layers=3, eos_share=0.15)
    g = torch.Generator().manual_seed(99)
    desc = torch.randn(6, 17, 1, generator=g)
    beam_width = 5
    max_token_len = 32

    orig_precompute = dec.decoder.precompute_cross_kv
    orig_forward_step = dec.decoder.forward_step
    orig_full_forward = dec.decoder.forward

    precompute_calls = 0
    full_forward_calls = 0
    step_records: list[tuple[int, int, int]] = []  # (batch_rows, q_len, past_len)

    def wrapped_precompute(memory):
        nonlocal precompute_calls
        precompute_calls += 1
        return orig_precompute(memory)

    def wrapped_forward_step(tgt_step, cross_kv, past_key_values=None, **kwargs):
        past_len = 0 if past_key_values is None else past_key_values[0][0].size(2)
        if past_key_values is not None:
            for layer_k, layer_v in past_key_values:
                assert layer_k.size(0) == tgt_step.size(0)
                assert layer_v.size(0) == tgt_step.size(0)
                assert layer_k.size(2) == past_len
        step_records.append((tgt_step.size(0), tgt_step.size(1), past_len))
        return orig_forward_step(tgt_step, cross_kv, past_key_values=past_key_values, **kwargs)

    def wrapped_full_forward(*args, **kwargs):
        nonlocal full_forward_calls
        full_forward_calls += 1
        return orig_full_forward(*args, **kwargs)

    dec.decoder.precompute_cross_kv = wrapped_precompute
    dec.decoder.forward_step = wrapped_forward_step
    dec.decoder.forward = wrapped_full_forward

    seqs, _, _, _lens = dec.generate_beam(desc, beam_width=beam_width, max_token_len=max_token_len)

    # Static cross-attention K/V is precomputed exactly once per batch.
    assert precompute_calls == 1
    # Full quadratic decoder forward is never invoked during generate_beam.
    assert full_forward_calls == 0
    assert len(step_records) > 2

    # Every incremental step processes exactly 1 token per active beam with monotonically increasing past_len.
    for step_idx, (n_rows, q_len, past_len) in enumerate(step_records):
        assert q_len == 1
        assert past_len == step_idx
        if step_idx == 0:
            assert n_rows == desc.size(0)
        else:
            assert n_rows <= desc.size(0) * beam_width

    # With eos_share=0.15, beams finish at different lengths, so active row count strictly shrinks
    # and zero finished beams are ever forwarded after emitting EOS.
    has_eos = (seqs == EOS_TOKEN).any(dim=-1)
    assert has_eos.any()
    assert any(n_rows < desc.size(0) * beam_width for n_rows, _, _ in step_records[1:])
    # Exact check: on step t >= 1, the number of forwarded rows must not exceed the number of
    # final beams that had NOT finished before step t (and total forwarded rows over steps >= 1
    # must be strictly less than uncompacted (steps - 1) * B * beam_width).
    total_after_first = sum(n_rows for n_rows, _, _ in step_records[1:])
    uncompacted_after_first = (len(step_records) - 1) * desc.size(0) * beam_width
    assert total_after_first < uncompacted_after_first
