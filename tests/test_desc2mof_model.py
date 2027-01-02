from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from egmof.desc2mof import Desc2MOF as PackageDesc2MOF
from egmof.desc2mof.dataset import (
    EOS_TOKEN,
    MOF_ENCODE_DICT,
    PAD_TOKEN,
    SEP_TOKEN,
    SOS_TOKEN,
)
from egmof.desc2mof.decoding import Decoder as DirectDecoder
from egmof.desc2mof.decoding import gnmt_length_penalty
from egmof.desc2mof.evaluation import (
    aggregate_test_epoch_metrics,
    build_class_masks,
    compute_block_all_correct_total,
    compute_edge_all_correct_total,
    compute_prediction_metrics,
    topk_token_metrics,
)
from egmof.desc2mof.evaluation import cal_combination_loss as direct_comb_loss
from egmof.desc2mof.layers import Encoder as DirectEncoder
from egmof.desc2mof.model import (
    Decoder,
    Desc2MOF,
    Encoder,
    cal_combination_loss,
)
from egmof.desc2mof.utils import bb_cn_dict


def _make_tiny_config(max_token_len: int = 16, feature_size: int = 17) -> dict:
    return {
        "feature_size": feature_size,
        "hid_dim": 32,
        "num_heads": 4,
        "dropout": 0.0,
        "num_layers": 1,
        "topo_size": 1286,
        "metal_node_size": 534,
        "metal_edge_size": 20,
        "selfies_size": 30,
        "cn_size": 11,
        "max_len": 64,
        "max_token_len": max_token_len,
        "learning_rate": 1e-3,
        "warmup_steps": 10,
        "alpha": 0.0,
        "temperature": 1.0,
    }


def test_public_reexports_and_dead_code_removed() -> None:
    assert PackageDesc2MOF is Desc2MOF
    assert Decoder is DirectDecoder
    assert Encoder is DirectEncoder
    assert cal_combination_loss is direct_comb_loss
    assert not hasattr(Decoder, "generate_beam_session_greedy")


def test_checkpoint_state_dict_stability_and_load_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = _make_tiny_config()
    model = Desc2MOF(cfg).eval()

    # Required PyTorch module attribute names for checkpoints and ONNX export wrappers.
    assert hasattr(model, "encoder")
    assert hasattr(model, "model")
    dec = model.model
    for attr in (
        "encoder",
        "pos_encoder",
        "token_embedding",
        "pos_decoder",
        "decoder",
        "output_head",
        "pad_token",
    ):
        assert hasattr(dec, attr), f"Missing required Decoder attribute: {attr}"
    assert hasattr(dec.pos_decoder, "pe")
    assert hasattr(dec.decoder.decoder, "layers")

    keys = set(model.state_dict().keys())
    expected_key_prefixes = {
        "encoder.encoder.layers.0.self_attn.in_proj_weight",
        "model.encoder.encoder.layers.0.self_attn.in_proj_weight",
        "model.pos_encoder.embedding.weight",
        "model.pos_encoder.pe",
        "model.token_embedding.embedding.weight",
        "model.pos_decoder.pe",
        "model.decoder.decoder.layers.0.self_attn.in_proj_weight",
        "model.decoder.decoder.layers.0.multihead_attn.in_proj_weight",
        "model.output_head.weight",
        "model.output_head.bias",
    }
    assert expected_key_prefixes.issubset(keys)
    # _comb_mask_table is a non-persistent buffer and must not pollute checkpoints.
    assert "_comb_mask_table" not in keys

    ckpt_path = tmp_path / "desc2mof_test.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": {"config": cfg},
            "pytorch-lightning_version": "2.6.1",
        },
        ckpt_path,
    )

    loaded = Desc2MOF.load_from_checkpoint(
        ckpt_path,
        config=cfg,
        map_location="cpu",
        strict=True,
        weights_only=False,
    ).eval()

    desc = torch.randn(2, cfg["feature_size"], 1)
    tgt = torch.tensor([[SOS_TOKEN, 4, 10, EOS_TOKEN], [SOS_TOKEN, 5, 11, PAD_TOKEN]])
    with torch.no_grad():
        orig_logits = model(desc, tgt)
        loaded_logits = loaded(desc, tgt)
    assert torch.allclose(orig_logits, loaded_logits, atol=1e-6)


def test_generate_beam_equivalence_gnmt_eos_and_pad() -> None:
    torch.manual_seed(0)
    torch.set_num_threads(1)
    cfg = _make_tiny_config(max_token_len=20)
    d2m = Desc2MOF(cfg).eval()
    dec = d2m.model

    with torch.no_grad():
        dec.output_head.weight.mul_(8.0)
        for layer in dec.decoder.decoder.layers:
            layer.multihead_attn.out_proj.weight.mul_(10.0)
        dec.output_head.bias[EOS_TOKEN] += 4.0

    desc = torch.randn(3, cfg["feature_size"], 1)

    # 1. Standard beam search: deterministic and ranked by raw score.
    seqs_a, raw_a, final_a, lens_a = dec.generate_beam(
        desc, beam_width=3, temperature=1.0, max_token_len=16
    )
    seqs_b, raw_b, final_b, lens_b = dec.generate_beam(
        desc, beam_width=3, temperature=1.0, max_token_len=16
    )
    assert seqs_a.shape == (3, 3, 16)
    assert raw_a.shape == (3, 3)
    assert torch.equal(seqs_a, seqs_b)
    assert torch.equal(lens_a, lens_b)
    assert torch.allclose(raw_a, final_a)
    assert torch.allclose(raw_a, raw_b)
    assert torch.allclose(final_a, final_b)
    # Beams are sorted descending by score for every sample.
    assert (final_a[:, :-1] >= final_a[:, 1:] - 1e-6).all()

    # 2. GNMT length penalty matches raw / ((5 + L) / 6) ** alpha.
    alpha = 1.4
    seqs_lp, raw_lp, final_lp, lens_lp = dec.generate_beam(
        desc,
        beam_width=3,
        temperature=1.2,
        max_token_len=16,
        use_gnmt_length_penalty=True,
        length_penalty_alpha=alpha,
    )
    expected_final = raw_lp / gnmt_length_penalty(lens_lp, alpha)
    assert seqs_lp.shape == (3, 3, 16)
    assert torch.allclose(final_lp, expected_final, atol=1e-6)

    # 3. Greedy beam search (beam_width=1) matches Decoder.generate up to EOS.
    greedy_beam, _, _, greedy_lens = dec.generate_beam(
        desc, beam_width=1, temperature=1.0, max_token_len=12
    )
    with torch.no_grad():
        greedy_ar = dec.generate(
            desc, pad_token=PAD_TOKEN, eos_token=EOS_TOKEN, max_token_len=12, temperature=1.0
        )
    for b in range(desc.size(0)):
        length = int(greedy_lens[b, 0].item())
        assert torch.equal(greedy_beam[b, 0, :length], greedy_ar[b, :length])

    # 4. Mid-row PAD emission is handled cleanly without error.
    dec_pad = copy.deepcopy(dec).eval()
    with torch.no_grad():
        dec_pad.output_head.bias[PAD_TOKEN] += 6.0
    pad_seqs, pad_raw, _, _ = dec_pad.generate_beam(
        desc[:2], beam_width=3, temperature=1.0, max_token_len=12
    )
    assert pad_seqs.shape == (2, 3, 12)
    assert torch.isfinite(pad_raw).all()

    # 5. Invalid max_token_len raises ValueError.
    with pytest.raises(ValueError, match="max_token_len"):
        dec.generate_beam(desc[:1], beam_width=2, max_token_len=0)
    with pytest.raises(ValueError, match="max_token_len"):
        dec.generate_beam(
            desc[:1], beam_width=2, max_token_len=dec.pos_decoder.pe.shape[1] + 1
        )


def test_topk_and_block_and_edge_evaluation_helpers() -> None:
    vocab_size = len(MOF_ENCODE_DICT)
    cn6 = MOF_ENCODE_DICT["[CN_6]"]
    cn2 = MOF_ENCODE_DICT["[CN_2]"]
    node_tok = next(tok for tok, cn in bb_cn_dict.items() if cn == 6)
    edge_tok = next(tok for tok, cn in bb_cn_dict.items() if cn == 2)
    topo_tok = MOF_ENCODE_DICT["acs"]

    # Sequence 0: [topo, CN_6, node_tok, SEP, CN_2, edge_tok, SEP, EOS, PAD]
    # Sequence 1: same structure
    tgt = torch.tensor(
        [
            [topo_tok, cn6, node_tok, SEP_TOKEN, cn2, edge_tok, SEP_TOKEN, EOS_TOKEN, PAD_TOKEN],
            [topo_tok, cn6, node_tok, SEP_TOKEN, cn2, edge_tok, SEP_TOKEN, EOS_TOKEN, PAD_TOKEN],
        ],
        dtype=torch.long,
    )

    # Construct logits where seq 0 is exact top-1, seq 1 has node_tok only in top-5 (not top-1).
    logits = torch.full((2, tgt.size(1), vocab_size), -10.0)
    for b in range(2):
        for t in range(tgt.size(1)):
            tok = int(tgt[b, t].item())
            logits[b, t, tok] = 10.0
    # Perturb seq 1, pos 2 (node_tok) so another token is top-1 and node_tok is rank 2.
    logits[1, 2, node_tok] = 8.0
    logits[1, 2, node_tok + 1] = 12.0

    tok_acc_5, seq_all_5, correct_5, mask = topk_token_metrics(
        logits, tgt, PAD_TOKEN, k=5
    )
    assert tok_acc_5.item() == pytest.approx(1.0)
    assert seq_all_5.item() == pytest.approx(1.0)
    assert int(mask.sum().item()) == 16  # 8 non-PAD tokens per sequence

    correct_1 = (logits.argmax(dim=-1) == tgt) & mask
    node_cn_ids = torch.tensor([cn6], dtype=torch.long)
    edge_cn_ids = torch.tensor([cn2], dtype=torch.long)

    # Top-1: seq 0 node block is correct, seq 1 node block has an error -> 1/2
    node_ok_1, node_tot_1 = compute_block_all_correct_total(
        correct_1, tgt, node_cn_ids, SEP_TOKEN, PAD_TOKEN
    )
    assert (node_ok_1, node_tot_1) == (1.0, 2.0)

    # Top-5: both node blocks are correct -> 2/2
    node_ok_5, node_tot_5 = compute_block_all_correct_total(
        correct_5, tgt, node_cn_ids, SEP_TOKEN, PAD_TOKEN
    )
    assert (node_ok_5, node_tot_5) == (2.0, 2.0)

    # Edge blocks are correct in both sequences -> 2/2
    edge_ok_1, edge_tot_1 = compute_block_all_correct_total(
        correct_1, tgt, edge_cn_ids, SEP_TOKEN, PAD_TOKEN
    )
    assert (edge_ok_1, edge_tot_1) == (2.0, 2.0)

    # Edge segment helper between SEP1..SEP2 and SEP2..EOS (here SEP2+1 == EOS so only edge1 exists).
    e_ok, e_tot = compute_edge_all_correct_total(correct_1, tgt, SEP_TOKEN, EOS_TOKEN)
    assert (e_ok, e_tot) == (2.0, 2.0)


def test_test_step_and_aggregate_test_epoch_metrics() -> None:
    torch.manual_seed(3)
    cfg = _make_tiny_config(max_token_len=9)
    model = Desc2MOF(cfg).eval()

    cn6 = MOF_ENCODE_DICT["[CN_6]"]
    cn2 = MOF_ENCODE_DICT["[CN_2]"]
    node_tok = next(tok for tok, cn in bb_cn_dict.items() if cn == 6)
    edge_tok = next(tok for tok, cn in bb_cn_dict.items() if cn == 2)
    topo_tok = MOF_ENCODE_DICT["acs"]

    desc = torch.randn(2, cfg["feature_size"], 1)
    tgt_out = torch.tensor(
        [
            [topo_tok, cn6, node_tok, SEP_TOKEN, cn2, edge_tok, SEP_TOKEN, EOS_TOKEN, PAD_TOKEN],
            [topo_tok, cn6, node_tok, SEP_TOKEN, cn2, edge_tok, SEP_TOKEN, EOS_TOKEN, PAD_TOKEN],
        ],
        dtype=torch.long,
    )
    tgt_in = torch.cat(
        [torch.full((2, 1), SOS_TOKEN, dtype=torch.long), tgt_out[:, :-1]], dim=1
    )

    model.on_test_start()
    with torch.no_grad():
        step_out = model.test_step([desc, tgt_in, tgt_out], batch_idx=0)

    assert step_out["batch_size"] == 2
    assert step_out["token_total"] == 16
    assert step_out["node_all_total"] == 2.0
    assert step_out["edge_all_total"] == 2.0

    # Verify build_class_masks & compute_prediction_metrics directly as well.
    mask = tgt_out != PAD_TOKEN
    class_masks = build_class_masks(tgt_out, mask, model.vocab_ranges)
    perfect_metrics, n_tot, e_tot = compute_prediction_metrics(
        mask,
        mask,
        class_masks,
        tgt_out,
        model.node_cn_ids,
        model.edge_cn_ids,
        SEP_TOKEN,
        PAD_TOKEN,
    )
    assert perfect_metrics["token_correct"] == 16
    assert perfect_metrics["all_correct"] == 2.0
    assert (n_tot, e_tot) == (2.0, 2.0)

    logged = aggregate_test_epoch_metrics(model.test_outputs)
    logged_names = [name for name, _, _ in logged]
    assert len(logged) == 28
    assert logged_names[0] == "test/avg_test_loss"
    assert "test/avg_token_acc" in logged_names
    assert "test/avg_token_acc_top1" in logged_names
    assert "test/avg_token_acc_top5" in logged_names
    assert "test/avg_edge_all_acc_top5" in logged_names
    for _, val, _ in logged:
        assert isinstance(val, float)
        assert val >= 0.0
