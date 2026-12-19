"""WMSE-guided selection in run_mof2desc_and_select, with a stub MOF2Desc."""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch

from egmof.desc2mof import EOS_TOKEN, PAD_TOKEN, SOS_TOKEN
from egmof.desc2mof import MOF_ENCODE_DICT as E
from egmof.desc2mof.dataset import bb2tkn
from egmof.generate import cal_wmse, run_desc2mof, run_mof2desc_and_select
from egmof.mof2desc.model.dataset import Desc2MOFOutputDataset
from egmof.mof2desc.model.model import MOFEncoder


def test_cal_wmse_formula():
    pred = torch.tensor([[1.0, 2.0, 3.0]])
    tgt = torch.tensor([[1.0, 4.0, 3.0]])
    assert torch.allclose(cal_wmse(pred, tgt, [0.1, 0.8, 0.1]), torch.tensor([3.2]))


@pytest.mark.parametrize("weights", [[0.0, 0.0], [-1.0, 2.0], [np.nan, 1.0]])
def test_cal_wmse_rejects_invalid_weights(weights):
    values = torch.zeros((1, 2))
    with pytest.raises(ValueError, match="positive finite sum"):
        cal_wmse(values, values, weights)


class StubMOF2Desc(torch.nn.Module):
    """Returns preset descriptors by arrival index or cleaned sequence and records batch shapes."""

    def __init__(self, outputs: torch.Tensor | dict[tuple[int, ...], list[float] | torch.Tensor]):
        super().__init__()
        self.outputs = outputs
        self.i = 0
        self.received_shapes: list[tuple[int, ...]] = []
        self.received_clean_seqs: list[tuple[int, ...]] = []

    @property
    def total_rows(self) -> int:
        return len(self.received_clean_seqs)

    def forward(self, token_ids, attention_mask):
        self.received_shapes.append(tuple(token_ids.shape))
        batch_seqs = [
            tuple(row[mask == 1].tolist())
            for row, mask in zip(token_ids, attention_mask)
        ]
        self.received_clean_seqs.extend(batch_seqs)

        if isinstance(self.outputs, dict):
            rows = [torch.as_tensor(self.outputs[seq], dtype=torch.float32) for seq in batch_seqs]
            return torch.stack(rows, dim=0)

        out = self.outputs[self.i : self.i + len(token_ids)]
        self.i += len(token_ids)
        return out


def _seq(*bbs):
    toks = ["pcu"]
    for bb in bbs:
        toks += bb2tkn(bb, E)
    return [E[t] for t in toks] + [EOS_TOKEN]


def _clean(seq: list[int]) -> tuple[int, ...]:
    return tuple(t for t in seq if t not in (PAD_TOKEN, SOS_TOKEN, EOS_TOKEN))


def test_selects_lowest_wmse_valid_beam():
    good, bad = _seq("N101", "E1"), _seq("N101")  # bad: missing the edge segment
    # sample 0: beams (bad, good, good) ; sample 1: (bad, bad, bad)
    # Candidate beams passed to MOF2Desc: sample 0 -> [beam 1, beam 2]; sample 1 -> [beam 0 fallback]
    all_output = [bad, good, good, bad, bad, bad]
    target = np.zeros((2, 3), dtype=np.float32)
    preds = torch.tensor([[0.9, 0, 0], [0.3, 0, 0], [0.1, 0, 0]], dtype=torch.float32)
    stub = StubMOF2Desc(preds)
    target_data = types.SimpleNamespace(x=target[..., None])
    passed, failed, _ = run_mof2desc_and_select(
        stub, all_output, target_data, feature_size=3, weights=[1.0, 1.0, 1.0],
        topk=3, wmse_target=0.5, device="cpu",
    )
    # Only 3 candidate rows are evaluated (invalid beam 0 of sample 0 and beams 1-2 of sample 1 skipped).
    assert stub.total_rows == 3
    assert stub.received_clean_seqs == [_clean(good), _clean(good), _clean(bad)]
    assert all(shape[1] < 512 for shape in stub.received_shapes)
    assert stub.received_shapes == [(3, len(_clean(good)))]
    # Sample 0: the best valid beam is beam 2 (0.3^2 / 3).
    assert passed["filename"].tolist() == ["pcu+N101+E1"]
    assert np.isclose(passed["wmse"].iloc[0], 0.09 / 3)
    # Sample 1: no valid beam -> beam 0 reported, filtered out.
    assert failed["filename"].tolist() == ["pcu+N101"]
    assert np.isclose(failed["wmse"].iloc[0], 0.01 / 3)


def test_valid_beam_at_or_above_wmse_target_fails():
    """Rule 3: a sample passes only if its chosen (valid) beam has WMSE strictly below the target."""
    good = _seq("N101", "E1")
    all_output = [good, good]  # two samples, one beam each
    target = np.zeros((2, 3), dtype=np.float32)
    # Weight only on the first feature, so WMSE = x^2 exactly: sample 0 -> 0.81, sample 1 -> 0.25.
    preds = torch.tensor([[0.9, 0, 0], [0.5, 0, 0]], dtype=torch.float32)
    stub = StubMOF2Desc(preds)
    target_data = types.SimpleNamespace(x=target[..., None])
    passed, failed, _ = run_mof2desc_and_select(
        stub, all_output, target_data, feature_size=3, weights=[1.0, 0.0, 0.0],
        topk=1, wmse_target=0.25, device="cpu",
    )
    assert stub.received_shapes == [(2, len(_clean(good)))]
    assert passed.empty  # 0.81 > 0.25, and 0.25 is not strictly below 0.25
    assert failed["filename"].tolist() == ["pcu+N101+E1", "pcu+N101+E1"]
    assert np.allclose(failed["wmse"].to_numpy(), [0.81, 0.25], atol=1e-6)


def test_unguided_selection_returns_the_first_valid_beam_and_its_descriptors():
    invalid = _seq("N101")
    valid = _seq("N101", "E1")
    target_data = types.SimpleNamespace(x=np.zeros((1, 2, 1), dtype=np.float32))
    # Map only the valid sequence so forwarding the invalid beam would fail immediately.
    stub = StubMOF2Desc({_clean(valid): [1.0, 2.0]})

    passed, failed, _ = run_mof2desc_and_select(
        stub, [invalid, valid], target_data,
        feature_size=2, topk=2, device="cpu", return_descriptor=True,
        feature_names=["a", "b"],
    )

    assert stub.total_rows == 1
    assert stub.received_shapes == [(1, len(_clean(valid)))]
    assert failed.empty
    assert passed.to_dict("records") == [{"filename": "pcu+N101+E1", "a": 1.0, "b": 2.0}]


def test_invalid_beams_never_enter_model_when_valid_beam_exists():
    invalid = _seq("N101")
    valid = _seq("N101", "E1")
    target_data = types.SimpleNamespace(x=np.zeros((2, 2, 1), dtype=np.float32))
    # Both samples have at least one valid beam; invalid must never reach forward().
    stub = StubMOF2Desc({_clean(valid): [0.1, 0.2]})

    passed, failed, _ = run_mof2desc_and_select(
        stub, [invalid, valid, valid, invalid], target_data,
        feature_size=2, weights=[1.0, 1.0], topk=2, wmse_target=0.5, device="cpu",
    )

    assert stub.total_rows == 2
    assert stub.received_clean_seqs == [_clean(valid), _clean(valid)]
    assert all(shape[1] != 512 for shape in stub.received_shapes)
    assert len(passed) == 2
    assert failed.empty


def test_dataset_dynamic_padding_truncation_and_empty_clamp():
    short_seq = [SOS_TOKEN, 10, 11, EOS_TOKEN, PAD_TOKEN]
    long_seq = [SOS_TOKEN, 10, 11, 12, 13, 14, EOS_TOKEN]
    x = torch.zeros((2, 3), dtype=torch.float32)

    ds = Desc2MOFOutputDataset([short_seq, long_seq], x, max_len=512)
    assert ds.token_ids.shape == (2, 5)
    assert ds.attention_mask.shape == (2, 5)
    assert ds.attention_mask[0].tolist() == [1, 1, 0, 0, 0]
    assert ds.attention_mask[1].tolist() == [1, 1, 1, 1, 1]

    # Truncation respects max_len cap
    ds_cap = Desc2MOFOutputDataset([short_seq, long_seq], x, max_len=3)
    assert ds_cap.token_ids.shape == (2, 3)
    assert ds_cap.token_ids[1].tolist() == [10, 11, 12]

    # Empty cleaned sequences clamp width to 1
    empty_seqs = [[SOS_TOKEN, EOS_TOKEN, PAD_TOKEN], [PAD_TOKEN]]
    ds_empty = Desc2MOFOutputDataset(empty_seqs, x, max_len=512)
    assert ds_empty.token_ids.shape == (2, 1)
    assert ds_empty.attention_mask.tolist() == [[0], [0]]


def test_per_batch_trimming_prevents_outlier_from_inflating_short_batch():
    short_valid = _seq("N101", "E215")
    long_valid = _seq("N101", "E1")
    assert len(_clean(long_valid)) > len(_clean(short_valid))

    target_data = types.SimpleNamespace(x=np.zeros((2, 2, 1), dtype=np.float32))
    stub = StubMOF2Desc(
        {
            _clean(short_valid): [0.1, 0.1],
            _clean(long_valid): [0.2, 0.2],
        }
    )

    passed, failed, _ = run_mof2desc_and_select(
        stub, [short_valid, long_valid], target_data,
        feature_size=2, weights=[1.0, 1.0], topk=1, batch_size=1,
        wmse_target=0.5, device="cpu",
    )

    assert len(passed) == 2
    assert failed.empty
    assert stub.received_shapes == [
        (1, len(_clean(short_valid))),
        (1, len(_clean(long_valid))),
    ]


def test_all_valid_beams_nonfinite_wmse_falls_back_to_beam_zero():
    bad = _seq("N101")
    good = _seq("N101", "E1")
    target_data = types.SimpleNamespace(x=np.zeros((1, 2, 1), dtype=np.float32))
    stub = StubMOF2Desc(torch.tensor([[float("nan"), 0.0]], dtype=torch.float32))

    class DummyScaler:
        def encode(self, arr):
            return arr

        def decode_target(self, arr):
            return arr

    class DummySKModel:
        def predict(self, arr):
            return np.ones((len(arr), 1), dtype=np.float32)

    passed, failed, _ = run_mof2desc_and_select(
        stub, [bad, good], target_data,
        feature_size=2, weights=[1.0, 1.0],
        sk_model=DummySKModel(), sk_scaler=DummyScaler(),
        topk=2, wmse_target=0.5, device="cpu",
    )

    assert stub.total_rows == 1
    assert passed.empty
    assert failed["filename"].tolist() == ["pcu+N101"]
    assert np.isinf(failed["wmse"].iloc[0])
    assert np.isnan(failed["pred_value"].iloc[0])


def test_mof_encoder_dynamic_vs_fixed_padding_equivalence():
    torch.manual_seed(0)
    vocab_size = 64
    encoder = MOFEncoder(
        vocab_size=vocab_size,
        target_dim=8,
        d_model=32,
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        dropout=0.0,
        pad_token_id=PAD_TOKEN,
        max_len=512,
        use_cls_token=True,
        mlp_hidden=32,
        mlp_dropout=0.0,
    ).eval()

    seqs = [
        [SOS_TOKEN, 5, 6, 7, 8, EOS_TOKEN],
        [SOS_TOKEN, 9, 10, 11, 12, 13, 14, 15, EOS_TOKEN],
    ]
    x = torch.zeros((2, 8), dtype=torch.float32)
    ds_dyn = Desc2MOFOutputDataset(seqs, x, max_len=512)
    assert ds_dyn.token_ids.shape == (2, 7)

    # Fixed 512-token padding
    pad_extra = 512 - ds_dyn.token_ids.shape[1]
    fixed_ids = torch.cat(
        [ds_dyn.token_ids, torch.full((2, pad_extra), PAD_TOKEN, dtype=torch.long)], dim=1
    )
    fixed_mask = torch.cat(
        [ds_dyn.attention_mask, torch.zeros((2, pad_extra), dtype=torch.long)], dim=1
    )

    with torch.no_grad():
        out_dyn = encoder(ds_dyn.token_ids, ds_dyn.attention_mask)
        out_fixed = encoder(fixed_ids, fixed_mask)

    assert torch.allclose(out_dyn, out_fixed, atol=1e-5)


def test_decode_token2mof_only_decodes_winning_beams_and_run_desc2mof_flag(monkeypatch, tmp_path):
    import egmof.desc2mof as desc2mof_pkg

    real_decode = desc2mof_pkg.decode_token2mof
    decode_counts: list[int] = []

    def tracking_decode(seqs, *args, **kwargs):
        decode_counts.append(len(seqs))
        return real_decode(seqs, *args, **kwargs)

    monkeypatch.setattr(desc2mof_pkg, "decode_token2mof", tracking_decode)

    good, bad = _seq("N101", "E1"), _seq("N101")
    all_output = [bad, good, good, bad, bad, bad]
    target_data = types.SimpleNamespace(x=np.zeros((2, 2, 1), dtype=np.float32))
    stub = StubMOF2Desc(torch.tensor([[0.5, 0.0], [0.1, 0.0], [0.2, 0.0]], dtype=torch.float32))

    passed, failed, _ = run_mof2desc_and_select(
        stub, all_output, target_data,
        feature_size=2, weights=[1.0, 1.0], topk=3, wmse_target=0.5, device="cpu",
    )
    assert len(passed) == 1 and len(failed) == 1
    # Only the 2 winning beams are decoded, not all 6 beams.
    assert decode_counts == [2]

    # Verify run_desc2mof(decode_names=False) skips decode_token2mof
    class DummyDesc2MOF(torch.nn.Module):
        total_vocab_size = 100

        def generate_beam(self, desc_batch, temperature=1.0, beam_width=2):
            b = desc_batch.shape[0]
            seq = torch.tensor(good, dtype=torch.long)
            preds = seq.view(1, 1, -1).expand(b, beam_width, -1).clone()
            return preds, None, None, None

    class IdentityScaler:
        def encode(self, arr):
            return arr

    decode_counts.clear()
    feat_names = ["f0", "f1"]
    feat_file = tmp_path / "feature_name.txt"
    feat_file.write_text("\n".join(feat_names) + "\n", encoding="utf-8")

    out_skip, names_skip, _ = run_desc2mof(
        DummyDesc2MOF(),
        torch.zeros((2, 2), dtype=torch.float32),
        scaler=IdentityScaler(),
        feature_names=feat_names,
        feature_name_dir=feat_file,
        topk=2,
        device="cpu",
        decode_names=False,
    )
    assert len(out_skip) == 4
    assert names_skip is None
    assert decode_counts == []

    out_dec, names_dec, _ = run_desc2mof(
        DummyDesc2MOF(),
        torch.zeros((2, 2), dtype=torch.float32),
        scaler=IdentityScaler(),
        feature_names=feat_names,
        feature_name_dir=feat_file,
        topk=2,
        device="cpu",
        decode_names=True,
    )
    assert len(out_dec) == 4
    assert len(names_dec) == 4
    assert decode_counts == [4]
