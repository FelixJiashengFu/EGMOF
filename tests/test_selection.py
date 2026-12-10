"""WMSE-guided selection in run_mof2desc_and_select, with a stub MOF2Desc."""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch

from egmof.desc2mof import EOS_TOKEN
from egmof.desc2mof import MOF_ENCODE_DICT as E
from egmof.desc2mof.dataset import bb2tkn
from egmof.generate import cal_wmse, run_mof2desc_and_select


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
    """Returns a preset descriptor per input row (rows arrive in order)."""

    def __init__(self, outputs: torch.Tensor):
        super().__init__()
        self.outputs = outputs
        self.i = 0

    def forward(self, token_ids, attention_mask):
        out = self.outputs[self.i : self.i + len(token_ids)]
        self.i += len(token_ids)
        return out


def _seq(*bbs):
    toks = ["pcu"]
    for bb in bbs:
        toks += bb2tkn(bb, E)
    return [E[t] for t in toks] + [EOS_TOKEN]


def test_selects_lowest_wmse_valid_beam():
    good, bad = _seq("N101", "E1"), _seq("N101")  # bad: missing the edge segment
    # sample 0: beams (bad, good, good) ; sample 1: (bad, bad, bad)
    all_output = [bad, good, good, bad, bad, bad]
    target = np.zeros((2, 3), dtype=np.float32)
    preds = torch.tensor(
        [[0.0, 0, 0], [0.9, 0, 0], [0.3, 0, 0], [0.1, 0, 0], [0.2, 0, 0], [0.3, 0, 0]]
    )
    target_data = types.SimpleNamespace(x=target[..., None])
    passed, failed, _ = run_mof2desc_and_select(
        StubMOF2Desc(preds), all_output, target_data, feature_size=3, weights=[1.0, 1.0, 1.0],
        topk=3, wmse_target=0.5, device="cpu",
    )
    # Sample 0: beam 0 has WMSE 0 but is invalid; the best valid beam is beam 2 (0.3^2 / 3).
    assert passed["filename"].tolist() == ["pcu+N101+E1"]
    assert np.isclose(passed["wmse"].iloc[0], 0.09 / 3)
    # Sample 1: no valid beam -> beam 0 reported, filtered out.
    assert failed["filename"].tolist() == ["pcu+N101"]


def test_valid_beam_at_or_above_wmse_target_fails():
    """Rule 3: a sample passes only if its chosen (valid) beam has WMSE strictly below the target."""
    good = _seq("N101", "E1")
    all_output = [good, good]  # two samples, one beam each
    target = np.zeros((2, 3), dtype=np.float32)
    # Weight only on the first feature, so WMSE = x^2 exactly: sample 0 -> 0.81, sample 1 -> 0.25.
    preds = torch.tensor([[0.9, 0, 0], [0.5, 0, 0]], dtype=torch.float32)
    target_data = types.SimpleNamespace(x=target[..., None])
    passed, failed, _ = run_mof2desc_and_select(
        StubMOF2Desc(preds), all_output, target_data, feature_size=3, weights=[1.0, 0.0, 0.0],
        topk=1, wmse_target=0.25, device="cpu",
    )
    assert passed.empty  # 0.81 > 0.25, and 0.25 is not strictly below 0.25
    assert failed["filename"].tolist() == ["pcu+N101+E1", "pcu+N101+E1"]
    assert np.allclose(failed["wmse"].to_numpy(), [0.81, 0.25], atol=1e-6)


def test_unguided_selection_returns_the_first_valid_beam_and_its_descriptors():
    invalid = _seq("N101")
    valid = _seq("N101", "E1")
    target_data = types.SimpleNamespace(x=np.zeros((1, 2, 1), dtype=np.float32))
    predictions = torch.tensor([[0.0, 0.0], [1.0, 2.0]])

    passed, failed, _ = run_mof2desc_and_select(
        StubMOF2Desc(predictions), [invalid, valid], target_data,
        feature_size=2, topk=2, device="cpu", return_descriptor=True,
        feature_names=["a", "b"],
    )

    assert failed.empty
    assert passed.to_dict("records") == [{"filename": "pcu+N101+E1", "a": 1.0, "b": 2.0}]
