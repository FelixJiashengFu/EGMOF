"""WMSE-guided selection in run_mof2desc_and_select, with a stub MOF2Desc."""

from __future__ import annotations

import types

import numpy as np
import torch

from egmof.desc2mof import EOS_TOKEN, MOF_ENCODE_DICT as E
from egmof.desc2mof.dataset import bb2tkn
from egmof.generate import cal_wmse, run_mof2desc_and_select


def test_cal_wmse_formula():
    pred = torch.tensor([[1.0, 2.0, 3.0]])
    tgt = torch.tensor([[1.0, 4.0, 3.0]])
    assert torch.allclose(cal_wmse(pred, tgt, [0.1, 0.8, 0.1]), torch.tensor([3.2]))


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
