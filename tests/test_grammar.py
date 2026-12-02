"""Desc2MOF token grammar (is_valid) and name decoding (decode_token2mof).

Also guards ``egmof-rs/tests/data/grammar_golden.json``: if the Python grammar changes,
the Rust fixture must be regenerated (see egmof-rs/tests/parity/make_fixtures.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from egmof.desc2mof import EOS_TOKEN, MOF_ENCODE_DICT, PAD_TOKEN, SEP_TOKEN
from egmof.desc2mof.dataset import bb2tkn
from egmof.desc2mof.utils import decode_token2mof, is_valid

GOLDEN = Path(__file__).resolve().parents[1] / "egmof-rs" / "tests" / "data" / "grammar_golden.json"
E = MOF_ENCODE_DICT


def recipe(topology: str, *bbs: str) -> list[int]:
    toks = [topology]
    for bb in bbs:
        toks += bb2tkn(bb, E)
    return [E[t] for t in toks]


def test_pcu_recipe_is_valid_and_named():
    seq = recipe("pcu", "N101", "E1") + [EOS_TOKEN, PAD_TOKEN]
    ok, _ = is_valid([seq], SEP_TOKEN)
    assert ok.tolist() == [True]
    # E1 is spelled as SELFIES in the token stream but decoded back to its library name.
    assert decode_token2mof([seq]).tolist() == ["pcu+N101+E1"]


@pytest.mark.parametrize(
    "seq, reason",
    [
        ([EOS_TOKEN], "Not sequence"),
        (recipe("pcu", "N101") + [EOS_TOKEN], "Segment count mismatch"),
        ([E["N101"]] + recipe("pcu", "N101", "E1")[1:], "Invalid Topology ID"),
        (recipe("pcu", "E0", "N101"), "CN mismatch"),
    ],
)
def test_rejections_and_reasons(seq, reason):
    ok, log = is_valid([seq], SEP_TOKEN)
    assert ok.tolist() == [False]
    assert reason in log[0][1]


def test_cn_tokens_are_ignored_and_empty_segments_dropped():
    seq = recipe("pcu", "N101", "E1")
    relabelled = [E["[CN_2]"] if t in range(E["[CN_2]"], E["[CN_24]"] + 1) else t for t in seq]
    doubled = seq[:3] + [SEP_TOKEN] + seq[3:]
    ok, _ = is_valid([relabelled, doubled], SEP_TOKEN)
    assert ok.tolist() == [True, True]


@pytest.mark.skipif(not GOLDEN.exists(), reason="Rust fixture not present")
def test_rust_golden_fixture_is_up_to_date():
    cases = json.loads(GOLDEN.read_text())["cases"]
    seqs = [c["tokens"] for c in cases]
    ok, log = is_valid(seqs, SEP_TOKEN)
    names = decode_token2mof(seqs)
    fails = iter(log)
    for c, v, n in zip(cases, ok, names):
        assert bool(v) == c["valid"], c["kind"]
        assert str(n) == c["name"]
        if not v:
            assert next(fails)[1] == c["reason"]
