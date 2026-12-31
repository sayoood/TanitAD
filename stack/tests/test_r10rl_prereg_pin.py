"""R10-RL: the launch gate's card pin `_R10RL_PREREG_BLOB` must be the git blob of the sealed card AS LANDED (PREREG_R10RL v2.1).

The gate itself only checks that the pin is set (`launch_gate.py`, profile `r10rl`): it runs on Thor, whose launch tree holds `stack/` and
`taniteval/` only, so it never sees the card.  This test is the content check: it hashes the card in the repo and compares.  Where the card
is not in the tree (Thor's suite tree), the content test SKIPS at run time; it never reads FlyWheels/ at import.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import launch_gate as LG

CARD = "FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-r10rl-design/PREREG_R10RL.md"
SEALED_V21 = "2ae22c96a900d903f3131023633852946aa14946"     # git blob of PREREG_R10RL.md as landed in d2875088 (SEALED v2.1 at 828f1221)


def _git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def test_git_blob_formula_matches_git():
    assert _git_blob(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"      # git's empty-blob id: the formula is git's
    assert _git_blob(b"") == LG.git_blob_id(b"")                              # and the gate's own


def test_pin_is_the_sealed_v21_blob():
    assert LG._R10RL_PREREG_BLOB == SEALED_V21


def test_pin_equals_the_card_in_the_repo():
    card = Path(__file__).resolve().parents[2] / CARD
    if not card.is_file():
        pytest.skip("the card is outside this tree (Thor's suite tree holds stack/ + taniteval/ only)")
    assert _git_blob(card.read_bytes()) == LG._R10RL_PREREG_BLOB, "the card changed after the seal, or the pin is wrong: re-seal, never re-pin silently"


def test_pin_closes_the_prereg_open_item():
    ids = [o["id"] if isinstance(o, dict) else o for o in (LG.PROFILES["r10rl"].get("open_items") or ())]
    assert not any("R10RL-PREREG" in str(i) for i in ids), ids
