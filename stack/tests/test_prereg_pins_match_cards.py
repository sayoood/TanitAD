"""Every sealed-card pin in the launch gate must be the git blob of that card AS IT IS IN THE REPO.

Why (MM 2026-12-16, `D-PREREG-PIN-CONTENT-1`): the gate only checks that a card pin is SET.  It runs on Thor, whose launch tree holds
`stack/` and `taniteval/` only, so it never sees a card, and the older pins were "pinned by tests" that only compare the constant with a
literal.  Nothing compared a pin with the card's CONTENT, so a card edited after its seal would have passed every check.  This test hashes
each card with git's blob formula and compares.  A card that is not in the tree (Thor's suite tree) SKIPS at run time; nothing is read at
import.  A pin that is still open (None) is skipped: an unsealed card has nothing to compare.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import launch_gate as LG

_F = "FlyWheels/TanitAD_EvalFlyWheel/incoming"
_NT = "TanitAD Research Lab/Architecture & Inference/Research/2026-10-21-nt-decide"

# (pin name, how to read the pin from the gate, the card's repo path)
PINS = [
    ("_R10_PREREG_BLOB", lambda: LG._R10_PREREG_BLOB, f"{_F}/2026-12-04-r10scr-build/PREREG_R10SCR.md"),
    ("_R10B_PREREG_BLOB", lambda: LG._R10B_PREREG_BLOB, f"{_F}/2026-12-05-r10bev-build/PREREG_R10BEV.md"),
    ("_R10W_PREREG_BLOB", lambda: LG._R10W_PREREG_BLOB, f"{_F}/2026-12-06-r10wps-prereg/PREREG_R10WPS.md"),
    ("_R10S3_PREREG_BLOB", lambda: LG._R10S3_PREREG_BLOB, f"{_F}/2026-12-11-r10s3-prereg/PREREG_R10S3.md"),
    ("_R10RL_PREREG_BLOB", lambda: LG._R10RL_PREREG_BLOB, f"{_F}/2026-12-13-r10rl-design/PREREG_R10RL.md"),
    ("_R10RLV_PREREG_BLOB", lambda: LG._R10RLV_PREREG_BLOB, f"{_F}/2026-12-13-r10rl-design/PREREG_R10RL_VETO.md"),
    ("_NT_AMENDMENT_ACK.prereg_blob", lambda: LG._NT_AMENDMENT_ACK["prereg_blob"], f"{_NT}/PREREG_NT_DECIDE.md"),
    ("_NT_AMENDMENT_ACK.git_blob", lambda: LG._NT_AMENDMENT_ACK["git_blob"], LG._NT_AMENDMENT_ACK["repo_path"]),
]
ROOT = Path(__file__).resolve().parents[2]


def _git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def test_formula_is_gits():
    assert _git_blob(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    assert _git_blob(b"x\n") == LG.git_blob_id(b"x\n")


@pytest.mark.parametrize("name,get,path", PINS, ids=[p[0] for p in PINS])
def test_pin_equals_the_card_in_the_repo(name, get, path):
    pin = get()
    if pin is None:
        pytest.skip(f"{name} is open: no sealed card to compare")
    card = ROOT / path
    if not card.is_file():
        pytest.skip(f"{path} is outside this tree (Thor's suite tree holds stack/ + taniteval/ only)")
    assert _git_blob(card.read_bytes()) == pin, f"{path} changed after its seal, or {name} is wrong: re-seal, never re-pin silently"
