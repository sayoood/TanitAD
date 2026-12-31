"""A1X-C (PREREG_NT_DECIDE_AMENDMENT2): the launch-gate profile ``refcv8-nt-x4c`` and its argv.

(a) the profile accepts EXACTLY the committed a1x argv (``--steps 24956``, the 4-snapshot set, the 2-point grad-share set) and
    REFUSES A1's literals (12478 / A1 snapshot grid / A1 grad-share points) -- by name, one deliberate regression each;
(b) the open item ``NT-X4-AMENDMENT`` is ABSENT when ``_NT_X4_AMENDMENT_BLOB`` holds the sealed amendment's git blob and PRESENT
    when it is None (the profile builder is re-run, as the module does at import).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

X4C_ARGV = STACK / "ops/runs.d/nt-a1x-cont-s0.argv.json"
A1_ARGV = STACK / "ops/runs.d/nt-a1-s0.argv.json"
TAU_RECORD = STACK / "tanitad/configs/refcv8_nav_compliance_tau_train4572.json"
ACK_FILE = STACK / "tanitad/configs/refcv8_nt/AMENDMENT_ACK_NT.txt"
ACK_PMAP = [("/home/nvidia/r8ns/nt/inputs", str(ACK_FILE.parent))]
AMEND2_BLOB = "981a169238f1cf4ccd390b79bf734af0b6d0128b"
AMEND2_REL = "TanitAD Research Lab/Architecture & Inference/Research/2026-10-21-nt-decide/PREREG_NT_DECIDE_AMENDMENT2.md"


@pytest.fixture(scope="module")
def LG():
    import launch_gate as _LG
    return _LG


def _argv(path) -> list:
    return list(json.loads(Path(path).read_text(encoding="utf-8"))["argv"])


def _val(argv, flag):
    i = argv.index(flag)
    return argv[i + 1]


def _set(argv, flag, val):
    out = list(argv)
    out[out.index(flag) + 1] = str(val)
    return out


def _rules(LG, prof, argv):
    return LG.profile_argv_rules(prof, argv, {"nav_tau_record": str(TAU_RECORD)}, ACK_PMAP)[0]


def _only_pending_md5(LG, refusals):
    """While NT-CORPUS is open the ONLY allowed refusal is the PENDING v9 md5 (same rule as test_nt_decide)."""
    if LG._NT_V9_MD5 != LG._NT_PENDING:
        return refusals
    return [r for r in refusals if not ("--r8-v9-md5" in r and "PENDING-NT-CORPUS" in r)]


def test_x4c_argv_literals_are_the_registered_ones():
    a = _argv(X4C_ARGV)
    assert _val(a, "--steps") == "24956"
    assert _val(a, "--snapshot-steps") == "15598,18717,21837,24956"
    assert _val(a, "--grad-share-at") == "18700,24950"
    assert _val(a, "--out") == "/home/nvidia/r8ns/nt/runs/nt-a1x-cont-s0"
    # every other token equals A1's (A1's literals are exactly the four that differ)
    b = _argv(A1_ARGV)
    diff = [(x, y) for x, y in zip(b, a) if x != y]
    assert len(a) == len(b) and len(diff) == 4, diff
    assert ("12478", "24956") in diff


def test_x4c_accepts_exactly_the_a1x_argv(LG):
    p = LG.PROFILES["refcv8-nt-x4c"]
    assert p["name"] == "refcv8-nt-x4c"
    assert _only_pending_md5(LG, _rules(LG, p, _argv(X4C_ARGV))) == []


@pytest.mark.parametrize("flag,a1_val", [("--steps", "12478"),
                                         ("--snapshot-steps", "0,1560,3120,6239,9359,12478"),
                                         ("--grad-share-at", "1000,6250,12450")])
def test_x4c_refuses_a1_literals(LG, flag, a1_val):
    """DELIBERATE REGRESSION: A1's literal put back into the x4c argv -> refused BY NAME."""
    p = LG.PROFILES["refcv8-nt-x4c"]
    ref = _only_pending_md5(LG, _rules(LG, p, _set(_argv(X4C_ARGV), flag, a1_val)))
    assert ref and any(flag in r for r in ref), ref


def test_x4c_refuses_the_whole_a1_argv_and_refcv8_nt_refuses_the_x4c_argv(LG):
    ref = _only_pending_md5(LG, _rules(LG, LG.PROFILES["refcv8-nt-x4c"], _argv(A1_ARGV)))
    assert any("--steps" in r for r in ref) and any("--snapshot-steps" in r for r in ref) and any("--grad-share-at" in r for r in ref)
    back = _only_pending_md5(LG, _rules(LG, LG.PROFILES["refcv8-nt"], _argv(X4C_ARGV)))
    assert any("--steps" in r for r in back), back          # the extension does not leak into A1's own profile


def test_x4c_differs_from_refcv8_nt_in_exactly_three_literals(LG):
    base, x = LG.PROFILES["refcv8-nt"], LG.PROFILES["refcv8-nt-x4c"]
    rv0, rv1 = base["required_values"], x["required_values"]
    assert {k for k in rv1 if rv1[k] != rv0.get(k)} == {"--steps", "--snapshot-steps", "--grad-share-at"}


def test_open_item_absent_with_blob_present_without(LG, monkeypatch):
    ids = lambda prof: [it["id"] for it in prof.get("open_items", ())]          # noqa: E731
    assert LG._NT_X4_AMENDMENT_BLOB == AMEND2_BLOB
    assert "NT-X4-AMENDMENT" not in ids(LG.PROFILES["refcv8-nt-x4c"])
    assert not [r for r in LG.open_item_reasons(LG.PROFILES["refcv8-nt-x4c"]) if "NT-X4-AMENDMENT" in r]
    monkeypatch.setattr(LG, "_NT_X4_AMENDMENT_BLOB", None)
    p = LG._nt_x4_profile("x4c")
    assert "NT-X4-AMENDMENT" in ids(p)
    assert any("NT-X4-AMENDMENT" in r for r in LG.open_item_reasons(p))
    monkeypatch.setattr(LG, "_NT_X4_AMENDMENT_BLOB", AMEND2_BLOB)
    assert "NT-X4-AMENDMENT" not in ids(LG._nt_x4_profile("x4c"))


def test_x4f_stays_open_amendment2_registers_only_the_continuation(LG):
    """MM 2026-12-03: AMENDMENT2 registers A1X-C only (PI "Warm-restart continue"), so the fresh profile x4f must keep its open
    item -- a token on x4f can never be PASS on the strength of the continuation's amendment."""
    p = LG.PROFILES["refcv8-nt-x4f"]
    assert "NT-X4-AMENDMENT" in [it["id"] for it in p.get("open_items", ())]
    assert any("NT-X4-AMENDMENT" in r for r in LG.open_item_reasons(p))


def test_blob_literal_is_the_sealed_amendments_git_blob():
    """When the amendment file is in the checkout, the literal must be ITS blob (raw bytes or LF-normalised)."""
    f = STACK.parent / AMEND2_REL
    if not f.is_file():
        pytest.skip("amendment file not in this tree (stack-only export)")
    raw = f.read_bytes()
    blobs = {hashlib.sha1(b"blob %d\0" % len(x) + x).hexdigest() for x in (raw, raw.replace(b"\r\n", b"\n"))}
    assert AMEND2_BLOB in blobs, blobs
