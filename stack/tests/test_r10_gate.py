"""R10-SCR (refcv10 L2b): the launch-gate profile `r10scr` and its argv -- A1X-C's argv + EXACTLY ONE lever.

(a) the committed R10-SCR argv differs from A1X-C's in --out and the lever's own flags ONLY (the diff is the test's data);
(b) the profile accepts it (modulo the open items and the @@FILL@@ paths) and REFUSES, by name, one deliberate regression per lever flag;
(c) `refcv8-nt-x4c` (A1X-C) is NOT moved by the new profile, and A1X-C's argv does not satisfy `r10scr` (the lever is required);
(d) G-LIVE derives the new weight's rule (no coverage problem) and every trainer-registered weight still has one.
"""
from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

R10_ARGV = STACK / "ops/runs.d/nt-r10scr-s0.argv.json"
X4C_ARGV = STACK / "ops/runs.d/nt-a1x-cont-s0.argv.json"
TAU_RECORD = STACK / "tanitad/configs/refcv8_nav_compliance_tau_train4572.json"
ACK_FILE = STACK / "tanitad/configs/refcv8_nt/AMENDMENT_ACK_NT.txt"
ACK_PMAP = [("/home/nvidia/r8ns/nt/inputs", str(ACK_FILE.parent))]
LEVER = ["--online-pdm-scorer", "--w-r10-scorer", "1.0", "--r10-scorer-hidden", "256", "--r10-label-backend", "pdm", "--r10-label-workers", "8",
         "--r10-metric-cache", "@@FILL:r10_metric_cache@@", "--r10-pdm-code-dir", "@@FILL:r10_pdm_code_dir@@",
         "--r10-label-python", "/home/nvidia/venvs/navsim-cpu/bin/python"]   # PREREG_R10SCR S2 (runbook O3, 2026-12-07)


@pytest.fixture(scope="module")
def LG():
    import launch_gate as _LG
    return _LG


def _argv(path) -> list:
    return list(json.loads(Path(path).read_text(encoding="utf-8"))["argv"])


def _rules(LG, prof, argv):
    return LG.profile_argv_rules(prof, argv, {"nav_tau_record": str(TAU_RECORD)}, ACK_PMAP)[0]


def _allowed_now(refusals):
    """The refusals that are EXPECTED while the arm is a draft: the PENDING v9 md5 (NT-CORPUS) and the two unfilled paths."""
    return [r for r in refusals if not (("--r8-v9-md5" in r and "PENDING-NT-CORPUS" in r) or "@@FILL" in r or "FILL" in r.split(":")[0])]


def test_the_r10_argv_is_a1xc_plus_exactly_the_lever():
    a, b = _argv(X4C_ARGV), _argv(R10_ARGV)
    ia, ib = a.index("--out"), b.index("--out")
    assert a[ia + 1].endswith("nt-a1x-cont-s0") and b[ib + 1].endswith("nt-r10scr-s0")
    a2, b2 = list(a), list(b)
    a2[ia + 1] = b2[ib + 1] = "<out>"
    assert b2 == a2 + LEVER, "the R10-SCR argv must be A1X-C's argv + the lever flags and nothing else"
    for flag in ("--seed", "--init-from", "--steps", "--lr", "--opt", "--batch", "--ema-decay", "--window-starts"):
        assert a[a.index(flag) + 1] == b[b.index(flag) + 1], flag                       # same seed, same warm restart, same schedule


def test_profile_exists_and_both_open_items_are_closed(LG):
    p = LG.PROFILES["r10scr"]
    assert p["name"] == "r10scr"
    ids = {i["id"] for i in p["open_items"]}
    assert "R10-LABEL-ENV" not in ids and not ids                                       # CLOSED 2026-12-07: metric cache on Thor, label python in the argv
    assert [i["id"] for i in LG._R10_OPEN] == ["R10-PREREG"]                            # the closed prereg item is all that is left
    assert "R10-PREREG" not in ids                                                      # CLOSED 2026-12-05: the MM's seal is pinned (below)
    assert LG._R10_PREREG_BLOB == "64d8319f46a57367e1313cce25e2032d4ce412f0"            # git blob of the sealed PREREG_R10SCR.md (sec. 8 S1-S5)
    assert "--online-pdm-scorer" in p["required_flags"] and "--w-r10-scorer" in p["required_positive"]
    assert p["forbidden_values"]["--r10-label-backend"] == ("synthetic",)


def test_profile_accepts_exactly_the_r10_argv(LG):
    r = _allowed_now(_rules(LG, LG.PROFILES["r10scr"], _argv(R10_ARGV)))
    assert r == [], r


@pytest.mark.parametrize("drop", ["--online-pdm-scorer", "--r10-metric-cache", "--r10-pdm-code-dir"])
def test_RED_a_lever_flag_missing_is_refused_by_name(LG, drop):
    a = _argv(R10_ARGV)
    i = a.index(drop)
    b = a[:i] + a[i + (1 if drop == "--online-pdm-scorer" else 2):]
    r = _allowed_now(_rules(LG, LG.PROFILES["r10scr"], b))
    assert any(drop in x for x in r), r


@pytest.mark.parametrize("flag,val", [("--w-r10-scorer", "0.0"), ("--w-r10-scorer", "0.5"), ("--r10-label-backend", "synthetic"),
                                      ("--r10-scorer-hidden", "64"), ("--r10-label-workers", "4")])
def test_RED_a_lever_literal_changed_is_refused(LG, flag, val):
    a = _argv(R10_ARGV)
    a[a.index(flag) + 1] = val
    r = _allowed_now(_rules(LG, LG.PROFILES["r10scr"], a))
    assert any(flag in x for x in r), (flag, r)


def test_RED_a1xc_argv_does_not_satisfy_r10scr_and_r10_argv_does_not_satisfy_x4c_by_accident(LG):
    r = _allowed_now(_rules(LG, LG.PROFILES["r10scr"], _argv(X4C_ARGV)))
    assert any("--online-pdm-scorer" in x for x in r)
    # the lever flags are unknown to x4c's rules (they only forbid / require what they name): x4c's own argv is still clean
    assert _allowed_now(_rules(LG, LG.PROFILES["refcv8-nt-x4c"], _argv(X4C_ARGV))) == []


def test_x4c_profile_is_not_moved_by_the_new_profile(LG):
    assert LG.PROFILES["refcv8-nt-x4c"] == LG._nt_x4_profile("x4c")
    assert "--online-pdm-scorer" not in LG.PROFILES["refcv8-nt-x4c"]["required_flags"]
    x, r = LG.PROFILES["refcv8-nt-x4c"], LG.PROFILES["r10scr"]
    diff = sorted(k for k in set(x) | set(r) if x.get(k) != r.get(k))
    # open_items no longer differs: with R10-LABEL-ENV CLOSED (2026-12-07) r10scr carries exactly x4c's open items
    assert diff == ["forbidden_values", "forbidden_values_why", "name", "required_flags", "required_flags_why",
                    "required_positive", "required_values", "required_values_why"]


def test_glive_has_a_rule_for_every_registered_weight_including_the_new_one(LG):
    import refc_v3_train as T
    assert "w_r10_scorer" in LG.LIVE_WEIGHT_RULES and "w_r10_scorer" in T.REFC_WEIGHT_GATES
    argv = [x.replace("@@FILL:r10_metric_cache@@", "/x/mc").replace("@@FILL:r10_pdm_code_dir@@", "/x/code") for x in _argv(R10_ARGV)]
    args = T.build_parser().parse_args(argv)
    terms, problems = LG.declared_terms(T, args)
    assert problems == [], problems
    t = [x for x in terms if x["id"] == "w_r10_scorer"]
    assert len(t) == 1 and "r10_scorer" in t[0]["keys"] and "r10_n_labelled" in t[0]["keys"]
    # the lever OFF (A1X-C's argv): the term is absent
    a2 = T.build_parser().parse_args(_argv(X4C_ARGV))
    assert not [x for x in LG.declared_terms(T, a2)[0] if x["id"] == "w_r10_scorer"]
