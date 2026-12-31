"""R10-BEV (refcv10 L3): the launch-gate profile `r10bev` and its argv -- A1X-C's argv + EXACTLY ONE lever.

(a) the committed R10-BEV argv differs from A1X-C's in --out and the lever's own flags ONLY (the diff is the test's data);
(b) the profile accepts it (modulo the open items and the @@FILL@@ paths) and REFUSES, by name, one deliberate regression per lever flag;
(c) `refcv8-nt-x4c` (A1X-C) is NOT moved by the new profile, and A1X-C's argv does not satisfy `r10bev` (the lever is required);
(d) G-LIVE derives the new weight's rule (no coverage problem) and every trainer-registered weight still has one;
(e) the trainer's own pins refuse each dead combination of the lever's four flags (both directions).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

R10_ARGV = STACK / "ops/runs.d/nt-r10bev-s0.argv.json"
X4C_ARGV = STACK / "ops/runs.d/nt-a1x-cont-s0.argv.json"
TAU_RECORD = STACK / "tanitad/configs/refcv8_nav_compliance_tau_train4572.json"
ACK_FILE = STACK / "tanitad/configs/refcv8_nt/AMENDMENT_ACK_NT.txt"
ACK_PMAP = [("/home/nvidia/r8ns/nt/inputs", str(ACK_FILE.parent))]
LEVER = ["--r10-bev-sem", "--w-r10-bev-sem", "1.0", "--r10-bev-labels", "@@FILL:r10_bev_labels@@",
         "--r10-bev-labels-md5", "@@FILL:r10_bev_labels_md5@@",
         # the lever's dose controller (K2DC design on the r10_bev_sem term; target PROPOSED, the MM seals it in PREREG_R10BEV sec. 8)
         "--r10-bev-share-target", "0.10", "--r10-bev-share-every", "250", "--r10-bev-share-group", "trunk", "--r10-bev-w-bounds", "0.1,10"]


@pytest.fixture(scope="module")
def LG():
    import launch_gate as _LG
    return _LG


def _argv(path) -> list:
    return list(json.loads(Path(path).read_text(encoding="utf-8"))["argv"])


def _rules(LG, prof, argv):
    return LG.profile_argv_rules(prof, argv, {"nav_tau_record": str(TAU_RECORD)}, ACK_PMAP)[0]


def _allowed_now(refusals):
    """The refusals EXPECTED while the arm is a draft: the PENDING v9 md5 (NT-CORPUS) and the unfilled paths."""
    return [r for r in refusals if not (("--r8-v9-md5" in r and "PENDING-NT-CORPUS" in r) or "@@FILL" in r or "FILL" in r.split(":")[0])]


def test_the_r10bev_argv_is_a1xc_plus_exactly_the_lever():
    a, b = _argv(X4C_ARGV), _argv(R10_ARGV)
    ia, ib = a.index("--out"), b.index("--out")
    assert a[ia + 1].endswith("nt-a1x-cont-s0") and b[ib + 1].endswith("nt-r10bev-s0")
    a2, b2 = list(a), list(b)
    a2[ia + 1] = b2[ib + 1] = "<out>"
    assert b2 == a2 + LEVER, "the R10-BEV argv must be A1X-C's argv + the lever flags and nothing else"
    for flag in ("--seed", "--init-from", "--steps", "--lr", "--opt", "--batch", "--ema-decay", "--window-starts", "--bev-source", "--map-hires"):
        assert a[a.index(flag) + 1] == b[b.index(flag) + 1], flag                       # same seed, same warm restart, same schedule


def test_profile_exists_and_carries_both_open_items(LG):
    p = LG.PROFILES["r10bev"]
    assert p["name"] == "r10bev"
    ids = {i["id"] for i in p["open_items"]}
    assert {"R10B-PREREG", "R10B-LABELS"} <= ids                                        # no token can be PASS until the MM seals + the labels exist
    assert "--r10-bev-sem" in p["required_flags"] and "--w-r10-bev-sem" in p["required_positive"]


def test_profile_accepts_exactly_the_r10bev_argv(LG):
    r = _allowed_now(_rules(LG, LG.PROFILES["r10bev"], _argv(R10_ARGV)))
    assert r == [], r


@pytest.mark.parametrize("drop", ["--r10-bev-sem", "--r10-bev-labels", "--r10-bev-labels-md5"])
def test_RED_a_lever_flag_missing_is_refused_by_name(LG, drop):
    a = _argv(R10_ARGV)
    i = a.index(drop)
    b = a[:i] + a[i + (1 if drop == "--r10-bev-sem" else 2):]
    r = _allowed_now(_rules(LG, LG.PROFILES["r10bev"], b))
    assert any(drop in x for x in r), r


@pytest.mark.parametrize("flag,val", [("--w-r10-bev-sem", "0.0"), ("--w-r10-bev-sem", "0.5"), ("--r10-bev-share-target", "0.05"),
                                      ("--r10-bev-share-every", "500"), ("--r10-bev-share-group", "layer2"), ("--r10-bev-w-bounds", "1,25")])
def test_RED_a_lever_literal_changed_is_refused(LG, flag, val):
    a = _argv(R10_ARGV)
    a[a.index(flag) + 1] = val
    r = _allowed_now(_rules(LG, LG.PROFILES["r10bev"], a))
    assert any(flag in x for x in r), (flag, r)


def test_RED_a1xc_argv_does_not_satisfy_r10bev_and_x4c_is_still_clean(LG):
    r = _allowed_now(_rules(LG, LG.PROFILES["r10bev"], _argv(X4C_ARGV)))
    assert any("--r10-bev-sem" in x for x in r)
    assert _allowed_now(_rules(LG, LG.PROFILES["refcv8-nt-x4c"], _argv(X4C_ARGV))) == []


def test_x4c_profile_is_not_moved_by_the_new_profile(LG):
    assert LG.PROFILES["refcv8-nt-x4c"] == LG._nt_x4_profile("x4c")
    assert "--r10-bev-sem" not in LG.PROFILES["refcv8-nt-x4c"]["required_flags"]
    x, r = LG.PROFILES["refcv8-nt-x4c"], LG.PROFILES["r10bev"]
    diff = sorted(k for k in set(x) | set(r) if x.get(k) != r.get(k))
    assert diff == ["name", "open_items", "required_flags", "required_flags_why", "required_positive", "required_values", "required_values_why"]


def test_glive_has_a_rule_for_every_registered_weight_including_the_new_one(LG):
    import refc_v3_train as T
    assert "w_r10_bev_sem" in LG.LIVE_WEIGHT_RULES and "w_r10_bev_sem" in T.REFC_WEIGHT_GATES
    argv = [x.replace("@@FILL:r10_bev_labels@@", "/x/labels.npz").replace("@@FILL:r10_bev_labels_md5@@", "0" * 32) for x in _argv(R10_ARGV)]
    args = T.build_parser().parse_args(argv)
    terms, problems = LG.declared_terms(T, args)
    assert problems == [], problems
    t = [x for x in terms if x["id"] == "w_r10_bev_sem"]
    assert len(t) == 1 and "r10_bev_sem" in t[0]["keys"] and "r10_bev_n_labelled" in t[0]["keys"]
    a2 = T.build_parser().parse_args(_argv(X4C_ARGV))                                    # the lever OFF (A1X-C's argv): the term is absent
    assert not [x for x in LG.declared_terms(T, a2)[0] if x["id"] == "w_r10_bev_sem"]


def _pin(argv):
    import refc_v3_train as T
    from tanitad.refs import refcv10_bevsem as B
    B.pin_args(T.build_parser().parse_args(argv))


def _fill(argv):
    return [x.replace("@@FILL:r10_bev_labels@@", "/x/labels.npz").replace("@@FILL:r10_bev_labels_md5@@", "0" * 32) for x in argv]


def test_the_trainer_pin_accepts_the_arm_and_the_default():
    _pin(_fill(_argv(R10_ARGV)))                                                        # the full lever: no refusal
    _pin(_argv(X4C_ARGV))                                                               # A1X-C: the lever absent, nothing refused


@pytest.mark.parametrize("edit,needle", [
    (lambda a: [x for x in a if x != "--r10-bev-sem"], "reach nothing"),                # weight / labels / md5 without the switch
    (lambda a: [("0.0" if (i and a[i - 1] == "--w-r10-bev-sem") else x) for i, x in enumerate(a)], "never trained"),     # switch with weight 0
    (lambda a: [x for i, x in enumerate(a) if not (x == "--r10-bev-labels-md5" or (i and a[i - 1] == "--r10-bev-labels-md5"))], "md5"),
    (lambda a: [x for i, x in enumerate(a) if not (x == "--r10-bev-labels" or (i and a[i - 1] == "--r10-bev-labels"))], "labels"),
    (lambda a: [("s16_lift" if (i and a[i - 1] == "--bev-source") else x) for i, x in enumerate(a)], "map_hires_pool"),
])
def test_RED_every_dead_combination_refuses(edit, needle):
    with pytest.raises(SystemExit, match=needle):
        _pin(edit(_fill(_argv(R10_ARGV))))
