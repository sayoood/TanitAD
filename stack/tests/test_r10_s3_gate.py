"""refcv10 S3 / WP9: the launch-gate profiles `r10s3-h` / `r10s3-f` -- argv rules, the admitted-S2-lever input, open items, G-LIVE rules, and every RED arm. NO model is built here (fast).

The profiles (SPEC_REFCV10_S3.md sec. 1.2-1.4, 2.6, 8, 8.1 Q10 / Q11):
  * base `refcv8-nt-x4c` (A1X-C's 58 required literals, suites, the warm restart of A1's ckpt.pt) + the L8 block with its REQUIRED VALUES + the admitted S2 lever blocks (`R10S3_ADMITTED_S2`, one named validated input);
  * R10-H = `--r10-hier-feed live`, R10-F = `const` + the sealed table + md5; nothing else differs (`r10s3_pair_reasons`);
  * G-LIVE: the weight rules of the two new trainer terms, `r10s3_live_reasons` (live groups of R10-H, EXACT-ZERO goal path of R10-F, the planner-to-phi_tac probe of Q10) and the prefix-row expansion of the
    admitted-dead rows.

What is proven here, each with its control:
  (a) the committed A1X-C argv + the L8 block is accepted by both profiles, A1X-C's own argv is NOT (the L8 block is required) and the base profile is not moved;
  (b) one deliberate regression per L8 flag / value (a missing flag, a drifted value, `--uplink-grad off`, R10-H carrying the table, R10-F without it, the wrong run directory, a bad reseed / md5) is refused BY NAME;
  (c) the admitted list is a validated input: unknown / repeated / two dosed levers refuse; None = undecided = an open item; an admitted lever's block is required VERBATIM (read off its S2 profile) and its switch
      is forbidden when it is not admitted; the instrument terms / rows are the union;
  (d) every open item keeps a token from PASS and each pin, written into a COPY of the profile, closes exactly its own item and becomes a required value;
  (e) the G-LIVE rules for `w_r10_tgp` / `w_r10_str` reach the loss keys the trainer writes, and `r10s3_live_reasons` goes RED on a dead H goal path, a leaking F goal path, a missing telemetry key, an unjoined label,
      a probe that never ran / errored / has a dead control, H with a zero uplink and F with a non-zero one;
  (f) OFF-identity: with `R10_S3_REF_STACK` set (an unmodified export of the tip's `stack/`), every PRE-EXISTING profile dict is byte-identical to the tip's.

MM answers (MM 4a3d05, 2026-12-11, at the WP9 review; binding)
-----------------------------------------------------------
Q-WP9-1  REFUSE is right: two dosed levers compose only after a joint calibration (SPEC sec. 1.2 (4), Q6). The admitted tuple is written by the
         MM after the R10-WPS read and the R10-BEV relaunch; R10S3-ADMITTED stays open until then.
Q-WP9-2  Confirmed: the seed-1 pair keeps `--seed` (the resume pin) and names `--r10-reseed 1` (SPEC Q2, the reseeded warm restart).
Q-WP9-3  Accepted: `nt-r10s3h-s1` / `nt-r10s3f-s1`.
Q-WP9-4  Correct: the cap is the PI's, asked with the measured G-LIVE pace; the four open items close in WP10.
MM finding at the review (fixed here): `smoke_argv` kept `--stop-at-step 21837` inside the 100-step smoke, so the trainer would have refused
it before step 1 and no S3 token could ever PASS G-LIVE. It is now DROPPED in the smoke (a departure); see
`test_mm_smoke_drops_the_stop_and_nontrain_rows_reads_it` below. The G-LIVE smoke is FRESH (no staged A1 ckpt), so the union warm restart
and `--r10-reseed` are NOT exercised by the gate: the MM runs a separate warm-restart rehearsal on A1's real ckpt.pt before the fire.

MM questions
------------
Q-WP9-1  The admitted S2 lever list is UNDECIDED (`R10S3_ADMITTED_S2 = None`): both profiles carry the open item R10S3-ADMITTED until the MM writes the tuple. With two dosed levers admitted (R10-BEV + R10-WPS) the
         builder REFUSES (SPEC sec. 1.2 (4) / Q6: a joint calibration must exist first): is that the right default, or should it build and carry an open item `R10S3-JOINT-DOSE` instead?
Q-WP9-2  `--stop-at-step 21837` is a REQUIRED VALUE in both profiles (MM Q3). The seed-1 pair names `--r10-reseed 1` (accepted, optional, ONE positive integer). Confirm that the s1 runs keep `--seed` unchanged
         (the trainer refuses a changed seed at resume, `refc_v3_train.py` `resume_data_position`) and that N = 1 is the seed-1 pair's value.
Q-WP9-3  The run directory is checked against `nt-r10s3(h|f)-s<N>$` (SPEC sec. 1.3 / 1.4 name `nt-r10s3h-s0` / `nt-r10s3f-s0`). A different naming for the seed-1 pair (`...-s1`) is accepted by the pattern.
Q-WP9-4  The cost cap, the card seal and the two store md5s are OPEN ITEMS (R10S3-COSTCAP, R10S3-PREREG, R10S3-STR-LABELS, R10S3-HIER-CONST); no token can be PASS before WP10 and the MM write them. The gate
         never reads the cap itself: the supervisor's s/step stop line is the PI's, asked with the measured G-LIVE pace.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import launch_gate as LG  # noqa: E402

#: the two tests that read the REGISTERED state of the five pins (state-aware: open before close_s3_pins.py, filled after); every other test below states its premise about the OPEN S3 profile
_REGISTERED_STATE_TESTS = {"test_the_registered_profiles_follow_the_named_input_and_an_undecided_list_is_an_open_item",
                           "test_an_unmeasured_fixed_dose_is_an_open_item_owned_by_the_MM_and_the_pin_is_the_default"}


@pytest.fixture(autouse=True)
def _registered_s3_profiles_in_the_open_state(request, monkeypatch):
    """close_s3_pins.py fills the five pins, which changes what `LG.PROFILES['r10s3-*']` is (admitted lever blocks, written md5 / dose values, no open items). The tests below were written
    about the profile BEFORE that (admitted undecided, no S2 lever, every pin open): they get exactly that profile, rebuilt with the same builder `_r10s3_profile(arm, None, decided=False)`
    and every pin None. The filled state is covered by the state-aware tests (the two named above), by `closed()` / `_pins()` profile copies, by test_build_r10s3_argv.py (the committed
    manifests pass the REGISTERED profile) and by close_s3_pins.py's own tests."""
    if request.node.originalname in _REGISTERED_STATE_TESTS:
        return
    for arm in "hf":
        monkeypatch.setitem(LG.PROFILES, f"r10s3-{arm}", LG._r10s3_profile(arm, None, decided=False))


X4C_ARGV = STACK / "ops/runs.d/nt-a1x-cont-s0.argv.json"
WPS_ARGV = STACK / "ops/runs.d/nt-r10wps-s0.argv.json"
TAU_RECORD = STACK / "tanitad/configs/refcv8_nav_compliance_tau_train4572.json"
ACK_FILE = STACK / "tanitad/configs/refcv8_nt/AMENDMENT_ACK_NT.txt"
ACK_PMAP = [("/home/nvidia/r8ns/nt/inputs", str(ACK_FILE.parent))]
STR_LABELS = "/home/nvidia/r8ns/nt/labels/r10_str/r10_str_navtrain.zip"
HIER_CONST = "/home/nvidia/r8ns/nt/labels/r10_hier/r10_hier_const.json"
STR_MD5, CONST_MD5 = "1" * 32, "2" * 32          # stand-ins: the real md5s are the open items R10S3-STR-LABELS / R10S3-HIER-CONST
L8_NAMED = ["--r10-tgp", "--w-r10-tgp", "--r10-tgp-t", "--r10-tgp-tf", "--r10-tgp-drop", "--r10-man-tf", "--r10-strategic-tac", "--w-r10-str", "--r10-str-labels", "--r10-str-labels-md5",
            "--r10-hier-feed", "--uplink-grad", "--stop-at-step"]
SWITCHES = {"--r10-tgp", "--r10-strategic-tac"}


def _argv_of(path) -> list:
    return list(json.loads(Path(path).read_text(encoding="utf-8"))["argv"])


def l8_block(arm: str) -> list[str]:
    a = ["--r10-tgp", "--w-r10-tgp", "0.5", "--r10-tgp-t", "4.0", "--r10-tgp-tf", "1.0,0.5", "--r10-tgp-drop", "0.1", "--r10-man-tf", "0.5,0.25",
         "--r10-strategic-tac", "--w-r10-str", "0.1", "--r10-str-labels", STR_LABELS, "--r10-str-labels-md5", STR_MD5,
         "--r10-hier-feed", LG.R10S3_ARMS[arm], "--uplink-grad", "on", "--stop-at-step", "21837"]
    if arm == "f":
        a += ["--r10-hier-const", HIER_CONST, "--r10-hier-const-md5", CONST_MD5]
    return a


def s3_argv(arm: str, base_path=X4C_ARGV, seed: str = "0", admitted=()) -> list[str]:
    """A1X-C's (or an S2 arm's) argv + the L8 block, with the arm's run directory and the union instrument values."""
    a = _argv_of(base_path)
    a = LG.set_flag(a, "--out", [f"/home/nvidia/r8ns/nt/runs/nt-r10s3{arm}-s{seed}"])
    terms, at = LG.r10s3_instrument(LG.r10s3_validate_admitted(admitted))
    a = LG.set_flag(a, "--grad-share-terms", [terms])
    a = LG.set_flag(a, "--grad-share-at", [at])
    return a + l8_block(arm)


def _rules(prof, argv):
    return LG.profile_argv_rules(prof, argv, {"nav_tau_record": str(TAU_RECORD)}, ACK_PMAP)[0]


def _pins(**kw):
    return dict(hier_const_md5=CONST_MD5, str_labels_md5=STR_MD5, prereg_blob="3" * 40, cost_cap="10.5", decided=True, **kw)


def closed(arm: str, admitted=()):
    """A COPY of the profile with every pin written (the state after WP10 + the MM)."""
    return LG._r10s3_profile(arm, admitted, **_pins())


def refusals_of(prof, argv):
    return _rules(prof, argv)


# ----------------------------------------------------------------------------------------------------------------------------------- (a) the profiles
def test_the_instrument_base_values_are_a1xcs_own_argv_values():
    a = _argv_of(X4C_ARGV)
    assert a[a.index("--grad-share-terms") + 1] == ",".join(LG.R10S3_GS_BASE_TERMS) == "tac_v6,map_hires"
    assert a[a.index("--grad-share-at") + 1] == ",".join(str(x) for x in LG.R10S3_GS_BASE_AT) == "18700,24950"
    assert LG.r10s3_instrument(()) == ("tac_v6,map_hires,r10_tgp", "18700,24950")        # no admitted lever: base + r10_tgp; r10_str is omitted on purpose


@pytest.mark.parametrize("arm", ["h", "f"])
def test_the_profile_exists_names_its_arm_and_keeps_the_base_literals(arm):
    p, b = LG.PROFILES[f"r10s3-{arm}"], LG.PROFILES["refcv8-nt-x4c"]
    assert p["name"] == f"r10s3-{arm}" and p["r10s3"]["arm"] == arm and p["r10s3"]["feed"] == LG.R10S3_ARMS[arm]
    for k, v in b["required_values"].items():
        if k not in ("--grad-share-terms", "--grad-share-at"):
            assert p["required_values"][k] == v, k                                       # every A1X-C literal is kept
    assert p["required_values"]["--r10-hier-feed"] == LG.R10S3_ARMS[arm]
    for f, v in LG.R10S3_L8_VALUES.items():
        assert p["required_values"][f] == v, f
    assert set(L8_NAMED) <= set(p["required_flags"])
    assert {"--w-r10-tgp", "--w-r10-str"} <= set(p["required_positive"])
    assert p["suites"] == b["suites"] and p["suite_mode"] == b["suite_mode"] and p["suite_env_failures"] == b["suite_env_failures"]      # G-SUITE judges the same suites the same way
    assert p["stages"] == b["stages"] and p["trainer"] == b["trainer"] and p["eval_loader"] == b["eval_loader"]
    assert ("--r10-hier-const" in p["required_flags"]) == (arm == "f") and ("--r10-hier-const" in p["model_input_flags"]) == (arm == "f")


def test_the_two_profiles_differ_in_the_feed_value_and_the_const_table_only():
    h, f = LG.PROFILES["r10s3-h"], LG.PROFILES["r10s3-f"]
    dv = {k for k in set(h["required_values"]) | set(f["required_values"]) if h["required_values"].get(k) != f["required_values"].get(k)}
    assert dv == {"--r10-hier-feed"}, dv
    assert set(f["required_flags"]) - set(h["required_flags"]) == set(LG.R10S3_CONST_FLAGS)
    assert set(h["required_flags"]) <= set(f["required_flags"])


@pytest.mark.parametrize("arm", ["h", "f"])
def test_the_profile_accepts_the_a1xc_argv_plus_the_l8_block_and_the_base_profile_does_not_move(arm):
    p = LG.PROFILES[f"r10s3-{arm}"]
    assert refusals_of(p, s3_argv(arm)) == []
    assert refusals_of(closed(arm), s3_argv(arm)) == []
    r = refusals_of(p, _argv_of(X4C_ARGV))                                              # CONTROL: A1X-C's own argv does not satisfy the S3 profile
    assert r and any("--r10-hier-feed" in x for x in r) and any("--w-r10-tgp" in x for x in r), r
    assert refusals_of(LG.PROFILES["refcv8-nt-x4c"], s3_argv(arm)) == []                # and the base profile still accepts it (the L8 block is a superset, no flag is refused there)


# ----------------------------------------------------------------------------------------------------------------------------------- (b) RED arms
@pytest.mark.parametrize("arm", ["h", "f"])
@pytest.mark.parametrize("drop", L8_NAMED)
def test_RED_a_missing_L8_flag_is_refused_by_name(arm, drop):
    a = s3_argv(arm)
    i = a.index(drop)
    b = a[:i] + a[i + (1 if drop in SWITCHES else 2):]
    r = refusals_of(LG.PROFILES[f"r10s3-{arm}"], b)
    assert any(drop in x for x in r), (drop, r)
    assert not refusals_of(LG.PROFILES[f"r10s3-{arm}"], a)                              # the control: the full argv is clean


@pytest.mark.parametrize("arm", ["h", "f"])
@pytest.mark.parametrize("flag,bad", [("--w-r10-tgp", "0.25"), ("--r10-tgp-t", "6.0"), ("--r10-tgp-tf", "1.0,0.0"), ("--r10-tgp-drop", "0.0"), ("--r10-man-tf", "0.0,0.0"), ("--w-r10-str", "0.0"),
                                      ("--uplink-grad", "off"), ("--stop-at-step", "24956"), ("--grad-share-terms", "tac_v6,map_hires"), ("--grad-share-at", "18700,24950,12000")])
def test_RED_a_drifted_L8_value_is_refused_by_name(arm, flag, bad):
    a = LG.set_flag(s3_argv(arm), flag, [bad])
    r = refusals_of(LG.PROFILES[f"r10s3-{arm}"], a)
    assert any(flag in x for x in r), (flag, r)


def test_RED_the_arm_flag_is_the_only_thing_that_makes_an_argv_h_or_f():
    for arm, other in (("h", "const"), ("f", "live")):
        a = LG.set_flag(s3_argv(arm), "--r10-hier-feed", [other])
        r = refusals_of(LG.PROFILES[f"r10s3-{arm}"], a)
        assert any("--r10-hier-feed" in x for x in r), (arm, r)


def test_RED_r10h_carrying_the_const_table_and_r10f_without_it_are_refused():
    h = s3_argv("h") + ["--r10-hier-const", HIER_CONST, "--r10-hier-const-md5", CONST_MD5]
    r = refusals_of(LG.PROFILES["r10s3-h"], h)
    assert any("--r10-hier-const" in x and "R10-H" in x for x in r), r
    f = LG.set_flag(LG.set_flag(s3_argv("f"), "--r10-hier-const", None), "--r10-hier-const-md5", None)
    r = refusals_of(LG.PROFILES["r10s3-f"], f)
    assert any("--r10-hier-const" in x for x in r) and any("--r10-hier-const-md5" in x for x in r), r


@pytest.mark.parametrize("arm", ["h", "f"])
def test_RED_the_run_directory_must_carry_its_arm(arm):
    other = "f" if arm == "h" else "h"
    for bad in (f"/x/nt-r10s3{other}-s0", "/x/nt-a1x-cont-s0", f"/x/nt-r10s3{arm}-sX", f"/x/nt-r10s3{arm}"):
        r = refusals_of(LG.PROFILES[f"r10s3-{arm}"], LG.set_flag(s3_argv(arm), "--out", [bad]))
        assert any("--out" in x and "S3 run directory" in x for x in r), (bad, r)
    assert not refusals_of(LG.PROFILES[f"r10s3-{arm}"], LG.set_flag(s3_argv(arm), "--out", [f"/x/nt-r10s3{arm}-s7"]))


@pytest.mark.parametrize("bad", [["0"], ["-1"], ["1", "2"], ["x"], ["01"]])
def test_RED_a_bad_reseed_is_refused_and_the_seed1_form_is_accepted(bad):
    p = LG.PROFILES["r10s3-h"]
    r = refusals_of(p, s3_argv("h") + ["--r10-reseed", *bad])
    assert any("--r10-reseed" in x for x in r), (bad, r)
    assert not refusals_of(p, s3_argv("h", seed="1") + ["--r10-reseed", "1"])             # the seed-1 pair: run directory -s1, `--r10-reseed 1`


@pytest.mark.parametrize("flag,arm", [("--r10-str-labels-md5", "h"), ("--r10-str-labels-md5", "f"), ("--r10-hier-const-md5", "f")])
def test_RED_a_malformed_md5_is_refused(flag, arm):
    r = refusals_of(LG.PROFILES[f"r10s3-{arm}"], LG.set_flag(s3_argv(arm), flag, ["XYZ"]))
    assert any(flag in x and "md5" in x for x in r), r


@pytest.mark.parametrize("extra", [["--r10-bev-sem"], ["--online-pdm-scorer"], ["--r10-wps"], ["--wp-index", "on"], ["--r10-dose-terms", "r10_wps"]])
def test_RED_an_S2_lever_that_is_not_admitted_is_refused_and_the_control_passes(extra):
    p = LG.PROFILES["r10s3-h"]
    r = refusals_of(p, s3_argv("h") + extra)
    assert any(extra[0] in x for x in r), (extra, r)
    assert not [x for x in refusals_of(p, s3_argv("h")) if extra[0] in x]


# ----------------------------------------------------------------------------------------------------------------------------------- (c) the admitted list
def test_the_admitted_list_is_a_validated_input():
    v = LG.r10s3_validate_admitted
    assert v(None) == () and v(()) == () and v([]) == ()
    assert v(("r10wps", "r10scr")) == ("r10scr", "r10wps")                                  # canonical order
    for bad in ("r10wps", "x", ("nope",), ("r10wps", "r10wps"), 3, ("r10wps", 1)):
        with pytest.raises(ValueError):
            v(bad)
    with pytest.raises(ValueError, match="dose controller"):
        v(("r10bev", "r10wps"))                                                             # Q6: two alone-calibrated doses do not compose
    assert v(("r10bev", "r10scr", "p3wpi")) == ("r10scr", "r10bev", "p3wpi")


def test_the_registered_profiles_follow_the_named_input_and_an_undecided_list_is_an_open_item():
    # STATE-AWARE (close_s3_pins.py): the registered profile's open items follow the five pins in whatever state the tree is (all open at the tip before S3 closes; filled after)
    pin = {"R10S3-ADMITTED": LG.R10S3_ADMITTED_S2, "R10S3-PREREG": LG._R10S3_PREREG_BLOB, "R10S3-COSTCAP": LG._R10S3_COST_CAP, "R10S3-STR-LABELS": LG._R10S3_STR_LABELS_MD5}
    for arm in "hf":
        ids = {i["id"] for i in LG.PROFILES[f"r10s3-{arm}"]["open_items"]}
        for item_id, v in pin.items():
            assert (item_id in ids) == (v is None), (arm, item_id, v)
        assert ("R10S3-HIER-CONST" in ids) == (arm == "f" and LG._R10S3_HIER_CONST_MD5 is None)
        assert LG.PROFILES[f"r10s3-{arm}"]["r10s3"]["admitted"] == LG.r10s3_validate_admitted(LG.R10S3_ADMITTED_S2)
    ids = {i["id"] for i in LG._r10s3_profile("h", (), decided=True)["open_items"]}
    assert "R10S3-ADMITTED" not in ids                                                      # () is a DECISION (none admitted)


def test_an_admitted_NON_dosed_lever_is_required_verbatim_from_its_S2_profile():
    for lever, flags in (("r10scr", ("--online-pdm-scorer",)), ("p3wpi", ("--wp-index",))):
        d = LG._r10s3_s2_delta(lever)
        p = LG._r10s3_profile("h", (lever,), **_pins())
        for f in d["flags"]:
            assert f in p["required_flags"], f
        for k, v in d["values"].items():
            assert p["required_values"][k] == v
        assert not any(i["id"].startswith("R10S3-FIXDOSE") for i in p["open_items"])             # a non-dosed lever has no fixed dose


# ---- WP19: a DOSED admitted lever runs at a FIXED dose, controller OFF (S3 card sec. 9 item 3)
FIXED = {"r10wps": ("--w-r10-wps", WPS_ARGV, tuple(LG.R10W_DOSE_FLAGS), "--r10-wps", "88.8"),
         "r10bev": ("--w-r10-bev-sem", STACK / "ops/runs.d/nt-r10bev-s0.argv.json", ("--r10-bev-share-target", "--r10-bev-share-every", "--r10-bev-share-group", "--r10-bev-w-bounds"),
                    "--r10-bev-sem", "17.7")}


def fixed_argv(lever: str, arm: str = "h", w: str | None = None):
    wflag, path, ctl, _sw, wv = FIXED[lever]
    a = s3_argv(arm, path, admitted=(lever,))
    for f in ctl:
        a = LG.set_flag(a, f, None)
    if lever == "r10bev":
        a = LG.set_flag(a, "--r10-bev-labels-md5", [LG.R10B_LABELS_MD5])      # the argv JSON carries a @@FILL@@ placeholder until the mint
    return LG.set_flag(a, wflag, [w or wv])


@pytest.mark.parametrize("lever", ["r10wps", "r10bev"])
def test_a_dosed_lever_is_required_at_the_pinned_FIXED_weight_with_its_controller_forbidden(lever):
    wflag, path, ctl, sw, wv = FIXED[lever]
    d = LG._r10s3_s2_delta(lever)
    pins = _pins(fixed_dose={lever: wv})
    for arm in "hf":
        p = LG._r10s3_profile(arm, (lever,), **pins)
        for f in ctl:                                                                          # the controller block is NOT inherited ...
            assert f not in p["required_flags"] and f not in p["required_values"], f
        assert any(set(ctl) == set(names) for names, _w in p["forbidden_levers"])             # ... it is FORBIDDEN
        assert sw in p["required_flags"] and wflag in p["required_flags"] and wflag in p["required_positive"]
        assert p["required_values"][wflag] == wv != d["values"].get(wflag)                     # the pin, not the S2 profile's w_cal
        assert not any(i["id"].startswith("R10S3-FIXDOSE") or i["id"].endswith("-CALIBRATION") for i in p["open_items"])
        a = fixed_argv(lever, arm)
        assert refusals_of(p, a) == [], refusals_of(p, a)
        for f in ctl:                                                                          # each controller flag, passed, refuses and is named
            b = a + [f, "0.1"]
            assert any(f in x for x in refusals_of(p, b)), f
        assert any(wflag in x for x in refusals_of(p, LG.set_flag(a, wflag, ["1.0"])))         # a weight other than the pin
        assert any(wflag in x for x in refusals_of(p, LG.set_flag(a, wflag, ["PENDING-CALIBRATION"])))
        assert any(wflag in x for x in refusals_of(p, LG.set_flag(a, wflag, None)))            # the weight flag missing
        assert any(sw in x for x in refusals_of(p, LG.set_flag(a, sw, None)))                  # the lever's own switch missing
        other = "--r10-bev-sem" if lever == "r10wps" else "--r10-wps"
        assert any(other in x for x in refusals_of(p, a + [other]))                            # another lever stays refused
    q = LG.PROFILES["r10s3-h"]                                                                 # the registered (empty) profile refuses the same argv
    assert any(sw in x for x in refusals_of(q, fixed_argv(lever)))


@pytest.mark.parametrize("lever", ["r10wps", "r10bev"])
def test_an_unmeasured_fixed_dose_is_an_open_item_owned_by_the_MM_and_the_pin_is_the_default(lever):
    assert set(LG._R10S3_FIXED_DOSE) == {"r10wps", "r10bev"}                                   # state-aware: each pin is None (open) or a decimal string (close_s3_pins.py)
    assert all(v is None or re.fullmatch(r"[0-9]+(\.[0-9]+)?", v) for v in LG._R10S3_FIXED_DOSE.values())
    for arm in "hf":
        p = LG._r10s3_profile(arm, (lever,), **_pins())                                      # no fixed_dose given = every pin None
        it = [i for i in p["open_items"] if i["id"] == f"R10S3-FIXDOSE-{lever}"]
        assert len(it) == 1 and it[0]["owner"] == "the Master Mind" and "21,837" in it[0]["what"] and "metrics.jsonl" in it[0]["what"]
        assert FIXED[lever][0] not in p["required_values"]                                     # no value is required until the pin is written
        q = LG._r10s3_profile(arm, (lever,), **_pins(fixed_dose={lever: None}))
        assert [i["id"] for i in q["open_items"]] == [i["id"] for i in p["open_items"]]
        r = LG._r10s3_profile(arm, (lever,), **_pins(fixed_dose={lever: "5.5"}))
        assert not any(i["id"].startswith("R10S3-FIXDOSE") for i in r["open_items"])
    other = "r10bev" if lever == "r10wps" else "r10wps"                                        # the pin of a lever that is not admitted adds nothing
    p = LG._r10s3_profile("h", (lever,), **_pins(fixed_dose={other: "9.9"}))
    assert [i["id"] for i in p["open_items"] if "FIXDOSE" in i["id"]] == [f"R10S3-FIXDOSE-{lever}"]


def test_the_fixed_dose_change_touches_no_other_profile_and_no_non_dosed_s3_build():
    before = {k: json.dumps(v, sort_keys=True, default=repr) for k, v in LG.PROFILES.items()}
    for lever in ("r10wps", "r10bev"):
        for arm in "hf":
            LG._r10s3_profile(arm, (lever,), **_pins(fixed_dose={lever: "7.7"}))
    assert {k: json.dumps(v, sort_keys=True, default=repr) for k, v in LG.PROFILES.items()} == before       # a build never mutates a registered profile
    for arm in "hf":
        for adm in ((), ("r10scr",), ("p3wpi",), ("r10scr", "p3wpi")):                         # a non-dosed build ignores the fixed-dose pins entirely
            a = LG._r10s3_profile(arm, adm, **_pins())
            b = LG._r10s3_profile(arm, adm, **_pins(fixed_dose={"r10wps": "1.0", "r10bev": "2.0"}))
            assert json.dumps(a, sort_keys=True, default=repr) == json.dumps(b, sort_keys=True, default=repr)
    for lever in ("r10wps", "r10bev"):                                                         # the S2 profiles keep their controller block
        assert LG.PROFILES[lever]["required_values"][FIXED[lever][2][0]]


@pytest.mark.parametrize("lever", ["r10scr", "r10bev", "r10wps", "p3wpi"])
def test_each_lever_delta_is_read_off_its_profile_and_unions_cleanly(lever):
    d = LG._r10s3_s2_delta(lever)
    assert d["flags"] or d["values"]                                                        # every S2 profile adds SOMETHING to A1X-C
    p = LG._r10s3_profile("f", (lever,), **_pins())
    fixed = lever in LG._R10S3_FIXED_DOSE_FLAGS                                             # WP19: a dosed lever's controller block and w_cal are NOT inherited (fixed dose, controller OFF)
    wf, ctl = LG._R10S3_FIXED_DOSE_FLAGS[lever] if fixed else (None, ())
    for f in d["flags"]:
        assert (f not in p["required_flags"]) if f in ctl else (f in p["required_flags"])
    for k, v in d["values"].items():
        if k in ctl:
            assert k not in p["required_values"]
        elif k != wf:                                                                       # the weight is the pin (None here = not required yet)
            assert p["required_values"][k] == v
    inherited = {i["id"] for i in d["open_items"] if not (fixed and i["id"].endswith("-CALIBRATION"))}
    assert inherited <= {i["id"] for i in p["open_items"]}                                  # an S2 lever's own open items travel with it (its w_cal calibration is replaced by R10S3-FIXDOSE-*)
    terms, at = LG.r10s3_instrument((lever,))
    assert terms.endswith(",r10_tgp") and terms.startswith("tac_v6,map_hires")
    assert set(int(x) for x in at.split(",")) >= set(LG.R10S3_GS_BASE_AT) | set(d["gs_at"])


def test_the_pair_reasons_name_every_difference_beyond_the_four_arm_flags():
    h, f = s3_argv("h"), s3_argv("f")
    assert LG.r10s3_pair_reasons(h, f) == []
    r = LG.r10s3_pair_reasons(h, LG.set_flag(f, "--lr", ["1e-3"]))
    assert any("--lr" in x for x in r), r
    r = LG.r10s3_pair_reasons(h, LG.set_flag(f, "--w-r10-tgp", ["0.4"]))
    assert any("--w-r10-tgp" in x for x in r), r
    r = LG.r10s3_pair_reasons(h, LG.set_flag(f, "--r10-hier-feed", ["live"]))
    assert any("--r10-hier-feed" in x for x in r), r
    r = LG.r10s3_pair_reasons(h, LG.set_flag(f, "--out", ["/x/nt-r10s3f-s1"]))
    assert any("same seed" in x for x in r), r
    r = LG.r10s3_pair_reasons(h + ["--r10-hier-const", HIER_CONST], f)
    assert any("R10-H names the const table" in x for x in r), r
    r = LG.r10s3_pair_reasons(h, LG.set_flag(f, "--r10-hier-const", None))
    assert any("R10-F lacks --r10-hier-const" in x for x in r), r


# ----------------------------------------------------------------------------------------------------------------------------------- (d) open items and pins
@pytest.mark.parametrize("arm", ["h", "f"])
def test_every_open_item_keeps_a_token_from_pass_and_each_pin_closes_exactly_its_own(arm):
    p = LG.PROFILES[f"r10s3-{arm}"]
    argv = s3_argv(arm)
    reasons = LG.open_item_reasons(p, argv)
    for i in p["open_items"]:
        assert any(f"OPEN ITEM {i['id']}:" in r for r in reasons), (i["id"], reasons)
    full = {i["id"] for i in p["open_items"]}
    closes = {"R10S3-ADMITTED": dict(decided=True), "R10S3-PREREG": dict(prereg_blob="3" * 40), "R10S3-COSTCAP": dict(cost_cap="10.5"), "R10S3-STR-LABELS": dict(str_labels_md5=STR_MD5)}
    if arm == "f":
        closes["R10S3-HIER-CONST"] = dict(hier_const_md5=CONST_MD5)
    assert set(closes) == full
    for item, kw in closes.items():
        base = dict(hier_const_md5=None, str_labels_md5=None, prereg_blob=None, cost_cap=None, decided=False)
        left = {i["id"] for i in LG._r10s3_profile(arm, (), **dict(base, **kw))["open_items"]}
        assert left == full - {item}, (item, left)
    assert LG._r10s3_profile(arm, (), **_pins())["open_items"] == ()
    assert LG.open_item_reasons(closed(arm), argv) == []


def test_a_written_md5_pin_becomes_a_required_value_and_a_wrong_one_is_refused():
    h, f = closed("h"), closed("f")
    assert h["required_values"]["--r10-str-labels-md5"] == STR_MD5 and f["required_values"]["--r10-hier-const-md5"] == CONST_MD5
    assert "--r10-hier-const-md5" not in h["required_values"]
    assert not refusals_of(f, s3_argv("f"))
    r = refusals_of(f, LG.set_flag(s3_argv("f"), "--r10-hier-const-md5", ["3" * 32]))
    assert any("--r10-hier-const-md5" in x for x in r), r
    r = refusals_of(h, LG.set_flag(s3_argv("h"), "--r10-str-labels-md5", ["3" * 32]))
    assert any("--r10-str-labels-md5" in x for x in r), r


def test_the_six_reopened_strategic_modules_are_no_longer_admitted_dead_and_r10f_admits_its_goal_path():
    base = {r[0] for r in LG.PROFILES["refcv8-nt-x4c"]["live_dead_admitted"]}
    assert set(LG._R10S3_REOPENED_ROWS) <= base                                              # control: A1X-C admits them
    for arm in "hf":
        p = LG.PROFILES[f"r10s3-{arm}"]
        rows = {r[0] for r in p["live_dead_admitted"]}
        assert not rows & set(LG._R10S3_REOPENED_ROWS), rows & set(LG._R10S3_REOPENED_ROWS)
        assert {"core.decoder.ctx_to_cond", "core.route_head"} <= rows                       # the operative cut stays admitted (bypass_ctx is unchanged)
        assert (("core.decoder.r10_goal_mod.*" in rows) and ("core.decoder.r10_goal_sel*" in rows)) == (arm == "f")
    h = LG.PROFILES["r10s3-h"]["live_required_group_tokens"]
    f = LG.PROFILES["r10s3-f"]["live_required_group_tokens"]
    assert {"r10_tgp", "core.strategic", "str_goal_head", "gstr_film", "gstr_embed", "nav_to_str", "r10_goal_mod", "r10_goal_sel"} <= set(h)
    assert {"r10_tgp", "str_goal_head"} <= set(f) and not {"r10_goal_mod", "r10_goal_sel"} & set(f)


def test_expand_admitted_dead_expands_prefix_rows_against_the_smoke_groups_and_needs_the_flag():
    groups = [{"group": g} for g in ("core.decoder.r10_goal_mod.proj.0", "core.decoder.r10_goal_mod.proj.1", "core.decoder.r10_goal_sel", "core.decoder.r10_goal_selx", "str_goal_head", "r10_tgp.query")]
    p = LG.PROFILES["r10s3-f"]
    a = LG.expand_admitted_dead(p, s3_argv("f"), groups)
    assert {"core.decoder.r10_goal_mod.proj.0", "core.decoder.r10_goal_mod.proj.1", "core.decoder.r10_goal_sel", "core.decoder.r10_goal_selx"} <= set(a)
    assert "str_goal_head" not in a and "r10_tgp.query" not in a                               # the live groups are NOT admitted dead
    assert LG.expand_admitted_dead(LG.PROFILES["r10s3-h"], s3_argv("h"), groups).keys().isdisjoint({"str_goal_head", "r10_tgp.query", "core.decoder.r10_goal_sel"})
    no_flag = LG.set_flag(s3_argv("f"), "--r10-hier-feed", None)
    assert "core.decoder.r10_goal_sel" not in LG.expand_admitted_dead(p, no_flag, groups)      # no flag, no admission
    assert LG.expand_admitted_dead(LG.PROFILES["refcv8-nt-x4c"], _argv_of(X4C_ARGV), groups)["str_goal_head"]   # the base admits the exact rows as before


# ----------------------------------------------------------------------------------------------------------------------------------- (e) G-LIVE
def _trainer():
    import importlib
    return importlib.import_module("refc_v3_train")


def test_the_weight_rules_cover_the_new_terms_and_reach_the_keys_the_trainer_writes():
    T = _trainer()
    assert {"w_r10_tgp", "w_r10_str"} <= set(T.REFC_WEIGHT_GATES) and {"w_r10_tgp", "w_r10_str"} <= set(LG.LIVE_WEIGHT_RULES)
    args = T.build_parser().parse_args(["--arm", "hier", "--refcv8", "--no-strategic", "--r10-tgp", "--w-r10-tgp", "0.5", "--r10-tgp-t", "4.0", "--r10-tgp-tf", "1.0,0.5", "--r10-tgp-drop", "0.1",
                                        "--r10-strategic-tac", "--w-r10-str", "0.1", "--r10-str-labels", "x.zip", "--r10-str-labels-md5", "0" * 32, "--out", "z"])
    terms, problems = LG.declared_terms(T, args)
    ids = {t["id"]: t for t in terms}
    assert not [p for p in problems if "w_r10" in p], problems
    assert set(ids["w_r10_tgp"]["keys"]) == {"r10_tgp", "r10_tgp_nll", "r10_tgp_n_valid", "r10_tgp_tf_frac", "r10_tgp_valid_frac"}
    assert {"r10_str", "r10_str_n_labelled", "r10_str_n_windows"} <= set(ids["w_r10_str"]["keys"])
    off = T.build_parser().parse_args(["--arm", "hier", "--out", "z"])                                       # OFF: inert (the zero-default invariant)
    assert not {"w_r10_tgp", "w_r10_str"} & {t["id"] for t in LG.declared_terms(T, off)[0]}
    # the keys are the ones the trainer's own call sites write (a rename on either side goes RED here)
    src = (STACK / "scripts" / "refc_v3_train.py").read_bytes().decode("utf-8")
    for k in ("r10_tgp", "r10_tgp_tf_frac", "r10_tgp_valid_frac"):
        assert f'"{k}"' in src or f"'{k}'" in src, k
    ssrc = (STACK / "tanitad/refs/refcv10_str.py").read_bytes().decode("utf-8")
    tsrc = (STACK / "tanitad/refs/refcv10_tgp.py").read_bytes().decode("utf-8")
    for k in ids["w_r10_str"]["keys"]:
        assert f'"{k}"' in ssrc, k
    for k in ("r10_tgp_nll", "r10_tgp_n_valid"):
        assert f'"{k}"' in tsrc, k


def _row(**over):
    r = {"step": 1, "r10_tgp": 1.0, "r10_tgp_nll": 1.0, "r10_tgp_n_valid": 3.0, "r10_tgp_tf_frac": 1.0, "r10_tgp_valid_frac": 0.75, "r10_man_tf_frac": 0.5,
         "r10_str": 0.4, "r10_str_n_windows": 4.0, "r10_str_n_labelled": 4.0, "r10_str_n_bvalid": 3.0, "r10_str_n_dvalid": 3.0}
    r.update(over)
    return r


def _recs(live: bool):
    names = ["core.decoder.r10_goal_mod.proj.0.weight", "core.decoder.r10_goal_mod.proj.0.bias", "core.decoder.r10_goal_mod.proj.1.weight", "core.decoder.r10_goal_sel.gamma", "r10_tgp.query", "phi_tac.in_proj.weight"]
    return {n: {"numel": 4, "steps": 5, "nz_steps": (5 if (live or not n.startswith("core.decoder.r10_goal")) else 0), "nonfinite": 0, "requires_grad": True} for n in names}


PROBE_H = {"planner_abs": 3.5, "control_abs": 9.0, "n_phi_outputs": 1, "n_control_params": 40}
PROBE_F = {"planner_abs": 0.0, "control_abs": 9.0, "n_phi_outputs": 1, "n_control_params": 40}


@pytest.mark.parametrize("arm,probe", [("h", PROBE_H), ("f", PROBE_F)])
def test_live_reasons_pass_on_the_arms_expected_state(arm, probe):
    r, d = LG.r10s3_live_reasons(LG.PROFILES[f"r10s3-{arm}"], [_row(), _row(step=2)], _recs(arm == "h"), probe)
    assert r == [] and d["on"] and d["arm"] == arm, r


def test_live_reasons_are_inert_on_a_profile_without_the_key():
    assert LG.r10s3_live_reasons(LG.PROFILES["r10wps"], [], None, None) == ([], {"on": False})
    assert LG.r10s3_build_reasons.__name__ and LG.r10s3_argv_reasons(LG.PROFILES["r10wps"], ["--x"]) == ([], {"on": False})


def test_RED_live_reasons_each_regression_goes_red_and_names_itself():
    H, F = LG.PROFILES["r10s3-h"], LG.PROFILES["r10s3-f"]
    rows = [_row(), _row(step=2)]
    # R10-H: a dead goal-path parameter
    rec = _recs(True)
    rec["core.decoder.r10_goal_sel.gamma"]["nz_steps"] = 0
    r, _ = LG.r10s3_live_reasons(H, rows, rec, PROBE_H)
    assert any("R10-H" in x and "ZERO gradient" in x for x in r), r
    # R10-F: a LIVE goal-path parameter (a leak)
    rec = _recs(False)
    rec["core.decoder.r10_goal_mod.proj.0.bias"]["nz_steps"] = 2
    r, _ = LG.r10s3_live_reasons(F, rows, rec, PROBE_F)
    assert any("R10-F" in x and "NON-ZERO" in x for x in r), r
    # the goal modules are missing from the optimiser altogether
    r, _ = LG.r10s3_live_reasons(H, rows, {k: v for k, v in _recs(True).items() if "r10_goal" not in k}, PROBE_H)
    assert any("not in the optimiser" in x for x in r), r
    # telemetry: a missing key, a non-finite key, an unjoined label, no valid goal / label
    for k in ("r10_tgp_tf_frac", "r10_man_tf_frac", "r10_str_n_labelled", "r10_tgp_nll"):
        bad = [_row(), {kk: v for kk, v in _row(step=2).items() if kk != k}]
        r, _ = LG.r10s3_live_reasons(H, bad, _recs(True), PROBE_H)
        assert any(f"`{k}` is missing" in x for x in r), (k, r)
    r, _ = LG.r10s3_live_reasons(H, [_row(r10_tgp=float("nan"))], _recs(True), PROBE_H)
    assert any("`r10_tgp` is missing or non-finite" in x for x in r), r
    r, _ = LG.r10s3_live_reasons(H, [_row(r10_str_n_labelled=3.0)], _recs(True), PROBE_H)
    assert any("label join did not reach" in x for x in r), r
    for k in ("r10_tgp_n_valid", "r10_str_n_bvalid", "r10_str_n_dvalid"):
        r, _ = LG.r10s3_live_reasons(H, [_row(**{k: 0.0})], _recs(True), PROBE_H)
        assert any(f"`{k}` totals 0" in x for x in r), (k, r)
    r, _ = LG.r10s3_live_reasons(H, [], _recs(True), PROBE_H)
    assert any("no logged row" in x for x in r), r


def test_RED_the_uplink_probe_each_failure_mode_goes_red():
    H, F, rows = LG.PROFILES["r10s3-h"], LG.PROFILES["r10s3-f"], [_row()]
    r, _ = LG.r10s3_live_reasons(H, rows, _recs(True), None)
    assert any("never ran" in x for x in r), r
    r, _ = LG.r10s3_live_reasons(H, rows, _recs(True), {"error": "RuntimeError: x"})
    assert any("probe failed" in x for x in r), r
    r, _ = LG.r10s3_live_reasons(H, rows, _recs(True), dict(PROBE_H, planner_abs=0.0))
    assert any("R10-H" in x and "uplink is dead" in x for x in r), r                      # H with the uplink cut
    r, _ = LG.r10s3_live_reasons(F, rows, _recs(False), dict(PROBE_F, planner_abs=1e-9))
    assert any("R10-F" in x and "not exactly 0.0" in x for x in r), r                    # F with a live feed
    for pr, arm in ((PROBE_H, "h"), (PROBE_F, "f")):
        r, _ = LG.r10s3_live_reasons(LG.PROFILES[f"r10s3-{arm}"], rows, _recs(arm == "h"), dict(pr, control_abs=0.0))
        assert any("control read 0" in x for x in r), (arm, r)                              # a blind probe never certifies an exact zero
    r, _ = LG.r10s3_live_reasons(H, rows, _recs(True), PROBE_F)
    assert r, "the F-shaped probe must not satisfy R10-H"
    r, _ = LG.r10s3_live_reasons(F, rows, _recs(False), PROBE_H)
    assert r, "the H-shaped probe must not satisfy R10-F"


def test_the_probe_is_wired_into_the_gates_smoke_and_judge_sites():
    src = (STACK / "scripts" / "launch_gate.py").read_bytes().decode("utf-8").replace("\r\n", "\n")
    for needle in ('rec["r10s3_uplink"] = r10s3_uplink_probe(model, out, _s3_hold, ctx.arm)', "r10s3_live_reasons(ctx.prof, train_rows(rows1), run1[\"grads\"], run1.get(\"r10s3_uplink\"))",
                   "r10s3_build_reasons(ctx, T, argv, model, args, scratch)", "refusals += r10s3_argv_reasons(prof, argv)[0]", "admitted = expand_admitted_dead(ctx.prof, ctx.argv, gt[\"groups\"])"):
        assert src.count(needle) == 1, needle
    # MUTATE: each call site deleted -> the needle census (the reach of the new rules from their callers) goes RED
    for needle in ("r10s3_live_reasons(ctx.prof", "r10s3_build_reasons(ctx, T", "r10s3_argv_reasons(prof, argv)[0]"):
        assert needle in src and needle not in src.replace(needle, "")


# ----------------------------------------------------------------------------------------------------------------------------------- H == F units
def test_hf_compare_units_equal_models_pass_and_each_skew_goes_red():
    torch = pytest.importorskip("torch")

    class M(torch.nn.Module):
        def __init__(self, extra=0, shape=4):
            super().__init__()
            self.a = torch.nn.Linear(shape, 3)
            self.r10_tgp = torch.nn.Linear(2, 2)
            if extra:
                self.extra = torch.nn.Linear(2, 2)
    bd = lambda m: {"a": sum(p.numel() for p in m.a.parameters()), "tgp": sum(p.numel() for p in m.r10_tgp.parameters())}   # noqa: E731
    r, d = LG.r10s3_hf_compare(M(), M(), bd)
    assert r == [] and d["n_params_this"] == d["n_params_counterpart"]
    r, _ = LG.r10s3_hf_compare(M(), M(extra=1), bd)
    assert any("COUNT differs" in x for x in r) and any("state_dict differs" in x for x in r), r
    r, _ = LG.r10s3_hf_compare(M(), M(shape=5), bd)
    assert any("shape" in x for x in r), r
    n = iter(range(10))
    r, _ = LG.r10s3_hf_compare(M(), M(), lambda m: {"a": next(n)})                              # a breakdown that differs between the two builds
    assert any("param_breakdown_v3 differs" in x for x in r), r


def test_the_counterpart_argv_flips_exactly_the_arm_flags():
    h, f = s3_argv("h"), s3_argv("f")
    cf = LG.r10s3_counterpart_argv(h, "h", (HIER_CONST, CONST_MD5))
    assert LG.flag_values(cf, "--r10-hier-feed") == ["const"] and LG.flag_values(cf, "--r10-hier-const") == [HIER_CONST]
    assert LG.r10s3_pair_reasons(h, LG.set_flag(cf, "--out", [LG.flag_values(f, "--out")[0]])) == []          # the counterpart of H, given F's run directory, IS the R10-F argv up to the stand-in table
    ch = LG.r10s3_counterpart_argv(f, "f")
    assert LG.flag_values(ch, "--r10-hier-feed") == ["live"] and not LG.has_flag(ch, "--r10-hier-const") and not LG.has_flag(ch, "--r10-hier-const-md5")
    assert LG.r10s3_pair_reasons(LG.set_flag(ch, "--out", [LG.flag_values(h, "--out")[0]]), f) == []              # F's counterpart, given H's run directory, IS the R10-H argv
    with pytest.raises(LG.GateError):
        LG.r10s3_counterpart_argv(h, "h")


# ----------------------------------------------------------------------------------------------------------------------------------- (f) OFF identity
def _profiles_digest(root: Path) -> dict:
    script = root.parent / "_r10s3_prof_digest.py" if False else None
    code = ("import sys,json,hashlib\nsys.path[:0]=[sys.argv[1], sys.argv[1]+'/scripts']\nimport launch_gate as LG\n"
            "out={}\nfor k,v in LG.PROFILES.items():\n    out[k]=hashlib.sha256(repr(sorted((a,repr(b)) for a,b in v.items())).encode()).hexdigest()\n"
            "print(json.dumps(out))\n")
    tmp = Path(os.environ.get("TMP", ".")) / "_r10s3_prof_digest.py"
    tmp.write_text(code, encoding="utf-8")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, "-I", str(tmp), str(root)], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=600)
    tmp.unlink(missing_ok=True)
    assert r.returncode == 0, r.stderr[-1500:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(not os.environ.get("R10_S3_REF_STACK"), reason="needs R10_S3_REF_STACK = the stack/ of an UNMODIFIED export of the tip")
def test_every_pre_existing_profile_is_identical_to_the_tips():
    ref = Path(os.environ["R10_S3_REF_STACK"])
    assert ref.resolve() != STACK.resolve() and "r10s3" not in (ref / "scripts" / "launch_gate.py").read_text(encoding="utf-8")
    a, b = _profiles_digest(STACK), _profiles_digest(ref)
    assert set(b) <= set(a) and set(a) - set(b) == {"r10s3-h", "r10s3-f"}, sorted(set(a) ^ set(b))
    assert {k for k in b if a[k] != b[k]} == set(), {k for k in b if a[k] != b[k]}


def test_the_line_endings_of_launch_gate_are_the_tips_crlf():
    raw = (STACK / "scripts" / "launch_gate.py").read_bytes()
    assert raw.count(b"\r\n") == raw.count(b"\n") == raw.count(b"\r"), (raw.count(b"\r\n"), raw.count(b"\n"), raw.count(b"\r"))


def test_mm_smoke_drops_the_stop_and_nontrain_rows_reads_it():
    """MM 4a3d05 2026-12-11 (WP9 review): the 100-step G-LIVE smoke cannot carry `--stop-at-step 21837` (the trainer refuses K > --steps before
    step 1), and G-CKPT's resume leg resumes AT the smoke's last step, so a rewrite to the smoke length would refuse 'nothing to do' there.
    The rule DROPS it and records the departure; `nontrain_rows` on a launch argv reads K as the loop's final step."""
    base = ["--steps", "24956", "--stop-at-step", "21837", "--save-every", "500", "--log-every", "50"]
    out, dep = LG.smoke_argv(list(base), 100, 50)
    assert "--stop-at-step" not in out and LG.flag_values(out, "--steps") == ["100"]
    assert "--stop-at-step" in dep and "21837" in dep["--stop-at-step"]
    out0, dep0 = LG.smoke_argv(["--steps", "24956", "--save-every", "500"], 100, 50)      # OFF: no stop, no departure
    assert "--stop-at-step" not in dep0 and LG.flag_values(out0, "--steps") == ["100"]
    rows = LG.nontrain_rows(base)
    assert max(rows) < 21837 and 21500 in rows and 22000 not in rows                       # the loop ends at K: no row past it
    assert max(LG.nontrain_rows(["--steps", "24956", "--save-every", "500"])) == 24500      # without K: today's rows
    assert LG.nontrain_rows(base, steps=100) == LG.nontrain_rows(["--steps", "24956", "--save-every", "500"], steps=100)   # an explicit length wins
