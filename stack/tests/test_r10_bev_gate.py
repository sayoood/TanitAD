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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r10_pin_state as H  # noqa: E402  (state-aware helpers: pins open or written)

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

R10_ARGV = STACK / "ops/runs.d/nt-r10bev-s0.argv.json"
X4C_ARGV = STACK / "ops/runs.d/nt-a1x-cont-s0.argv.json"
TAU_RECORD = STACK / "tanitad/configs/refcv8_nav_compliance_tau_train4572.json"
ACK_FILE = STACK / "tanitad/configs/refcv8_nt/AMENDMENT_ACK_NT.txt"
ACK_PMAP = [("/home/nvidia/r8ns/nt/inputs", str(ACK_FILE.parent))]
PENDING = "PENDING-CALIBRATION"
LEVER = ["--r10-bev-sem", "--w-r10-bev-sem", PENDING, "--r10-bev-labels", "@@FILL:r10_bev_labels@@",
         "--r10-bev-labels-md5", "@@FILL:r10_bev_labels_md5@@",
         # the lever's dose controller (PREREG_R10BEV sec. 8 S2, sealed): target 0.10 / group trunk / every 500; the initial weight and the clamp are
         # MEASURED by the S2.2 calibration and are the literal PENDING-CALIBRATION until then (the profile refuses it)
         "--r10-bev-share-target", "0.10", "--r10-bev-share-every", "500", "--r10-bev-share-group", "trunk", "--r10-bev-w-bounds", PENDING]
CAL_W, CAL_BOUNDS = "2.34", "1.95,2.73"                 # a stand-in calibration (w_cal 2.34 -> [0.833, 1.167] x w_cal at 3 sf): tests only, never a measurement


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
    return [r for r in refusals if not (("--r8-v9-md5" in r and "PENDING-NT-CORPUS" in r) or "@@FILL" in r or "FILL" in r.split(":")[0]
                                        or PENDING in r)]


def _calibrated(argv):
    """The argv as the MM writes it after the S2.2 calibration: the two placeholders replaced by the measured strings."""
    return [(CAL_W if (i and argv[i - 1] == "--w-r10-bev-sem") else CAL_BOUNDS if (i and argv[i - 1] == "--r10-bev-w-bounds") else x)
            for i, x in enumerate(argv)]


def test_the_r10bev_argv_is_a1xc_plus_exactly_the_lever():
    a, b = _argv(X4C_ARGV), H.bev_pending(_argv(R10_ARGV))                              # the PENDING form: committed when the pins are open, planted into a COPY when written
    ia, ib = a.index("--out"), b.index("--out")
    assert a[ia + 1].endswith("nt-a1x-cont-s0") and b[ib + 1].endswith("nt-r10bev-s0")
    a2, b2 = list(a), list(b)
    a2[ia + 1] = b2[ib + 1] = "<out>"
    assert b2 == a2 + LEVER, "the R10-BEV argv must be A1X-C's argv + the lever flags and nothing else"
    for flag in ("--seed", "--init-from", "--steps", "--lr", "--opt", "--batch", "--ema-decay", "--window-starts", "--bev-source", "--map-hires"):
        assert a[a.index(flag) + 1] == b[b.index(flag) + 1], flag                       # same seed, same warm restart, same schedule


def test_profile_exists_and_carries_its_open_items(LG):
    p = LG.PROFILES["r10bev"]
    assert p["name"] == "r10bev"
    ids = {i["id"] for i in p["open_items"]}
    assert "R10B-LABELS" not in ids                                                     # CLOSED 2026-12-06 (MM): 99,400/99,400 tokens, md5 pinned as a required value (STORE.md:16)
    assert p["required_values"]["--r10-bev-labels-md5"] == LG.R10B_LABELS_MD5 == "25dad256e424e31b4ec2a27018c793c3"
    if LG._R10B_DOSE_CAL is None:                                                       # pin open: the dose is not measured, no token can be PASS
        assert "R10B-CALIBRATION" in ids
        assert "--w-r10-bev-sem" not in p["required_values"] and "--r10-bev-w-bounds" not in p["required_values"]     # unknown until calibrated
    else:                                                                               # pin written: the item is closed and BOTH literals are pinned as required values
        assert "R10B-CALIBRATION" not in ids
        assert p["required_values"]["--w-r10-bev-sem"] == str(LG._R10B_DOSE_CAL["w"]) and p["required_values"]["--r10-bev-w-bounds"] == str(LG._R10B_DOSE_CAL["bounds"])
    assert "R10B-PREREG" not in ids                                                     # CLOSED 2026-12-05: the MM's seal is pinned
    assert LG._R10B_PREREG_BLOB == "f40878bd4ccfc2d809d228532c0653ab520a61fa"           # git blob of the sealed PREREG_R10BEV.md (sec. 8 S1-S5)
    assert "--r10-bev-sem" in p["required_flags"] and "--w-r10-bev-sem" in p["required_positive"]
    assert {"--w-r10-bev-sem", "--r10-bev-w-bounds"} <= set(p["required_flags"])
    assert (p["required_values"]["--r10-bev-share-target"], p["required_values"]["--r10-bev-share-every"],
            p["required_values"]["--r10-bev-share-group"]) == ("0.10", "500", "trunk")                           # sealed (sec. 8 S2.1 / S2.3)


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


@pytest.mark.parametrize("flag,val", [("--w-r10-bev-sem", "0.0"), ("--r10-bev-share-target", "0.05"),
                                      ("--r10-bev-share-every", "250"), ("--r10-bev-share-group", "layer2")])
def test_RED_a_lever_literal_changed_is_refused(LG, flag, val):
    a = _argv(R10_ARGV)
    a[a.index(flag) + 1] = val
    r = _allowed_now(_rules(LG, LG.PROFILES["r10bev"], a))
    assert any(flag in x for x in r), (flag, r)


def _filled_labels(argv, md5):
    return [x.replace("@@FILL:r10_bev_labels@@", "/x/labels.npz").replace("@@FILL:r10_bev_labels_md5@@", md5) for x in argv]


def test_RED_a_labels_md5_that_differs_from_the_pin_is_refused(LG):
    pin = LG.R10B_LABELS_MD5
    wrong = pin[:-1] + ("0" if pin[-1] != "0" else "1")                                 # derived from the pin: its last hex digit changed
    base = H.bev_calibrated(LG, _argv(R10_ARGV))
    good = _refusals(LG, LG.PROFILES["r10bev"], _filled_labels(base, pin))
    assert _allowed_now(good) == [] and not [x for x in good if "labels-md5" in x]        # CONTROL: the exact pin is accepted, nothing mentions the md5
    bad = _refusals(LG, LG.PROFILES["r10bev"], _filled_labels(base, wrong))
    assert any("--r10-bev-labels-md5" in x for x in bad), bad                            # RED: the one-digit-off md5 is refused, by flag name
    assert any("--r10-bev-labels-md5" in x for x in _refusals(LG, LG.PROFILES["r10bev"], _filled_labels(base, "0" * 32)))


def test_RED_a1xc_argv_does_not_satisfy_r10bev_and_x4c_is_still_clean(LG):
    r = _allowed_now(_rules(LG, LG.PROFILES["r10bev"], _argv(X4C_ARGV)))
    assert any("--r10-bev-sem" in x for x in r)
    assert _allowed_now(_rules(LG, LG.PROFILES["refcv8-nt-x4c"], _argv(X4C_ARGV))) == []


def test_x4c_profile_is_not_moved_by_the_new_profile(LG):
    assert LG.PROFILES["refcv8-nt-x4c"] == LG._nt_x4_profile("x4c")
    assert "--r10-bev-sem" not in LG.PROFILES["refcv8-nt-x4c"]["required_flags"]
    x, r = LG.PROFILES["refcv8-nt-x4c"], LG.PROFILES["r10bev"]
    diff = sorted(k for k in set(x) | set(r) if x.get(k) != r.get(k))
    # open_items: R10B-CALIBRATION is the ONLY item left (PREREG and LABELS are closed), so it differs from x4c (none) exactly while the dose pin is open
    assert ("open_items" in diff) == (LG._R10B_DOSE_CAL is None)
    assert [k for k in diff if k != "open_items"] == ["forbidden_values", "forbidden_values_why", "name", "required_flags", "required_flags_why", "required_positive",
                                                       "required_values", "required_values_why"]


def test_glive_has_a_rule_for_every_registered_weight_including_the_new_one(LG):
    import refc_v3_train as T
    assert "w_r10_bev_sem" in LG.LIVE_WEIGHT_RULES and "w_r10_bev_sem" in T.REFC_WEIGHT_GATES
    args = T.build_parser().parse_args(_fill(_argv(R10_ARGV)))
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
    """The argv with the label paths filled AND the calibration placeholders replaced (the trainer parses floats: PENDING-CALIBRATION is not one)."""
    return [x.replace("@@FILL:r10_bev_labels@@", "/x/labels.npz").replace("@@FILL:r10_bev_labels_md5@@", "0" * 32) for x in _calibrated(argv)]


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


# ------------------------------------------------------------------------------------------------------------------------------ #
# PREREG_R10BEV sec. 8 S2: the PENDING-CALIBRATION placeholder is REFUSED (both directions), and a calibrated dose is pinned
# ------------------------------------------------------------------------------------------------------------------------------ #
def _refusals(LG, prof, argv):
    """EVERY refusal except the two expected-while-draft ones (the PENDING v9 md5 and the unfilled label paths): the PENDING-CALIBRATION refusals stay in."""
    return [r for r in _rules(LG, prof, argv) if not (("--r8-v9-md5" in r and "PENDING-NT-CORPUS" in r) or "@@FILL" in r or "FILL" in r.split(":")[0])]


def test_the_committed_argv_carries_the_pin_state_and_the_sealed_dose_flags(LG):
    a = _argv(R10_ARGV)
    if LG._R10B_DOSE_CAL is None:                                                        # pin open: the committed argv is the placeholder form
        assert a[a.index("--w-r10-bev-sem") + 1] == PENDING and a[a.index("--r10-bev-w-bounds") + 1] == PENDING
    else:                                                                                # pin written: EXACTLY the pin's values, no placeholder left
        assert a[a.index("--w-r10-bev-sem") + 1] == str(LG._R10B_DOSE_CAL["w"]) and a[a.index("--r10-bev-w-bounds") + 1] == str(LG._R10B_DOSE_CAL["bounds"])
        assert PENDING not in a
    assert a[a.index("--r10-bev-share-target") + 1] == "0.10" and a[a.index("--r10-bev-share-every") + 1] == "500"
    assert a[a.index("--r10-bev-share-group") + 1] == "trunk"


@pytest.mark.parametrize("flag", ["--w-r10-bev-sem", "--r10-bev-w-bounds"])
def test_RED_pending_calibration_is_refused_by_name_the_profile_does_not_accept_an_unmeasured_dose(LG, monkeypatch, flag):
    monkeypatch.setattr(LG, "_R10B_DOSE_CAL", None)                                      # the pin OPEN, whatever the tip says: this is the placeholder-refusal arm
    prof = LG._r10bev_profile()
    a = H.bev_pending(_argv(R10_ARGV))                                                   # PLANTED into a copy: BOTH placeholders
    r = [x for x in _refusals(LG, prof, a) if flag in x and PENDING in x and "REFUSED" in x]
    assert r, (flag, _refusals(LG, prof, a))
    only = _calibrated(a)                                                                # the OTHER flag calibrated, THIS one still pending
    only[only.index(flag) + 1] = PENDING
    r1 = [x for x in _refusals(LG, prof, only) if PENDING in x]
    assert len(r1) >= 1 and all(flag in x for x in r1), r1                               # exactly this flag is the one refused


@pytest.mark.parametrize("flag", ["--w-r10-bev-sem", "--r10-bev-w-bounds"])
def test_RED_with_the_pin_written_the_placeholder_and_a_wrong_dose_are_refused_by_flag(LG, monkeypatch, flag):
    """The same arm against a WRITTEN pin (the real one when the MM has written it, else a stand-in set here): the placeholder and a value DERIVED from the pin (1.5x) are refused."""
    if LG._R10B_DOSE_CAL is None:
        monkeypatch.setattr(LG, "_R10B_DOSE_CAL", {"w": CAL_W, "bounds": CAL_BOUNDS})
    prof = LG._r10bev_profile()
    w, b = LG._R10B_DOSE_CAL["w"], LG._R10B_DOSE_CAL["bounds"]
    good = H.set_vals(_argv(R10_ARGV), {"--w-r10-bev-sem": str(w), "--r10-bev-w-bounds": str(b)})
    assert _allowed_now(_refusals(LG, prof, good)) == [] and not [x for x in _refusals(LG, prof, good) if flag in x]      # the control: the pin's own values are clean
    for bad in (PENDING, H.wrong_w(w) if flag == "--w-r10-bev-sem" else H.bev_bounds(1.5 * float(w))):
        assert any(flag in x for x in _refusals(LG, prof, H.set_vals(good, {flag: bad}))), (flag, bad)


def test_the_written_pin_is_consistent_with_the_sealed_rule_and_the_committed_argv(LG):
    """Only when the pin is written: bounds == [0.833, 1.167] x w at 3 sf, the argv carries exactly the pin, the profile accepts it, the trainer's pins accept it."""
    p = LG._R10B_DOSE_CAL
    if p is None:
        pytest.skip("the R10B pin is open: nothing to cross-check (the PENDING state is asserted above)")
    assert p["bounds"] == H.bev_bounds(p["w"]) and H.r3(p["w"]) == str(p["w"]), p
    a = _argv(R10_ARGV)
    assert H.val_of(a, "--w-r10-bev-sem") == str(p["w"]) and H.val_of(a, "--r10-bev-w-bounds") == str(p["bounds"])
    assert _allowed_now(_refusals(LG, LG.PROFILES["r10bev"], a)) == []
    _pin(_fill(a))                                                                       # the real values parse and are coherent (w inside the clamp)


def test_GREEN_a_calibrated_numeric_dose_is_not_refused_but_the_token_stays_open_until_the_pin_is_written(LG):
    a = H.bev_calibrated(LG, _argv(R10_ARGV))                                            # the pin's own values when written, else the stand-in
    assert _allowed_now(_refusals(LG, LG.PROFILES["r10bev"], a)) == []                   # nothing refused (modulo the draft's FILL / v9 md5)
    assert not [x for x in _refusals(LG, LG.PROFILES["r10bev"], a) if PENDING in x]      # ... and no PENDING refusal: the control for the RED above
    open_ids = {i["id"] for i in LG.PROFILES["r10bev"]["open_items"]}
    assert ("R10B-CALIBRATION" in open_ids) == (LG._R10B_DOSE_CAL is None)               # open exactly until the pin is written (then: no PASS before it)


def test_the_calibration_pin_closes_the_open_item_and_pins_both_literals(LG, monkeypatch):
    monkeypatch.setattr(LG, "_R10B_DOSE_CAL", {"w": CAL_W, "bounds": CAL_BOUNDS})
    p = LG._r10bev_profile()
    assert "R10B-CALIBRATION" not in {i["id"] for i in p["open_items"]}
    assert p["required_values"]["--w-r10-bev-sem"] == CAL_W and p["required_values"]["--r10-bev-w-bounds"] == CAL_BOUNDS
    good = _calibrated(_argv(R10_ARGV))
    assert _allowed_now(_refusals(LG, p, good)) == []                                    # the measured literals pass
    for flag, bad in (("--w-r10-bev-sem", "1.0"), ("--r10-bev-w-bounds", "0.1,10"), ("--w-r10-bev-sem", PENDING), ("--r10-bev-w-bounds", PENDING)):
        b = list(good)
        b[b.index(flag) + 1] = bad
        assert any(flag in x for x in _refusals(LG, p, b)), (flag, bad)                  # a DIFFERENT value, or the placeholder, is refused


def test_the_trainer_cannot_parse_the_placeholder_either(LG):
    import refc_v3_train as T
    a = [x.replace("@@FILL:r10_bev_labels@@", "/x/labels.npz").replace("@@FILL:r10_bev_labels_md5@@", "0" * 32) for x in H.bev_pending(_argv(R10_ARGV))]
    with pytest.raises(SystemExit):                                                      # argparse: `PENDING-CALIBRATION` is not a float
        T.build_parser().parse_args(a)
    _pin(_fill(_argv(R10_ARGV)))                                                         # the calibrated stand-in is coherent (w inside the clamp)
