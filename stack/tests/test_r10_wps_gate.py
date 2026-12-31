"""R10-WPS (refcv10 P1): the launch-gate profile `r10wps` and its argv -- A1X-C's argv + EXACTLY ONE lever (four flags).

(a) the committed R10-WPS argv differs from A1X-C's in --out and the lever's four flags ONLY (the diff is the test's data);
(b) the profile accepts it (modulo the PENDING-CALIBRATION placeholder) and REFUSES, by name, one deliberate regression per lever flag, a wrong store md5, and each
    other R10 lever stacked on it; AMENDMENT 2 (sealed sha256 c303f9a9): the P4 dose controller is ON for `r10_wps` and its five flags are required VALUES (a missing flag or a drifted
    value is refused);
(c) `refcv8-nt-x4c` (A1X-C) is NOT moved by the new profile, and A1X-C's argv does not satisfy `r10wps` (the lever is required);
(d) every open item keeps a token from PASS, the PENDING-CALIBRATION placeholder is refused, and a written `_R10W_DOSE_CAL` pins the calibrated weight.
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

R10_ARGV = STACK / "ops/runs.d/nt-r10wps-s0.argv.json"
X4C_ARGV = STACK / "ops/runs.d/nt-a1x-cont-s0.argv.json"
TAU_RECORD = STACK / "tanitad/configs/refcv8_nav_compliance_tau_train4572.json"
ACK_FILE = STACK / "tanitad/configs/refcv8_nt/AMENDMENT_ACK_NT.txt"
ACK_PMAP = [("/home/nvidia/r8ns/nt/inputs", str(ACK_FILE.parent))]
PENDING = "PENDING-CALIBRATION"
MD5 = "a47f58b5a04e81a23cb1480df5814daf"                 # MEASURED, NAVTRAIN_FULL_V2.md / r10_wps_navtrain_v2.zip.build.json
LABELS = "/home/nvidia/r8ns/nt/labels/r10_wps/r10_wps_navtrain_v2.zip"
LEVER = ["--r10-wps", "--w-r10-wps", PENDING, "--r10-wps-labels", LABELS, "--r10-wps-labels-md5", MD5]
DOSE = ["--r10-dose-terms", "r10_wps", "--r10-dose-band", "0.05,0.15", "--r10-dose-damping", "0.5", "--r10-dose-w-hi", "109.0", "--r10-dose-every", "500"]   # AMENDMENT 2 A1
GS_TERMS = "tac_v6,map_hires,r10_wps"                      # PREREG_R10WPS sec. 8 S2.2 (OQ-1 decided (b))
GS_AT = "13750,16250,18700,21250,23750,24950"
PREREG_BLOB = "457f20701327c699ec3dbebd6a5942ef328c156f"     # git blob of the SEALED PREREG_R10WPS.md (MM 4a3d05, 2026-12-06)
CAL_W = "0.730"                                           # a stand-in calibration: tests only, never a measurement


@pytest.fixture(scope="module")
def LG():
    import launch_gate as _LG
    return _LG


def _argv(path) -> list:
    return list(json.loads(Path(path).read_text(encoding="utf-8"))["argv"])


def _rules(LG, prof, argv):
    return LG.profile_argv_rules(prof, argv, {"nav_tau_record": str(TAU_RECORD)}, ACK_PMAP)[0]


def _allowed_now(refusals):
    """The refusals EXPECTED while the arm is a draft: the PENDING v9 md5 (NT-CORPUS) and the PENDING-CALIBRATION placeholder."""
    return [r for r in refusals if not (("--r8-v9-md5" in r and "PENDING-NT-CORPUS" in r) or "@@FILL" in r or "FILL" in r.split(":")[0] or PENDING in r)]


def _refusals(LG, prof, argv):
    """EVERY refusal except the expected-while-draft v9 md5: the PENDING-CALIBRATION refusal stays in."""
    return [r for r in _rules(LG, prof, argv) if not (("--r8-v9-md5" in r and "PENDING-NT-CORPUS" in r) or "@@FILL" in r or "FILL" in r.split(":")[0])]


def _calibrated(argv):
    return [(CAL_W if (i and argv[i - 1] == "--w-r10-wps") else x) for i, x in enumerate(argv)]


def test_the_r10wps_argv_is_a1xc_plus_exactly_the_lever():
    a, b = _argv(X4C_ARGV), H.wps_pending(_argv(R10_ARGV))                              # the PENDING form: committed when the pin is open, planted into a COPY when written
    ia, ib = a.index("--out"), b.index("--out")
    assert a[ia + 1].endswith("nt-a1x-cont-s0") and b[ib + 1].endswith("nt-r10wps-s0")
    a2, b2 = list(a), list(b)
    a2[ia + 1] = b2[ib + 1] = "<out>"
    # PREREG_R10WPS sec. 8 S2.2: the ONLY two non-lever edits are the grad-share instrument's terms and rows (A1X-C's own values are asserted first, so this cannot pass vacuously)
    assert a2[a2.index("--grad-share-terms") + 1] == "tac_v6,map_hires" and a2[a2.index("--grad-share-at") + 1] == "18700,24950"
    a2[a2.index("--grad-share-terms") + 1] = GS_TERMS
    a2[a2.index("--grad-share-at") + 1] = GS_AT
    assert b2 == a2 + LEVER + DOSE, "the R10-WPS argv must be A1X-C's argv + the four lever flags + Amendment 2's five dose flags + the S2.2 grad-share terms/rows and nothing else"
    assert {18700, 24950} <= {int(x) for x in GS_AT.split(",")}                          # A1X-C's two rows stay paired
    for flag in ("--seed", "--init-from", "--steps", "--lr", "--opt", "--batch", "--ema-decay", "--window-starts", "--bev-source", "--bev-coupling", "--grad-share-every"):
        assert a[a.index(flag) + 1] == b[b.index(flag) + 1], flag                       # same seed, same warm restart, same schedule


def test_profile_exists_and_every_open_item_keeps_a_token_from_pass(LG):
    pin_open = LG._R10W_DOSE_CAL is None
    p = LG.PROFILES["r10wps"]
    assert p["name"] == "r10wps"
    ids = {i["id"] for i in p["open_items"]}
    assert ("R10W-CALIBRATION" in ids) == pin_open                                      # open until w_cal is written: no token can be PASS before it
    assert "R10W-PREREG" not in ids                                                     # CLOSED 2026-12-06: the MM's seal is pinned
    assert LG._R10W_PREREG_BLOB == PREREG_BLOB             # the git blob of the sealed PREREG_R10WPS.md (sec. 8 S1-S5)
    reasons = LG.open_item_reasons(p, _argv(R10_ARGV))
    assert any("OPEN ITEM R10W-CALIBRATION:" in r for r in reasons) == pin_open, reasons     # a PASS token needs every open item closed
    assert not any("R10W-PREREG" in r for r in reasons), reasons
    assert LG.R10W_LABELS_MD5 == MD5
    assert set(LG._R10W_LEVER_FLAGS) == {"--r10-wps", "--w-r10-wps", "--r10-wps-labels", "--r10-wps-labels-md5"} <= set(p["required_flags"])
    assert "--w-r10-wps" in p["required_positive"]
    assert p["required_values"]["--r10-wps-labels-md5"] == MD5                          # the store exists: the md5 is a pinned VALUE
    if pin_open:
        assert "--w-r10-wps" not in p["required_values"]                                # unknown until calibrated
    else:
        assert p["required_values"]["--w-r10-wps"] == str(LG._R10W_DOSE_CAL["w"])       # pinned once written
    assert "--r10-wps-labels" not in p["required_values"]                               # the path stays free
    assert p["required_values"]["--grad-share-terms"] == GS_TERMS == LG.R10W_GS_TERMS   # S2.2: the instrument values are pinned for THIS profile
    assert p["required_values"]["--grad-share-at"] == GS_AT == LG.R10W_GS_AT


def test_profile_accepts_exactly_the_r10wps_argv(LG):
    r = _allowed_now(_rules(LG, LG.PROFILES["r10wps"], _argv(R10_ARGV)))
    assert r == [], r


@pytest.mark.parametrize("drop", ["--r10-wps", "--w-r10-wps", "--r10-wps-labels", "--r10-wps-labels-md5"])
def test_RED_a_lever_flag_missing_is_refused_by_name(LG, drop):
    a = _argv(R10_ARGV)
    i = a.index(drop)
    b = a[:i] + a[i + (1 if drop == "--r10-wps" else 2):]
    r = _allowed_now(_rules(LG, LG.PROFILES["r10wps"], b))
    assert any(drop in x for x in r), r


def test_RED_a_wrong_labels_md5_is_refused(LG):
    a = _argv(R10_ARGV)
    a[a.index("--r10-wps-labels-md5") + 1] = "0" * 32
    r = _allowed_now(_rules(LG, LG.PROFILES["r10wps"], a))
    assert any("--r10-wps-labels-md5" in x for x in r), r


@pytest.mark.parametrize("extra", [["--r10-bev-sem"], ["--online-pdm-scorer"]])
def test_RED_a_stacked_lever_is_refused(LG, extra):
    r = _allowed_now(_rules(LG, LG.PROFILES["r10wps"], _argv(R10_ARGV) + extra))
    assert any(extra[0] in x for x in r), (extra, r)
    assert not [x for x in _allowed_now(_rules(LG, LG.PROFILES["r10wps"], _argv(R10_ARGV))) if extra[0] in x]       # the control: absent -> not refused


def _dose_set(argv, flag, value):
    a = list(argv)
    a[a.index(flag) + 1] = value
    return a


def test_GREEN_the_amendment2_argv_carries_the_five_dose_flags_and_the_profile_requires_them(LG):
    """The committed argv loads, carries Amendment 2's exact dose values, and the profile REQUIRES each (flag and value); the legacy `forbidden` entry for the controller is gone."""
    a = _argv(R10_ARGV)
    assert LG.R10W_DOSE_FLAGS == dict(zip(DOSE[::2], DOSE[1::2]))
    assert a[-len(DOSE):] == DOSE
    p = LG.PROFILES["r10wps"]
    for f, v in LG.R10W_DOSE_FLAGS.items():
        assert f in p["required_flags"] and p["required_values"][f] == v, f
    assert "--r10-dose-terms" not in [f for fl, _ in p["forbidden_levers"] for f in fl]
    assert {"--r10-bev-sem", "--online-pdm-scorer"} <= {f for fl, _ in p["forbidden_levers"] for f in fl}
    assert _allowed_now(_rules(LG, p, a)) == []


def test_RED_amendment2_the_controller_off_is_refused(LG):
    """(a) the r10wps argv WITHOUT `--r10-dose-terms` (the pre-Amendment-2 fixed-weight form): refused by name."""
    a = _argv(R10_ARGV)
    i = a.index("--r10-dose-terms")
    b = a[:i] + a[i + 2:]
    r = _allowed_now(_rules(LG, LG.PROFILES["r10wps"], b))
    assert any("--r10-dose-terms" in x for x in r), r


def test_RED_amendment2_a_wrong_band_is_refused(LG):
    """(b) band 0.05,0.20 (!= the sealed 0.05,0.15)."""
    r = _allowed_now(_rules(LG, LG.PROFILES["r10wps"], _dose_set(_argv(R10_ARGV), "--r10-dose-band", "0.05,0.20")))
    assert any("--r10-dose-band" in x for x in r), r


def test_RED_amendment2_a_wrong_cadence_is_refused(LG):
    """(c) every 250 (the code default, != the sealed 500: R10-BEV's cadence)."""
    r = _allowed_now(_rules(LG, LG.PROFILES["r10wps"], _dose_set(_argv(R10_ARGV), "--r10-dose-every", "250")))
    assert any("--r10-dose-every" in x for x in r), r


@pytest.mark.parametrize("flag,bad", [("--r10-dose-damping", "1.0"), ("--r10-dose-w-hi", "100.0"), ("--r10-dose-terms", "r10_wps,tac_v6")])
def test_RED_amendment2_every_other_dose_value_drift_is_refused(LG, flag, bad):
    r = _allowed_now(_rules(LG, LG.PROFILES["r10wps"], _dose_set(_argv(R10_ARGV), flag, bad)))
    assert any(flag in x for x in r), (flag, r)


def test_RED_amendment2_the_bev_lever_stays_forbidden_with_the_controller_on(LG):
    """(d) `--r10-bev-sem` added to the Amendment 2 argv: still refused (one lever per arm)."""
    r = _allowed_now(_rules(LG, LG.PROFILES["r10wps"], _argv(R10_ARGV) + ["--r10-bev-sem"]))
    assert any("--r10-bev-sem" in x for x in r), r


def test_amendment2_the_dose_flags_parse_in_the_trainer_and_the_smoke_forces_one_controller_firing(LG):
    """The five values parse with the trainer's own parsers (format MEASURED, r10_dose_wire.py), the static dose rule is clean, and `smoke_argv` rewrites `--r10-dose-every`
    to the smoke's last logged row, so G-LIVE's `r10dose_live_reasons` sees EXACTLY ONE firing (and refuses a smoke with none, and a zero share for r10_wps)."""
    from tanitad.train import r10_dose_wire as W
    a = _calibrated(_argv(R10_ARGV))
    assert W.parse_terms("r10_wps") == ["r10_wps"] or tuple(W.parse_terms("r10_wps")) == ("r10_wps",)
    assert tuple(W.parse_band("0.05,0.15")) == (0.05, 0.15)
    assert W.parse_w_hi("109.0", ["r10_wps"])[0] == {"r10_wps": 109.0}
    assert LG.r10dose_static_reasons(a)[0] == []
    sm, dep = LG.smoke_argv(a, 100, 50)
    assert sm[sm.index("--r10-dose-every") + 1] == "100" and "--r10-dose-every" in dep
    firing = {"step": 100, "dose_norm_total": 1.0, "dose_r10_wps_share": 0.01, "dose_r10_wps_w": 93.4, "dose_r10_wps_clamped": 0.0}
    assert LG.r10dose_live_reasons(a, [{"step": 50}, firing])[0] == []
    assert LG.r10dose_live_reasons(a, [{"step": 50}, {"step": 100}])[0]                                      # no firing: refused
    assert LG.r10dose_live_reasons(a, [dict(firing, dose_r10_wps_share=0.0)])[0]                              # zero share: refused
    assert LG.r10dose_live_reasons(a, [{k: v for k, v in firing.items() if k != "dose_r10_wps_w"}])[0]        # no weight: refused


def test_RED_a1xc_argv_does_not_satisfy_r10wps_and_x4c_is_still_clean(LG):
    r = _allowed_now(_rules(LG, LG.PROFILES["r10wps"], _argv(X4C_ARGV)))
    assert any("--r10-wps" in x for x in r)
    assert _allowed_now(_rules(LG, LG.PROFILES["refcv8-nt-x4c"], _argv(X4C_ARGV))) == []


def test_x4c_profile_is_not_moved_by_the_new_profile(LG):
    assert LG.PROFILES["refcv8-nt-x4c"] == LG._nt_x4_profile("x4c")
    assert "--r10-wps" not in LG.PROFILES["refcv8-nt-x4c"]["required_flags"]
    x, r = LG.PROFILES["refcv8-nt-x4c"], LG.PROFILES["r10wps"]
    diff = sorted(k for k in set(x) | set(r) if x.get(k) != r.get(k))
    want = ["forbidden_levers", "forbidden_values", "forbidden_values_why", "name", "open_items", "required_flags", "required_flags_why",
            "required_positive", "required_values", "required_values_why"]
    if LG._R10W_DOSE_CAL is not None:                                                    # pin written (PREREG blob pinned too): no open item is left, so `open_items` equals x4c's
        assert list(r["open_items"]) == list(x["open_items"]) == []
        want.remove("open_items")
    else:
        assert r["open_items"] != x["open_items"]
    assert diff == want


def test_the_other_r10_profiles_are_not_moved(LG):
    assert LG.PROFILES["r10bev"] == LG._r10bev_profile() and LG.PROFILES["r10scr"] == LG._r10scr_profile()
    assert "--r10-wps" not in LG.PROFILES["r10bev"]["required_flags"] and "--r10-wps" not in LG.PROFILES["r10scr"]["required_flags"]


# ------------------------------------------------------------------------------------------------------------------------------ #
# the PENDING-CALIBRATION placeholder is REFUSED, and a calibrated weight is pinned
# ------------------------------------------------------------------------------------------------------------------------------ #
def test_the_committed_argv_carries_the_pin_state(LG):
    a = _argv(R10_ARGV)
    if LG._R10W_DOSE_CAL is None:                                                        # pin open: the committed argv is the placeholder form
        assert a[a.index("--w-r10-wps") + 1] == PENDING
    else:                                                                                # pin written: EXACTLY the pin's value, no placeholder left
        assert a[a.index("--w-r10-wps") + 1] == str(LG._R10W_DOSE_CAL["w"]) and PENDING not in a


def test_RED_pending_calibration_is_refused_by_name_the_profile_does_not_accept_an_unmeasured_dose(LG, monkeypatch):
    monkeypatch.setattr(LG, "_R10W_DOSE_CAL", None)                                      # the pin OPEN, whatever the tip says: this is the placeholder-refusal arm
    prof, a = LG._r10wps_profile(), H.wps_pending(_argv(R10_ARGV))                       # the placeholder PLANTED into a copy
    r = [x for x in _refusals(LG, prof, a) if "--w-r10-wps" in x and PENDING in x and "REFUSED" in x]
    assert r, _refusals(LG, prof, a)


def test_RED_with_the_pin_written_the_placeholder_and_a_wrong_dose_are_refused_by_flag(LG, monkeypatch):
    """The same arm against a WRITTEN pin (the real one when the MM has written it, else a stand-in set here): the placeholder and 1.5x the pin are refused."""
    if LG._R10W_DOSE_CAL is None:
        monkeypatch.setattr(LG, "_R10W_DOSE_CAL", {"w": CAL_W})
    prof, w = LG._r10wps_profile(), str(LG._R10W_DOSE_CAL["w"])
    good = H.set_vals(_argv(R10_ARGV), {"--w-r10-wps": w})
    assert _allowed_now(_refusals(LG, prof, good)) == [] and not [x for x in _refusals(LG, prof, good) if "--w-r10-wps" in x]      # the control: the pin's own value is clean
    for bad in (PENDING, H.wrong_w(w)):
        assert any("--w-r10-wps" in x for x in _refusals(LG, prof, H.set_vals(good, {"--w-r10-wps": bad}))), bad


def test_the_written_pin_is_consistent_with_the_committed_argv_and_the_trainer(LG):
    """Only when the pin is written: w is a 3-sf string, the argv carries exactly it, the profile accepts it, the trainer's own pin accepts it."""
    p = LG._R10W_DOSE_CAL
    if p is None:
        pytest.skip("the R10W pin is open: nothing to cross-check (the PENDING state is asserted above)")
    assert H.r3(p["w"]) == str(p["w"]), p
    a = _argv(R10_ARGV)
    assert H.val_of(a, "--w-r10-wps") == str(p["w"])
    assert _allowed_now(_refusals(LG, LG.PROFILES["r10wps"], a)) == []
    _pin(a)


def test_GREEN_a_calibrated_numeric_dose_is_not_refused_but_the_token_stays_open_until_the_pin_is_written(LG):
    a = H.wps_calibrated(LG, _argv(R10_ARGV))                                            # the pin's own value when written, else the stand-in
    assert _allowed_now(_refusals(LG, LG.PROFILES["r10wps"], a)) == []
    assert not [x for x in _refusals(LG, LG.PROFILES["r10wps"], a) if PENDING in x]       # the control for the RED above
    assert ("R10W-CALIBRATION" in {i["id"] for i in LG.PROFILES["r10wps"]["open_items"]}) == (LG._R10W_DOSE_CAL is None)    # open exactly until the pin is written


def test_the_calibration_pin_closes_the_open_item_and_pins_the_literal(LG, monkeypatch):
    monkeypatch.setattr(LG, "_R10W_DOSE_CAL", {"w": CAL_W})
    p = LG._r10wps_profile()
    assert "R10W-CALIBRATION" not in {i["id"] for i in p["open_items"]} and "R10W-PREREG" not in {i["id"] for i in p["open_items"]}
    assert p["required_values"]["--w-r10-wps"] == CAL_W
    good = _calibrated(_argv(R10_ARGV))
    assert _allowed_now(_refusals(LG, p, good)) == []                                    # the measured literal passes
    for bad in ("1.0", PENDING):
        b = list(good)
        b[b.index("--w-r10-wps") + 1] = bad
        assert any("--w-r10-wps" in x for x in _refusals(LG, p, b)), bad                 # a DIFFERENT value, or the placeholder, is refused


def test_the_prereg_pin_closes_its_open_item_and_the_open_item_reappears_if_the_pin_is_removed_or_changed(LG, monkeypatch):
    assert LG._R10W_PREREG_BLOB == PREREG_BLOB and len(PREREG_BLOB) == 40               # the seal: changing the blob fails HERE (a re-seal is a reviewed edit of this test too)
    assert "R10W-PREREG" not in {i["id"] for i in LG._r10wps_profile()["open_items"]}
    monkeypatch.setattr(LG, "_R10W_PREREG_BLOB", None)                                  # the control: the open item reappears without the pin
    assert "R10W-PREREG" in {i["id"] for i in LG._r10wps_profile()["open_items"]}


def test_S22_the_grad_share_values_are_required_for_r10wps_only(LG):
    p = LG.PROFILES["r10wps"]
    assert _allowed_now(_rules(LG, p, _argv(R10_ARGV))) == []                           # the committed argv carries them: clean
    for flag, old in (("--grad-share-terms", "tac_v6,map_hires"), ("--grad-share-at", "18700,24950")):
        a = _argv(R10_ARGV)
        a[a.index(flag) + 1] = old                                                      # A1X-C's value (the dropped r10_wps term / the 4 missing rows)
        assert any(flag in x for x in _allowed_now(_rules(LG, p, a))), (flag, "R10-WPS must refuse A1X-C's value")
    for flag in ("--grad-share-terms", "--grad-share-at"):                              # the base and every sibling keep A1X-C's literals, byte for byte
        for name in ("refcv8-nt-x4c", "r10bev", "r10scr"):
            assert LG.PROFILES[name]["required_values"].get(flag) == {"--grad-share-terms": None, "--grad-share-at": "18700,24950"}[flag], (name, flag)   # the base never pinned the terms (the argv carries them); R10-WPS is the first to
    a = _argv(X4C_ARGV)
    assert _allowed_now(_rules(LG, LG.PROFILES["refcv8-nt-x4c"], a)) == []
    a[a.index("--grad-share-at") + 1] = GS_AT
    assert any("--grad-share-at" in x for x in _allowed_now(_rules(LG, LG.PROFILES["refcv8-nt-x4c"], a)))   # x4c refuses the R10-WPS rows


# ------------------------------------------------------------------------------------------------------------------------------ #
# the trainer side: the arm's lever is reachable and the placeholder cannot be parsed
# ------------------------------------------------------------------------------------------------------------------------------ #
def _pin(argv):
    import refc_v3_train as T
    from tanitad.refs import refcv10_wps as W
    W.pin_args(T.build_parser().parse_args(argv))


def test_the_trainer_pin_accepts_the_calibrated_arm_and_the_default():
    _pin(_calibrated(_argv(R10_ARGV)))
    _pin(_argv(X4C_ARGV))


def test_the_trainer_cannot_parse_the_placeholder(LG):
    import refc_v3_train as T
    with pytest.raises(SystemExit):                                                      # argparse: `PENDING-CALIBRATION` is not a float
        T.build_parser().parse_args(H.wps_pending(_argv(R10_ARGV)))


def test_glive_has_a_rule_for_the_weight_and_the_lever_off_has_no_term(LG):
    import refc_v3_train as T
    args = T.build_parser().parse_args(_calibrated(_argv(R10_ARGV)))
    terms, problems = LG.declared_terms(T, args)
    assert problems == [], problems
    t = [x for x in terms if x["id"] == "w_r10_wps"]
    assert len(t) == 1 and "r10_wps" in t[0]["keys"]
    assert not [x for x in LG.declared_terms(T, T.build_parser().parse_args(_argv(X4C_ARGV)))[0] if x["id"] == "w_r10_wps"]
