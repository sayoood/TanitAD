"""R10-WPS (refcv10 P1): the launch-gate profile `r10wps` and its argv -- A1X-C's argv + EXACTLY ONE lever (four flags).

(a) the committed R10-WPS argv differs from A1X-C's in --out and the lever's four flags ONLY (the diff is the test's data);
(b) the profile accepts it (modulo the PENDING-CALIBRATION placeholder) and REFUSES, by name, one deliberate regression per lever flag, a wrong store md5, and each
    other R10 lever / the P4 dose controller stacked on it;
(c) `refcv8-nt-x4c` (A1X-C) is NOT moved by the new profile, and A1X-C's argv does not satisfy `r10wps` (the lever is required);
(d) every open item keeps a token from PASS, the PENDING-CALIBRATION placeholder is refused, and a written `_R10W_DOSE_CAL` pins the calibrated weight.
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

R10_ARGV = STACK / "ops/runs.d/nt-r10wps-s0.argv.json"
X4C_ARGV = STACK / "ops/runs.d/nt-a1x-cont-s0.argv.json"
TAU_RECORD = STACK / "tanitad/configs/refcv8_nav_compliance_tau_train4572.json"
ACK_FILE = STACK / "tanitad/configs/refcv8_nt/AMENDMENT_ACK_NT.txt"
ACK_PMAP = [("/home/nvidia/r8ns/nt/inputs", str(ACK_FILE.parent))]
PENDING = "PENDING-CALIBRATION"
MD5 = "a47f58b5a04e81a23cb1480df5814daf"                 # MEASURED, NAVTRAIN_FULL_V2.md / r10_wps_navtrain_v2.zip.build.json
LABELS = "/home/nvidia/r8ns/nt/labels/r10_wps/r10_wps_navtrain_v2.zip"
LEVER = ["--r10-wps", "--w-r10-wps", PENDING, "--r10-wps-labels", LABELS, "--r10-wps-labels-md5", MD5]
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
    a, b = _argv(X4C_ARGV), _argv(R10_ARGV)
    ia, ib = a.index("--out"), b.index("--out")
    assert a[ia + 1].endswith("nt-a1x-cont-s0") and b[ib + 1].endswith("nt-r10wps-s0")
    a2, b2 = list(a), list(b)
    a2[ia + 1] = b2[ib + 1] = "<out>"
    # PREREG_R10WPS sec. 8 S2.2: the ONLY two non-lever edits are the grad-share instrument's terms and rows (A1X-C's own values are asserted first, so this cannot pass vacuously)
    assert a2[a2.index("--grad-share-terms") + 1] == "tac_v6,map_hires" and a2[a2.index("--grad-share-at") + 1] == "18700,24950"
    a2[a2.index("--grad-share-terms") + 1] = GS_TERMS
    a2[a2.index("--grad-share-at") + 1] = GS_AT
    assert b2 == a2 + LEVER, "the R10-WPS argv must be A1X-C's argv + the four lever flags + the S2.2 grad-share terms/rows and nothing else"
    assert {18700, 24950} <= {int(x) for x in GS_AT.split(",")}                          # A1X-C's two rows stay paired
    for flag in ("--seed", "--init-from", "--steps", "--lr", "--opt", "--batch", "--ema-decay", "--window-starts", "--bev-source", "--bev-coupling", "--grad-share-every"):
        assert a[a.index(flag) + 1] == b[b.index(flag) + 1], flag                       # same seed, same warm restart, same schedule


def test_profile_exists_and_every_open_item_keeps_a_token_from_pass(LG):
    p = LG.PROFILES["r10wps"]
    assert p["name"] == "r10wps"
    ids = {i["id"] for i in p["open_items"]}
    assert "R10W-CALIBRATION" in ids                                                    # w_cal is not measured: no token can be PASS
    assert "R10W-PREREG" not in ids                                                     # CLOSED 2026-12-06: the MM's seal is pinned
    assert LG._R10W_PREREG_BLOB == PREREG_BLOB and LG._R10W_DOSE_CAL is None            # the git blob of the sealed PREREG_R10WPS.md (sec. 8 S1-S5); calibration open
    reasons = LG.open_item_reasons(p, _argv(R10_ARGV))
    assert any("OPEN ITEM R10W-CALIBRATION:" in r for r in reasons), reasons            # a PASS token needs every open item closed
    assert not any("R10W-PREREG" in r for r in reasons), reasons
    assert LG.R10W_LABELS_MD5 == MD5
    assert set(LG._R10W_LEVER_FLAGS) == {"--r10-wps", "--w-r10-wps", "--r10-wps-labels", "--r10-wps-labels-md5"} <= set(p["required_flags"])
    assert "--w-r10-wps" in p["required_positive"]
    assert p["required_values"]["--r10-wps-labels-md5"] == MD5                          # the store exists: the md5 is a pinned VALUE
    assert "--w-r10-wps" not in p["required_values"]                                    # unknown until calibrated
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


@pytest.mark.parametrize("extra", [["--r10-bev-sem"], ["--online-pdm-scorer"], ["--r10-dose-terms", "r10_wps"]])
def test_RED_a_stacked_lever_or_the_p4_controller_is_refused(LG, extra):
    r = _allowed_now(_rules(LG, LG.PROFILES["r10wps"], _argv(R10_ARGV) + extra))
    assert any(extra[0] in x for x in r), (extra, r)
    assert not [x for x in _allowed_now(_rules(LG, LG.PROFILES["r10wps"], _argv(R10_ARGV))) if extra[0] in x]       # the control: absent -> not refused


def test_RED_a1xc_argv_does_not_satisfy_r10wps_and_x4c_is_still_clean(LG):
    r = _allowed_now(_rules(LG, LG.PROFILES["r10wps"], _argv(X4C_ARGV)))
    assert any("--r10-wps" in x for x in r)
    assert _allowed_now(_rules(LG, LG.PROFILES["refcv8-nt-x4c"], _argv(X4C_ARGV))) == []


def test_x4c_profile_is_not_moved_by_the_new_profile(LG):
    assert LG.PROFILES["refcv8-nt-x4c"] == LG._nt_x4_profile("x4c")
    assert "--r10-wps" not in LG.PROFILES["refcv8-nt-x4c"]["required_flags"]
    x, r = LG.PROFILES["refcv8-nt-x4c"], LG.PROFILES["r10wps"]
    diff = sorted(k for k in set(x) | set(r) if x.get(k) != r.get(k))
    assert diff == ["forbidden_levers", "forbidden_values", "forbidden_values_why", "name", "open_items", "required_flags", "required_flags_why",
                    "required_positive", "required_values", "required_values_why"]


def test_the_other_r10_profiles_are_not_moved(LG):
    assert LG.PROFILES["r10bev"] == LG._r10bev_profile() and LG.PROFILES["r10scr"] == LG._r10scr_profile()
    assert "--r10-wps" not in LG.PROFILES["r10bev"]["required_flags"] and "--r10-wps" not in LG.PROFILES["r10scr"]["required_flags"]


# ------------------------------------------------------------------------------------------------------------------------------ #
# the PENDING-CALIBRATION placeholder is REFUSED, and a calibrated weight is pinned
# ------------------------------------------------------------------------------------------------------------------------------ #
def test_the_committed_argv_carries_the_pending_calibration_placeholder():
    a = _argv(R10_ARGV)
    assert a[a.index("--w-r10-wps") + 1] == PENDING


def test_RED_pending_calibration_is_refused_by_name_the_profile_does_not_accept_an_unmeasured_dose(LG):
    r = [x for x in _refusals(LG, LG.PROFILES["r10wps"], _argv(R10_ARGV)) if "--w-r10-wps" in x and PENDING in x and "REFUSED" in x]
    assert r, _refusals(LG, LG.PROFILES["r10wps"], _argv(R10_ARGV))


def test_GREEN_a_calibrated_numeric_dose_is_not_refused_but_the_token_stays_open_until_the_pin_is_written(LG):
    a = _calibrated(_argv(R10_ARGV))
    assert _allowed_now(_refusals(LG, LG.PROFILES["r10wps"], a)) == []
    assert not [x for x in _refusals(LG, LG.PROFILES["r10wps"], a) if PENDING in x]       # the control for the RED above
    assert "R10W-CALIBRATION" in {i["id"] for i in LG.PROFILES["r10wps"]["open_items"]}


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
        T.build_parser().parse_args(_argv(R10_ARGV))


def test_glive_has_a_rule_for_the_weight_and_the_lever_off_has_no_term(LG):
    import refc_v3_train as T
    args = T.build_parser().parse_args(_calibrated(_argv(R10_ARGV)))
    terms, problems = LG.declared_terms(T, args)
    assert problems == [], problems
    t = [x for x in terms if x["id"] == "w_r10_wps"]
    assert len(t) == 1 and "r10_wps" in t[0]["keys"]
    assert not [x for x in LG.declared_terms(T, T.build_parser().parse_args(_argv(X4C_ARGV)))[0] if x["id"] == "w_r10_wps"]
