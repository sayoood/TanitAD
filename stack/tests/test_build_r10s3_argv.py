"""build_r10s3_argv.py: the S3 argv generator composes H and F argvs the gate accepts (stand-in pins), H and F differ only in R10S3_PAIR_FLAGS, a dosed lever is FIXED (controller off), and every RED arm refuses.

Evidence classes: MEASURED here (pytest). The gate's open values (admitted list, card blob, cost cap, the two md5s) are STAND-INS written into a profile COPY via `_r10s3_profile(...)`; nothing registered is touched.
WP19: the gate now implements PREREG_R10S3 sec. 9 item 3 (a dosed admitted lever = a FIXED dose, controller flags FORBIDDEN, weight == `_R10S3_FIXED_DOSE[lever]`): the dosed zero-reason checks run against the
REAL gate with `_R10S3_FIXED_DOSE` monkeypatched to the dose (no shim); the gate refuses a weight other than the pin, and the builder refuses a `--dose` that differs from a written pin.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import launch_gate as LG  # noqa: E402
import build_r10s3_argv as B  # noqa: E402

TAU_RECORD = STACK / "tanitad/configs/refcv8_nav_compliance_tau_train4572.json"
ACK_FILE = STACK / "tanitad/configs/refcv8_nt/AMENDMENT_ACK_NT.txt"
ACK_PMAP = [("/home/nvidia/r8ns/nt/inputs", str(ACK_FILE.parent))]
STR_MD5, CONST_MD5 = "1" * 32, "2" * 32
STANDINS = {"@@FILL:r10_str_labels@@": "/x/r10_str.zip", "@@FILL:r10_str_labels_md5@@": STR_MD5, "@@FILL:r10_hier_const@@": "/x/r10_hier_const.json",
            "@@FILL:r10_hier_const_md5@@": CONST_MD5, "@@FILL:r10_metric_cache@@": "/x/mc", "@@FILL:r10_pdm_code_dir@@": "/x/pdm", "@@FILL:r10_bev_labels@@": "/x/bev.zip",
            "@@FILL:r10_bev_labels_md5@@": LG.R10B_LABELS_MD5}
SETS = [((), {}), (("r10wps",), {"r10wps": "88.5"}), (("r10scr",), {}), (("r10wps", "r10scr"), {"r10wps": "88.5"}), (("p3wpi",), {}), (("r10bev", "r10scr"), {"r10bev": "17.2"})]
IDS = ["none", "wps", "scr", "wps+scr", "p3wpi", "bev+scr"]


@pytest.fixture(autouse=True)
def _fixed_dose_pins_unwritten(request, monkeypatch):
    """close_s3_pins.py writes `_R10S3_FIXED_DOSE['r10bev']` (once R10-BEV is admitted); these tests are about the builder against UNWRITTEN pins (they pass their own stand-in doses, and the
    builder refuses a dose that differs from a written pin). The written-pin state is the last test of this file, which reads the REAL registered state."""
    if request.node.originalname == "test_the_committed_manifests_pass_the_REGISTERED_profile_once_the_pins_are_closed":
        return
    monkeypatch.setattr(LG, "_R10S3_FIXED_DOSE", {"r10wps": None, "r10bev": None})


def fill(argv):
    return [STANDINS.get(t, t) for t in argv]


def prof(arm, adm):
    return LG._r10s3_profile(arm, adm, hier_const_md5=CONST_MD5, str_labels_md5=STR_MD5, prereg_blob="3" * 40, cost_cap="10.5", decided=True, fixed_dose=LG._R10S3_FIXED_DOSE)


def rules(arm, adm, argv):
    return LG.profile_argv_rules(prof(arm, adm), argv, {"nav_tau_record": str(TAU_RECORD)}, ACK_PMAP)[0]


def gate_ok(adm, doses, docs, monkeypatch):
    if doses:                                                                  # the MM's measurement (stand-in): the pin the gate requires
        monkeypatch.setattr(LG, "_R10S3_FIXED_DOSE", dict(LG._R10S3_FIXED_DOSE, **doses))
    h, f = fill(docs["h"]["argv"]), fill(docs["f"]["argv"])
    return rules("h", adm, h), rules("f", adm, f), LG.r10s3_pair_reasons(h, f)


@pytest.mark.parametrize("adm,doses", SETS, ids=IDS)
def test_generated_argvs_pass_the_gate_with_zero_reasons(adm, doses, monkeypatch):
    docs = B.build(adm, doses)
    rh, rf, rp = gate_ok(adm, doses, docs, monkeypatch)
    assert rh == [] and rf == [] and rp == [], (rh, rf, rp)
    for arm in "hf":
        assert LG.r10s3_argv_reasons(prof(arm, adm), fill(docs[arm]["argv"]))[0] == []
        assert docs[arm]["run"] == f"nt-r10s3{arm}-s0"


def test_the_real_gate_accepts_a_fixed_dose_argv_once_the_pin_is_written_and_names_the_open_item_before(monkeypatch):
    """WP18 Q1 resolved (WP19): with the pin unwritten the profile carries the open item and requires no weight value; with the pin written the REAL gate accepts the builder's argv (controller flags absent)."""
    for lever, dose in (("r10wps", "88.5"), ("r10bev", "17.2")):
        adm, doses = (lever,), {lever: dose}
        monkeypatch.setattr(LG, "_R10S3_FIXED_DOSE", {"r10wps": None, "r10bev": None})   # this test calls monkeypatch.undo() per lever, which also undoes the autouse fixture: re-state the unwritten pin
        docs = B.build(adm, doses)
        assert LG._R10S3_FIXED_DOSE[lever] is None
        assert f"R10S3-FIXDOSE-{lever}" in {i["id"] for i in prof("h", adm)["open_items"]}
        monkeypatch.setattr(LG, "_R10S3_FIXED_DOSE", dict(LG._R10S3_FIXED_DOSE, **doses))
        assert f"R10S3-FIXDOSE-{lever}" not in {i["id"] for i in prof("h", adm)["open_items"]}
        for arm in "hf":
            assert rules(arm, adm, fill(docs[arm]["argv"])) == []
        monkeypatch.undo()


@pytest.mark.parametrize("adm,doses", SETS, ids=IDS)
def test_h_and_f_differ_only_in_the_pair_flags(adm, doses):
    docs = B.build(adm, doses)
    ph, pf = dict(), dict()
    for d, argv in ((ph, docs["h"]["argv"]), (pf, docs["f"]["argv"])):
        for f, v in LG.flag_pairs(argv):
            d.setdefault(f, []).append(tuple(v))
    diff = {f for f in set(ph) | set(pf) if ph.get(f) != pf.get(f)}
    assert diff == set(LG.R10S3_PAIR_FLAGS), diff
    assert ph["--r10-hier-feed"] == [("live",)] and pf["--r10-hier-feed"] == [("const",)]
    assert not any(f in ph for f in LG.R10S3_CONST_FLAGS) and all(f in pf for f in LG.R10S3_CONST_FLAGS)


@pytest.mark.parametrize("adm,doses", SETS, ids=IDS)
def test_every_L8_flag_and_value_is_present_and_the_instrument_is_the_gates(adm, doses):
    for arm in "hf":
        a = B.build(adm, doses)[arm]["argv"]
        for f in LG.R10S3_L8_FLAGS:
            assert LG.has_flag(a, f), f
        for f, v in LG.R10S3_L8_VALUES.items():
            assert LG.flag_values(a, f) == [v], f                                        # includes --uplink-grad on and --stop-at-step 21837 (defaults that would disable)
        t, at = LG.r10s3_instrument(LG.r10s3_validate_admitted(adm))
        assert LG.flag_values(a, "--grad-share-terms") == [t] and LG.flag_values(a, "--grad-share-at") == [at]
        assert any("@@FILL" in x for x in a)                                           # the placeholders survive in the written argv


def test_placeholders_for_the_labels_and_the_const_table():
    d = B.build((), {})
    assert LG.flag_values(d["h"]["argv"], "--r10-str-labels-md5") == ["@@FILL:r10_str_labels_md5@@"]
    assert LG.flag_values(d["f"]["argv"], "--r10-hier-const") == ["@@FILL:r10_hier_const@@"]
    assert not any("@@FILL" in x for x in B.build((), {})["h"]["argv"] if "labels" not in x and "str" not in x and "r10_" not in x)


def test_a_lever_block_is_its_S2_argv_verbatim_and_a_dosed_one_is_fixed_with_the_controller_off():
    a = B.build(("r10scr",), {})["h"]["argv"]
    s2 = json.loads((B.RUNS_D / "nt-r10scr-s0.argv.json").read_text(encoding="utf-8"))["argv"]
    for f, v in B.lever_block("r10scr", json.loads((B.RUNS_D / "nt-a1x-cont-s0.argv.json").read_text(encoding="utf-8"))["argv"], B.RUNS_D):
        assert LG.flag_values(a, f) == list(v) == LG.flag_values(s2, f)
    a = B.build(("r10wps",), {"r10wps": "88.5"})["h"]["argv"]
    assert LG.flag_values(a, "--w-r10-wps") == ["88.5"] and not any(LG.has_flag(a, f) for f in LG.R10W_DOSE_FLAGS)
    assert LG.has_flag(a, "--r10-wps") and LG.flag_values(a, "--r10-wps-labels-md5") == [LG.R10W_LABELS_MD5]
    a = B.build(("r10bev",), {"r10bev": "17.2"})["h"]["argv"]
    assert LG.flag_values(a, "--w-r10-bev-sem") == ["17.2"] and not any(LG.has_flag(a, f) for f in B.DOSE_SPEC["r10bev"][1])


def test_the_seed1_pair_names_reseed_and_passes_the_pair_rule():
    d = B.build((), {}, pair_seed=1)
    assert d["h"]["run"] == "nt-r10s3h-s1" and LG.flag_values(d["f"]["argv"], "--r10-reseed") == ["1"]
    assert LG.r10s3_pair_reasons(fill(d["h"]["argv"]), fill(d["f"]["argv"])) == []
    assert rules("h", (), fill(d["h"]["argv"])) == []


# ------------------------------------------------------------------------------------------------------------------------------------- RED arms
def test_RED_dropping_one_L8_flag_is_refused_by_the_gate():
    docs = B.build((), {})
    for drop in list(LG.R10S3_L8_VALUES) + ["--r10-tgp", "--r10-strategic-tac"]:
        a = fill(docs["h"]["argv"])
        assert rules("h", (), a) == []                                                  # control: the full argv is clean
        r = rules("h", (), LG.set_flag(a, drop, None))
        assert r and any(drop in x for x in r), (drop, r)


def test_RED_f_with_a_live_feed_is_refused_by_the_pair_rule_and_the_profile():
    docs = B.build((), {})
    h, f = fill(docs["h"]["argv"]), fill(docs["f"]["argv"])
    bad = LG.set_flag(f, "--r10-hier-feed", ["live"])
    assert LG.r10s3_pair_reasons(h, bad) and any("--r10-hier-feed" in x for x in rules("f", (), bad))


@pytest.mark.parametrize("lever", ["r10wps", "r10bev"])
def test_RED_a_dosed_lever_without_dose_is_refused(lever):
    with pytest.raises(B.Refused, match="--dose"):
        B.build((lever,), {})
    assert B.main(["--admitted", lever, "--out-dir", "x"]) == 3


def test_RED_dose_for_an_undosed_or_unadmitted_lever_two_dosed_levers_and_bad_inputs_refuse():
    for adm, doses in (((), {"r10wps": "9"}), (("r10scr",), {"r10scr": "9"}), (("r10bev", "r10wps"), {"r10bev": "1", "r10wps": "1"}), (("nope",), {})):
        with pytest.raises(B.Refused):
            B.build(adm, doses)
    for bad in ("r10wps=0", "r10wps=-1", "r10wps", "r10wps=x", "r10wps=1,r10wps=2"):
        with pytest.raises(B.Refused):
            B.parse_doses([bad])
    with pytest.raises(B.Refused):
        B.build((), {}, pair_seed=-1)


def test_RED_the_gate_catches_a_drifted_generated_argv():
    docs = B.build(("r10scr",), {})
    a = fill(docs["h"]["argv"])
    assert rules("h", ("r10scr",), a) == []
    assert rules("h", ("r10scr",), LG.set_flag(a, "--uplink-grad", ["off"]))
    assert rules("h", ("r10scr",), LG.set_flag(a, "--online-pdm-scorer", None))


# ------------------------------------------------------------------------------------------------------------------------------------- the CLI
def test_cli_writes_and_check_is_silent_on_a_match_and_fails_on_a_difference(tmp_path, capsys):
    out = tmp_path / "o"
    assert B.main(["--admitted", "r10scr", "--out-dir", str(out)]) == 0
    capsys.readouterr()
    assert B.main(["--admitted", "r10scr", "--out-dir", str(out), "--check"]) == 0
    assert capsys.readouterr().out == ""
    p = out / "nt-r10s3f-s0.argv.json"
    p.write_bytes(p.read_bytes().replace(b"const", b"cOnst", 1))                        # RED: a hand edit
    assert B.main(["--admitted", "r10scr", "--out-dir", str(out), "--check"]) == 1
    assert B.main(["--admitted", "none", "--out-dir", str(out), "--check"]) == 1       # a different admitted set is a different file
    assert sorted(x.name for x in out.iterdir()) == ["nt-r10s3f-s0.argv.json", "nt-r10s3h-s0.argv.json"]
    raw = (out / "nt-r10s3h-s0.argv.json").read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")


def test_RED_a_dose_other_than_the_one_the_profile_names_is_refused(monkeypatch):
    docs = B.build(("r10wps",), {"r10wps": "88.5"})
    monkeypatch.setattr(LG, "_R10S3_FIXED_DOSE", {"r10wps": "77.0", "r10bev": None})        # the pin names 77.0; the argv carries 88.5
    r = rules("h", ("r10wps",), fill(docs["h"]["argv"]))
    assert r and any("--w-r10-wps" in x for x in r), r


@pytest.mark.parametrize("lever,pin,dose", [("r10wps", "77.0", "88.5"), ("r10bev", "9.9", "17.2")])
def test_RED_the_builder_refuses_a_dose_that_differs_from_a_written_pin_and_accepts_the_equal_one(monkeypatch, lever, pin, dose):
    assert B.build((lever,), {lever: dose})                                                 # CONTROL: no pin written -> any measured dose is built
    monkeypatch.setattr(LG, "_R10S3_FIXED_DOSE", dict(LG._R10S3_FIXED_DOSE, **{lever: pin}))
    with pytest.raises(B.Refused, match="differs from the gate's pin"):
        B.build((lever,), {lever: dose})
    assert B.main(["--admitted", lever, "--dose", f"{lever}={dose}", "--out-dir", "x"]) == 3
    docs = B.build((lever,), {lever: pin})                                                  # the equal dose (also written as 77 / 77.00) is accepted
    assert LG.flag_values(docs["h"]["argv"], DOSE_FLAG[lever]) == [pin]
    assert B.build((lever,), {lever: pin + "0"})


DOSE_FLAG = {"r10wps": "--w-r10-wps", "r10bev": "--w-r10-bev-sem"}


def test_the_committed_manifests_pass_the_REGISTERED_profile_once_the_pins_are_closed():
    """The REAL registered state, the one `close_s3_pins.py` writes: once `R10S3_ADMITTED_S2` is decided, the two manifests committed in ops/runs.d are the builder's bytes for exactly that admitted
    set and fixed dose, and the REGISTERED profiles (not a stand-in copy) accept them with the real md5 pins -- the only reason left may be the PI's open cost cap. Pins open -> skipped."""
    adm = LG.R10S3_ADMITTED_S2
    if adm is None:
        pytest.skip("the S3 pins are still open (close_s3_pins.py has not run)")
    assert LG._R10S3_STR_LABELS_MD5 and LG._R10S3_HIER_CONST_MD5 and LG._R10S3_PREREG_BLOB, "R10S3_ADMITTED_S2 is decided but another pin is still open"
    doses = {k: v for k, v in LG._R10S3_FIXED_DOSE.items() if k in adm and v is not None}
    docs = B.build(adm, doses)
    real = dict(STANDINS, **{"@@FILL:r10_str_labels_md5@@": LG._R10S3_STR_LABELS_MD5, "@@FILL:r10_hier_const_md5@@": LG._R10S3_HIER_CONST_MD5})
    for arm in "hf":
        p = B.RUNS_D / f"nt-r10s3{arm}-s0.argv.json"
        assert p.read_bytes() == B.render(docs[arm]), f"{p.name} is not the builder's output for admitted={adm} doses={doses}"
        argv = [real.get(t, t) for t in docs[arm]["argv"]]
        reasons = LG.profile_argv_rules(LG.PROFILES[f"r10s3-{arm}"], argv, {"nav_tau_record": str(TAU_RECORD)}, ACK_PMAP)[0]
        assert [x for x in reasons if "OPEN ITEM R10S3-COSTCAP" not in x] == [], reasons
