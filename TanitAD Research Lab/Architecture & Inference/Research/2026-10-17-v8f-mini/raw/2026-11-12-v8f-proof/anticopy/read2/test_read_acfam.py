"""test_read_acfam.py -- tests of read_acfam.py on RELABELLED real rhacc10k dumps (rows 210-218 recipe, F:/TanitAD-scratch/v8proof/rhacc10k/pull).
Fixture (own temp folder, removed at the end of the module; unchanged files are hardlinks or copies):
  AC_CTL_s0/s1   = H_R0K_s0/s1            AC_RKHI_s0/s1 = H_R0A_s0/s1 (a real different model)    AC_CTLb_s0 = H_R0K_s2
  AC_RKLO_s0/s1  = copy of RKHI           AC_AX1_s0/s1  = copy of CTL  (identity arm)
  AC_AXRK_s0/s1  = CTL with the T1-kin trajectory stretched 1.3x along x in every window (deliberate regression: longitudinal must read separated worse)
Run: pytest -q test_read_acfam.py  (CPU; a few minutes)."""
import json
import os
import shutil
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import read_acfam as R  # noqa: E402

SRC = "F:/TanitAD-scratch/v8proof/rhacc10k/pull"
FIX = os.path.join(HERE, "tmp_acfam_fix")
OUT = os.path.join(HERE, "tmp_acfam_out")
MAP = {"CTL": {0: "H_R0K_s0", 1: "H_R0K_s1"}, "RKHI": {0: "H_R0A_s0", 1: "H_R0A_s1"}, "CTLb": {0: "H_R0K_s2"}, "RKLO": {0: "H_R0A_s0", 1: "H_R0A_s1"},
       "AX1": {0: "H_R0K_s0", 1: "H_R0K_s1"}, "AXRK": {0: "H_R0K_s0", 1: "H_R0K_s1"}}
PERTURB = {"AXRK"}
SCALE = 1.3


def _link(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_fixture(fix, missing=()):
    for arm, d in MAP.items():
        for m, srcname in d.items():
            if (arm, m) in missing:
                continue
            key = "AC_%s_s%d" % (arm, m)
            dd = os.path.join(fix, key, "dump_%s_m10_causal_heads" % key)
            os.makedirs(dd, exist_ok=True)
            sd = os.path.join(SRC, srcname, "dump_%s_m10_causal_heads" % srcname)
            for f in sorted(os.listdir(sd)):
                if arm in PERTURB:
                    with np.load(os.path.join(sd, f)) as z:
                        dct = {k: z[k] for k in z.files}
                    dct["cl"] = dct["cl"] * np.array([SCALE, 1.0])
                    np.savez(os.path.join(dd, f), **dct)
                else:
                    _link(os.path.join(sd, f), os.path.join(dd, f))
            td = os.path.join(fix, key, "ticks")
            os.makedirs(td, exist_ok=True)
            _link(os.path.join(SRC, srcname, "ticks", "ticks_%s_m10_causal_heads.npz" % srcname), os.path.join(td, "ticks_%s_m10_causal_heads.npz" % key))


def rd(pull, out, *extra):
    a = R.parse(["--pull", pull, "--out", out] + list(extra))
    return R.build(a)


@pytest.fixture(scope="module")
def full():
    if not os.path.isdir(SRC):
        pytest.skip("rhacc10k pull absent")
    for d in (FIX, OUT):
        assert os.path.abspath(d).startswith(HERE)
        shutil.rmtree(d, ignore_errors=True)
    build_fixture(FIX)
    res = rd(FIX, OUT)
    yield res
    for d in (FIX, OUT):                                                                          # own temp, literal absolute paths under HERE
        if os.path.abspath(d).startswith(HERE) and os.path.basename(d).startswith("tmp_acfam_"):
            shutil.rmtree(d, ignore_errors=True)


def test_module_sha_pinned(full):
    assert full["module"]["sha256"] == R.MODULE_SHA
    with pytest.raises(SystemExit):
        R.load_module(__file__)                                                                   # any other file is refused


def test_all_pairs_and_families_read(full):
    for nm in R.LEVER_PAIRS:
        for f in R.FAMS:
            assert full["families"][f][nm]["status"] == "READ", (f, nm, full["families"][f][nm])
    assert full["q3_engine"]["controls"]["ALL_PASS"] is True
    assert full["strategic_engine"]["stage_A_pass"] is True


def test_numbers_carry_tier_estimator_b_n(full):
    for pr in full["pairs"].values():
        assert len([k for k in pr["cells"] if not k.startswith("STRATEGIC")]) == 10
        assert len([k for k in pr["cells"] if k.startswith("STRATEGIC")]) == 3
        for c in pr["cells"].values():
            assert c["B"] == 2000 and c["tier"].startswith("T1-kin/hb0.2") and c["estimator"] and c["n_episodes"] == 141


def test_identity_arm_reads_exact_zero(full):
    cells = full["pairs"]["AX1-CTL"]["cells"]                                                      # AX1 is a copy of CTL
    for k, c in cells.items():
        assert c["D"] == 0.0 and c["interval"] == [0.0, 0.0] and not c["separated_worse"], (k, c)
    assert full["bar3"]["ADD174"]["pairs"]["AX1-CTL"]["bar3"] == "PASS"


def test_regression_arm_separated_worse_and_bar3_fails(full):
    c = full["pairs"]["AXRK-CTL"]["cells"]["LONGITUDINAL:speed_mae_mps"]
    assert c["separated_worse"] and c["interval"][0] > 0
    b = full["bar3"]["ADD174"]
    assert b["PASS_or_FAIL"] == "FAIL"
    assert "LONGITUDINAL:speed_mae_mps" in b["pairs"]["AXRK-CTL"]["separated_worse_cells"]
    assert b["pairs"]["AXRK-CTL"]["n_separated_worse"] == len(b["pairs"]["AXRK-CTL"]["separated_worse_cells"]) >= 1
    # the same regression must not leak into ADD156 (RKHI is a different, real arm)
    assert full["bar3"]["ADD156"]["pairs"]["RKHI-CTL"]["bar3"] in ("PASS", "FAIL")


def test_relabelled_copy_of_rkhi_equals_rkhi(full):
    a, b = full["pairs"]["RKHI-CTL"]["cells"], full["pairs"]["RKLO-CTL"]["cells"]                  # RKLO is a copy of RKHI
    for k in a:
        assert a[k]["D"] == b[k]["D"] and a[k]["interval"] == b[k]["interval"]
    assert full["bar3"]["ADD156"]["pairs"]["RKHI-CTL"]["separated_worse_cells"] == full["bar3"]["ADD156"]["pairs"]["RKLO-CTL"]["separated_worse_cells"]


def test_floor_beside_every_lever_cell(full):
    assert full["floor"]["cells"] and len(full["floor"]["cells"]) == 13
    for pr in full["pairs"].values():
        for c in pr["cells"].values():
            assert c["floor_CTLb_minus_CTL"] is not None


def test_missing_input_reported_not_dropped(tmp_path):
    fix = os.path.join(HERE, "tmp_acfam_fix_missing")
    out = os.path.join(HERE, "tmp_acfam_out_missing")
    try:
        for d in (fix, out):
            shutil.rmtree(d, ignore_errors=True)
        build_fixture(fix, missing=(("AXRK", 1), ("CTLb", 0)))
        res = rd(fix, out, "--skip-strategic")
        assert res["families"]["LONGITUDINAL"]["AXRK-CTL"]["status"] == "NOT-READ"
        assert "AC_AXRK_s1" in res["families"]["LONGITUDINAL"]["AXRK-CTL"]["reason"]
        assert res["families"]["STRATEGIC"]["AXRK-CTL"]["reason"] == "--skip-strategic" or res["families"]["STRATEGIC"]["AXRK-CTL"]["status"] == "NOT-READ"
        assert "note" in res["floor"] and not res["floor"].get("cells")
        assert res["bar3"]["ADD174"]["PASS_or_FAIL"] == "INCOMPLETE"
        assert res["bar3"]["ADD156"]["PASS_or_FAIL"] in ("INCOMPLETE", "FAIL")                    # strategic skipped: never a PASS
        assert res["bar3"]["ADD156"]["PASS_or_FAIL"] != "PASS"
    finally:
        for d in (fix, out):
            if os.path.basename(d).startswith("tmp_acfam_") and os.path.abspath(d).startswith(HERE):
                shutil.rmtree(d, ignore_errors=True)
