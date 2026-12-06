"""test_assemble_axrk4.py -- reproduces the BANKED AXRK numbers through the AXRK4 assemblers with AXRK substituted for AXRK4 (dose reference AX1 stands in for AXRK), and fails on deliberate regressions.
Run (CPU, ~2 min): C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -B -m pytest -q next_arms/test_assemble_axrk4.py   Temp folder is removed at the end of the module."""
import json, os, shutil, subprocess, sys, tempfile
import pytest
V = "F:/TanitAD-scratch/v8proof"; R = "C:/Users/Admin/v8proof_reads"; PY = sys.executable
A_READS = V + "/anticopy/read2/assemble_reads_axrk4.py"; A_FAM = V + "/anticopy/read2/read_acfam_axrk4.py"; A_ASM = V + "/anticopy/b2fam/read/assemble_acfam_axrk4.py"; A_HR = V + "/next_arms/headread/summarise_headread_axrk4.py"
HEADWAY = V + "/headway"
TMP = tempfile.mkdtemp(prefix="axrk4asm_")
J = lambda p: json.load(open(p, encoding="utf-8"))
def run(args, env=None, cwd=None):
    e = dict(os.environ); e.update({"CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}); e.update(env or {})
    r = subprocess.run([PY, "-I", "-B"] + args, capture_output=True, text=True, encoding="utf-8", env=e, cwd=cwd)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    return r
def diff(x, y):
    """max abs numeric difference; inf on structural/string mismatch"""
    if isinstance(x, dict): return max([diff(x[k], y[k]) for k in x] + [0.0]) if set(x) == set(y) else float("inf")
    if isinstance(x, list): return max([diff(a, b) for a, b in zip(x, y)] + [0.0]) if len(x) == len(y) else float("inf")
    if isinstance(x, bool) or isinstance(y, bool): return 0.0 if x is y else float("inf")
    if isinstance(x, (int, float)) and isinstance(y, (int, float)): return abs(x - y)
    return 0.0 if x == y else float("inf")
def teardown_module(m): shutil.rmtree(TMP, ignore_errors=True)

@pytest.fixture(scope="module")
def reads():
    run([A_READS, "--arm", "AXRK", "--dose-ref", "AX1", "--out-dir", TMP + "/reads"])
    return J(TMP + "/reads/READ_A3A4_AXRK.json")
@pytest.fixture(scope="module")
def banked_reads(): return J(R + "/READ_A3A4.json")
@pytest.fixture(scope="module")
def fam():
    run([A_FAM, "--arm", "AXRK", "--dose-ref", "AX1", "--out", TMP + "/fam"])
    return J(TMP + "/fam/READ_ACFAM.json")
@pytest.fixture(scope="module")
def hw():
    v = V; rh = v + "/rhacc10k"
    env = {"HEADWAY_Q3DIR": v + "/spatial/q3", "HIERREP_STAGEB": v + "/pod/stageB", "TANITEVAL_ROOT": rh + "/tree/taniteval", "HEADWAY_JOIN": rh + "/pins/join_eval141.npz", "HEADWAY_BANK": v + "/res/cache/frames.npz"}
    run([HEADWAY + "/headway_read_r2.py", "read", "--t1-root", R + "/fam/pull", "--pairs", "AC_AXRK:AC_CTL,AC_AXRK:AC_RKHI,AC_AXRK:AC_AX1", "--seeds", "0,1", "--spread-arm", "AC_CTL", "--spread-seeds", "0,1", "--out-dir", TMP + "/hw"], env=env, cwd=HEADWAY)
    return J(TMP + "/hw/RESULT_HEADWAY.json")

def test_a3a4_reproduces_banked_axrk(reads, banked_reads):
    assert diff(reads["ADD174"]["AXRK_vs_RKHI_bar4"], banked_reads["ADD174"]["AXRK_vs_RKHI_bar4"]) == 0.0
    assert diff(reads["ADD174"]["unbinned_beside"]["AXRK"], banked_reads["ADD174"]["unbinned_beside"]["AXRK"]) == 0.0
    assert diff(reads["per_cell_deltas_beside"]["AXRK-RKHI near"], banked_reads["per_cell_deltas_beside"]["AXRK-RKHI near"]) == 0.0
    assert diff(reads["noise_floor_CTLb_minus_CTL_s0"], banked_reads["noise_floor_CTLb_minus_CTL_s0"]) == 0.0
    ctl = dict(reads["controls"]); extra = ctl.pop("arm_runs_present_init_readback")      # the one added key (AXRK4 assembler); every banked control key must reproduce exactly
    assert extra is True and diff(ctl, banked_reads["controls"]) == 0.0
    print("A3/A4 reproduction diff vs banked READ_A3A4.json: 0.0 (bars, unbinned, per-cell deltas, floor, controls)")

def test_dose_contrast_independent(reads):
    """AXRK minus AX1 dose arithmetic checked against the raw RESULT_IMAG files, s0 and s1, near bin"""
    def raw(label, pseudo): return J("%s/anticopy/%s/imag_near/imag/RESULT_IMAG_s%d.json" % (R, label, pseudo))
    d = reads["dose_contrast_beside"]["near"]["bar4_cells_vs_floor_beside"]["A3_L1k10_lead_gap_skill"]
    k = "L1|k10|lead_gap"
    for s, (pa, pb) in ((0, (9009, 9011)), (1, (9010, 9012))):
        exp = raw("AXRK_s%d" % s, pa)["A3"][k]["skill"] - raw("AX1_s%d" % s, pb)["A3"][k]["skill"]
        assert abs(d["diff_s%d" % s] - exp) == 0.0
    s4 = reads["dose_contrast_beside"]["near"]["bar4_cells_vs_floor_beside"]["A4_L1_slope"]
    exp = raw("AXRK_s0", 9009)["A4"]["L1|k10|lon|lead_gap"]["slope"] - raw("AX1_s0", 9011)["A4"]["L1|k10|lon|lead_gap"]["slope"]
    assert abs(s4["diff_s0"] - exp) == 0.0

def test_regression_swapped_reference_must_fail(banked_reads):
    run([A_READS, "--arm", "AXRK", "--ref", "AX1", "--dose-ref", "RKHI", "--out-dir", TMP + "/reads_swapped"])
    sw = J(TMP + "/reads_swapped/READ_A3A4_AXRK.json")
    assert diff(sw["ADD174"]["AXRK_vs_AX1_bar4"], banked_reads["ADD174"]["AXRK_vs_RKHI_bar4"]) != 0.0   # the comparison against the banked AXRK-vs-RKHI bars must NOT reproduce

def test_family_cells_reproduce_banked_axrk(fam):
    b = J(R + "/fam/read/acfam/READ_ACFAM.json")
    d1 = diff(fam["pairs"]["AXRK-CTL"]["cells"], b["pairs"]["AXRK-CTL"]["cells"]); d2 = diff(fam["pairs"]["AXRK-RKHI"]["cells"], b["pairs"]["AXRK-RKHI"]["cells"]); d3 = diff(fam["floor"]["cells"], b["floor"]["cells"])
    print("family reproduction diffs (max abs): AXRK-CTL %r, AXRK-RKHI %r, floor %r; cells %d/%d" % (d1, d2, d3, len(fam["pairs"]["AXRK-CTL"]["cells"]), len(fam["pairs"]["AXRK-RKHI"]["cells"])))
    assert d1 == 0.0 and d2 == 0.0 and d3 == 0.0
    assert fam["bar3"]["ADD174-AM4"]["PASS_or_FAIL"] == b["bar3"]["ADD174"]["PASS_or_FAIL"]
    assert set(fam["families"]) == {"LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC"} and all(any(v["status"] == "READ" for v in f.values()) for f in fam["families"].values())
    # regression: pairs swapped (A minus B vs reference) must not reproduce
    assert diff(fam["pairs"]["AXRK-CTL"]["cells"], b["pairs"]["AXRK-RKHI"]["cells"]) != 0.0

def test_assemble_reproduces_banked_result_acfam(reads, fam, hw):
    run([A_ASM, "--arm", "AXRK", "--dose-ref", "AX1", "--a3", TMP + "/reads/READ_A3A4_AXRK.json", "--fam", TMP + "/fam/READ_ACFAM.json", "--hw", TMP + "/hw/RESULT_HEADWAY.json", "--out", TMP + "/asm"])
    o = J(TMP + "/asm/RESULT_ACFAM_AXRK.json"); b = J(V + "/anticopy/b2fam/read/RESULT_ACFAM.json")
    assert {int(k): v for k, v in o["bars"].items()} == {int(k): v for k, v in b["cards"]["ADD174 AXRK"]["bars"].items()}
    assert o["controls_all_pass"] == b["controls_all_pass"] is True
    assert diff(o["headway"]["AXRK-CTL"], b["headway"]["AXRK-CTL"]) == 0.0 and diff(o["headway"]["AXRK-RKHI"], b["headway"]["AXRK-RKHI"]) == 0.0 and diff(o["headway"]["floor CTLb-CTL"], b["headway"]["floor CTLb-CTL"]) == 0.0
    assert diff(o["cells"]["AXRK-CTL"], b["cells"]["AXRK-CTL"]) == 0.0 and diff(o["cells"]["AXRK-RKHI"], b["cells"]["AXRK-RKHI"]) == 0.0 and diff(o["floor_cells"], b["floor_cells"]) == 0.0
    assert o["separated_worse_headway_cells_by_interval"]["AXRK-RKHI"] == b["separated_worse_headway_cells_by_interval"]["AXRK-RKHI"] == ["C"]
    assert o["name_written"] is None and "AUXIMAG" not in json.dumps(o["bars"])
    # regression: swapped bases (hw pairs read AXRK-RKHI in place of AXRK-CTL) must not reproduce
    assert diff(o["headway"]["AXRK-RKHI"], b["headway"]["AXRK-CTL"]) != 0.0

def test_headread_summary_reproduces_banked_axrk():
    run([A_HR, "--arm", "AXRK", "--dose-ref", "AX1", "--a3", TMP + "/reads/READ_A3A4_AXRK.json", "--out", TMP + "/hr"])
    o = J(TMP + "/hr/HEADREAD_SUMMARY_AXRK.json")["AXRK"]; c = o["cells"]
    raws = {s: J(V + "/next_arms/headread/out/AXRK_s%d/HEADREAD_AXRK_s%d.json" % (s, s)) for s in (0, 1)}
    for s in (0, 1):
        for k in c:
            assert c[k]["per_base"]["s%d" % s]["imag_minus_copy"] == raws[s]["cells"][k]["imag_minus_copy"]["delta_r2"]
            assert c[k]["per_base"]["s%d" % s]["control_a_ci"] == raws[s]["cells"][k]["enc_true_future"]["ci"]
    # NOTE section 3 beside read of AXRK x 1 (rounded as the NOTE prints them)
    assert [round(c["L1|k10"]["per_base"]["s%d" % s]["imag_minus_copy"], 3) for s in (0, 1)] == [-0.021, -0.035]
    assert [round(c["L2|k5"]["per_base"]["s%d" % s]["imag_minus_copy"], 3) for s in (0, 1)] == [0.453, 0.580]
    assert [round(c["L1|k10"]["per_base"]["s%d" % s]["control_a_r2"], 3) for s in (0, 1)] == [0.445, 0.417]
    assert c["L1|k10"]["label"] == "COPIES" and c["L2|k5"]["label"] == "INSTRUMENT-LIMITED" and c["L2|k5"]["skill_label_if_a_green"] == "IMAGINES"
    assert o["another_direction_condition"] is False

def test_headread_regression_swapped_bases_must_fail():
    """swap the s0 and s1 files in a copy: the per-base numbers must differ from the banked s0/s1"""
    root = TMP + "/hr_swap"
    for s in (0, 1):
        os.makedirs("%s/AXRK_s%d" % (root, s))
        shutil.copy(V + "/next_arms/headread/out/AXRK_s%d/HEADREAD_AXRK_s%d.json" % (1 - s, 1 - s), "%s/AXRK_s%d/HEADREAD_AXRK_s%d.json" % (root, s, s))
    run([A_HR, "--arm", "AXRK", "--dose-ref", "AX1", "--root", root, "--out", TMP + "/hr_swap_out"])
    o = J(TMP + "/hr_swap_out/HEADREAD_SUMMARY_AXRK.json")["AXRK"]
    b = J(V + "/next_arms/headread/out/AXRK_s0/HEADREAD_AXRK_s0.json")
    assert o["cells"]["L1|k10"]["per_base"]["s0"]["imag_minus_copy"] != b["cells"]["L1|k10"]["imag_minus_copy"]["delta_r2"]
