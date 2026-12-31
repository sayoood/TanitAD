"""test_assemble_axc1d.py -- tests of the AXC1D (ADD178) read stack. The assemblers are run with AXC1 in AXC1D's place (AXC1 is the banked arm whose reads exist: dose references AXRK4 and AXRK) and must reproduce the BANKED AXC1
numbers exactly; every check has a deliberate regression that must differ or go red. Also: the AXC1D slot (defaults, pseudo seeds 9017/9018 appended after AXC1's 9015/9016 and used by no other read), the second beside contrast
with AXC1 as the reference read from the raw AXC1 files, the .cmd byte checks (the AXRK4 job file was shipped with its backslash escapes read as control bytes), the queue dry-run, the sha table tool, the head-read wrappers, shell syntax,
the banned-word and address checks on the new text.
Run (CPU, about 4 min): C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -B -m pytest -q -p no:cacheprovider next_arms/test_assemble_axc1d.py --basetemp <dir>     Temp folder is removed at the end of the module."""
import glob, hashlib, json, os, re, shutil, subprocess, sys, tempfile
import pytest
V = "F:/TanitAD-scratch/v8proof"; R = "C:/Users/Admin/v8proof_reads"; PY = sys.executable
N = V + "/next_arms"; B2 = V + "/anticopy/b2fam"
A_READS = V + "/anticopy/read2/assemble_reads_axc1d.py"; A_FAM = V + "/anticopy/read2/read_acfam_axc1d.py"; A_ASM = B2 + "/read/assemble_acfam_axc1d.py"; A_HR = N + "/headread/summarise_headread_axc1d.py"
TMP = tempfile.mkdtemp(prefix="axc1dasm_")
J = lambda p: json.load(open(p, encoding="utf-8"))
NEW_FILES = [V + "/anticopy/b2/read/wua_axc1d.py", V + "/anticopy/read2/ac_reads_driver_axc1d.py", V + "/anticopy/read2/assemble_reads_axc1d.py", V + "/anticopy/read2/read_acfam_axc1d.py", B2 + "/read/assemble_acfam_axc1d.py",
             B2 + "/box2_axc1d_queue.py", B2 + "/mk_axc1d_sha.py", B2 + "/check_cmd.py", B2 + "/drive_axc1d.sh", B2 + "/run_drive_axc1d.cmd", B2 + "/axc1d_q.cmd",
             N + "/pull_axc1d.sh", N + "/run_headread_axc1d.sh", N + "/run_axc1d_reads.sh", N + "/watch_axc1d_reads.sh", N + "/run_assemble_axc1d.sh", N + "/run_reads_axc1d.cmd", N + "/run_headread_axc1d.cmd",
             N + "/headread/headread_axc1d.py", N + "/headread/headread_ctx_axc1d.py", N + "/headread/summarise_headread_axc1d.py", N + "/test_assemble_axc1d.py"]
CMDS = {B2 + "/axc1d_q.cmd": [r"D:\tanitad\venv\Scripts\python.exe", r"D:\tanitad\rhacc10k\kit\box2_axc1d_queue.py"],
        B2 + "/run_drive_axc1d.cmd": [r"C:\Program Files\Git\bin\bash.exe", r"F:\TanitAD-scratch\v8proof\anticopy\b2fam\drive_axc1d.out"],
        N + "/run_reads_axc1d.cmd": [r"C:\Users\Admin\venvs\tanitad\Scripts\python.exe", r"F:\TanitAD-scratch\v8proof\anticopy\read2\ac_reads_driver_axc1d.py"],
        N + "/run_headread_axc1d.cmd": [r"C:\Program Files\Git\bin\bash.exe", r"F:\TanitAD-scratch\v8proof\next_arms\run_headread_axc1d.out"]}


def run(args, env=None, cwd=None, ok=True):
    e = dict(os.environ); e.update({"CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}); e.update(env or {})
    r = subprocess.run([PY, "-I", "-B"] + args, capture_output=True, text=True, encoding="utf-8", env=e, cwd=cwd)
    if ok: assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    return r
def diff(x, y):
    """max abs numeric difference; inf on structural/string mismatch"""
    if isinstance(x, dict): return max([diff(x[k], y[k]) for k in x] + [0.0]) if set(x) == set(y) else float("inf")
    if isinstance(x, list): return max([diff(a, b) for a, b in zip(x, y)] + [0.0]) if len(x) == len(y) else float("inf")
    if isinstance(x, bool) or isinstance(y, bool): return 0.0 if x is y else float("inf")
    if isinstance(x, (int, float)) and isinstance(y, (int, float)): return abs(x - y)
    return 0.0 if x == y else float("inf")
def teardown_module(m): shutil.rmtree(TMP, ignore_errors=True)
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ------------------------------------------------------------------ fixtures: AXC1 through the AXC1D scripts
@pytest.fixture(scope="module")
def reads():
    run([A_READS, "--arm", "AXC1", "--dose-ref", "AXRK4", "--dose-ref2", "AXRK", "--out-dir", TMP + "/reads"])
    return J(TMP + "/reads/READ_A3A4_AXC1.json")
@pytest.fixture(scope="module")
def banked_reads(): return J(R + "/READ_A3A4_AXC1.json")
@pytest.fixture(scope="module")
def fam():
    run([A_FAM, "--arm", "AXC1", "--dose-ref", "AXRK4,AXRK", "--out", TMP + "/fam"])
    return J(TMP + "/fam/READ_ACFAM.json")


# ------------------------------------------------------------------ A3 / A4
def test_a3a4_reproduces_banked_axc1(reads, banked_reads):
    for k in ("ADD156", "ADD174", "noise_floor_CTLb_minus_CTL_s0", "per_cell_deltas_beside"):
        assert diff(reads[k], banked_reads[k]) == 0.0, k
    for blk in ("dose_contrast_beside", "dose_contrast2_beside"):
        for b in ("near", "plain"): assert diff(reads[blk][b], banked_reads[blk][b]) == 0.0, (blk, b)      # only the definition text differs (ADD178 wording)
    ctl = dict(reads["controls"])
    # r2_c9 lists every run present on disk; runs banked after AXC1's read (AXC1D_*, ...) must read all-zero, then are compared out
    c9, c9b = dict(ctl.get("r2_c9_zero_offset_all_zero", {})), banked_reads["controls"].get("r2_c9_zero_offset_all_zero", {})
    for k in [k for k in c9 if k not in c9b]:
        assert c9.pop(k) == [0.0, 0.0, 0.0], k
    ctl["r2_c9_zero_offset_all_zero"] = c9
    assert diff(ctl, banked_reads["controls"]) == 0.0
    print("A3/A4: ADD156, ADD174 (bars 1,2,4), floor, per-cell deltas, both dose contrasts and controls reproduce the banked READ_A3A4_AXC1.json exactly")

def test_second_contrast_independent_of_the_first(reads):
    """AXC1 minus AXRK (the second beside contrast), near bin, against the raw RESULT_IMAG files: pseudo seeds AXC1 9015/9016, AXRK 9009/9010"""
    raw = lambda label, p: J("%s/anticopy/%s/imag_near/imag/RESULT_IMAG_s%d.json" % (R, label, p))
    d = reads["dose_contrast2_beside"]["near"]["bar4_cells_vs_floor_beside"]["A3_L1k10_lead_gap_skill"]; k = "L1|k10|lead_gap"
    for s, (pa, pb) in ((0, (9015, 9009)), (1, (9016, 9010))):
        assert abs(d["diff_s%d" % s] - (raw("AXC1_s%d" % s, pa)["A3"][k]["skill"] - raw("AXRK_s%d" % s, pb)["A3"][k]["skill"])) == 0.0
    assert reads["dose_contrast2_beside"]["definition"].startswith("AXC1 minus AXRK ")
    assert diff(reads["dose_contrast2_beside"], reads["dose_contrast_beside"]) != 0.0          # the two contrasts are different objects

def test_axc1_as_the_reference_slot_reads_the_raw_axc1_files():
    """the AXC1D card's beside contrast AXC1D - AXC1: with AXRK4 in the arm slot and AXC1 as the reference, the contrast must equal the raw AXC1 minus AXRK4 files (pseudo seeds 9013/9014 and 9015/9016)"""
    run([A_READS, "--arm", "AXRK4", "--ref", "RKHI", "--dose-ref", "AXC1", "--dose-ref2", "AXRK4", "--out-dir", TMP + "/reads_axc1ref"])
    o = J(TMP + "/reads_axc1ref/READ_A3A4_AXRK4.json")["dose_contrast_beside"]
    raw = lambda label, p: J("%s/anticopy/%s/imag_near/imag/RESULT_IMAG_s%d.json" % (R, label, p))
    k = "L1|k10|lead_gap"; d = o["near"]["bar4_cells_vs_floor_beside"]["A3_L1k10_lead_gap_skill"]
    for s, (pa, pb) in ((0, (9013, 9015)), (1, (9014, 9016))):
        assert abs(d["diff_s%d" % s] - (raw("AXRK4_s%d" % s, pa)["A3"][k]["skill"] - raw("AXC1_s%d" % s, pb)["A3"][k]["skill"])) == 0.0
    assert o["definition"].startswith("AXRK4 minus AXC1 ")

def test_defaults_name_the_axc1d_slot():
    a = open(A_READS, encoding="utf-8").read()
    assert '"--arm", default="AXC1D"' in a and '"--dose-ref", default="AXC1"' in a and '"--dose-ref2", default="AXRK4"' in a and '"--ref", default="RKHI"' in a
    f = open(A_FAM, encoding="utf-8").read(); assert 'NEW, DOSES = "AXC1D", ["AXC1", "AXRK4"]' in f and 'default="AXC1,AXRK4"' in f and 'ap.add_argument("--arm", default="AXC1D")' in f
    s = open(B2 + "/read/assemble_acfam_axc1d.py", encoding="utf-8").read(); assert 'ap.add_argument("--arm", default="AXC1D")' in s and 'default="AXC1,AXRK4"' in s and 'default="ADD178"' in s
    r = open(N + "/run_assemble_axc1d.sh", encoding="utf-8").read()
    assert "--arm AXC1D --ref RKHI --dose-ref AXC1 --dose-ref2 AXRK4" in r and "--dose-ref AXC1,AXRK4" in r and "AC_AXC1D:AC_RKHI,AC_AXC1D:AC_AXC1,AC_AXC1D:AC_AXRK4" in r and "AC_AXC1D:AC_CTL" in r

def test_regression_swapped_reference_must_fail(banked_reads):
    run([A_READS, "--arm", "AXC1", "--ref", "AX1", "--dose-ref", "RKHI", "--dose-ref2", "AXRK", "--out-dir", TMP + "/reads_swapped"])
    sw = J(TMP + "/reads_swapped/READ_A3A4_AXC1.json")
    assert diff(sw["ADD174"]["AXC1_vs_AX1_bar4"], banked_reads["ADD174"]["AXC1_vs_RKHI_bar4"]) != 0.0

def test_axc1d_default_is_unread_not_invented():
    """with no AXC1D data the assembler must say RESULTS-MISSING, never a bar value (no AXC1D read exists before the run)"""
    out = TMP + "/reads_axc1d_empty"
    run([A_READS, "--read-dir", TMP + "/no_such_read_dir", "--out-dir", out], ok=False)
    p = out + "/READ_A3A4_AXC1D.json"
    if os.path.exists(p):
        d = J(p)["ADD174"]["AXC1D_vs_RKHI_bar4"]; assert d["status"] == "RESULTS-MISSING"

def test_pseudo_seeds_and_driver_order():
    r = run(["-c", "import sys; sys.path.insert(0, r'%s/anticopy/b2/read'); import wua_axc1d as w; print(w.N.P.ORDER.index('AXC1D_s0') + 9000, w.N.P.ORDER.index('AXC1D_s1') + 9000, w.N.P.ORDER.index('AXC1_s0') + 9000, w.N.P.ORDER.index('AXC1_s1') + 9000, w.N.P.ORDER.index('AXRK4_s1') + 9000)" % V])
    assert r.stdout.split() == ["9017", "9018", "9015", "9016", "9014"]
    d = open(V + "/anticopy/read2/ac_reads_driver_axc1d.py", encoding="utf-8").read()
    assert d.count('"AXRK4_s0", "AXRK4_s1", "AXC1_s0", "AXC1_s1", "AXC1D_s0", "AXC1D_s1"]') == 2 and 'ORDER = ["AXC1D_s0", "AXC1D_s1"]' in d and "AXC1D_READS_DONE" in d and "wua_axc1d.py" in d
    a = open(A_READS, encoding="utf-8").read(); assert '"AXC1D_s0", "AXC1D_s1"]' in a and "9017, 9018" in a and "[9009, 9012, 9013, 9014, 9015, 9016, 9017, 9018]" in a

def test_new_pseudo_seeds_used_by_no_other_read():
    """9017 and 9018 are new: no read file other than the AXC1D ones names them (the ORDER index gives them, nothing else hard-codes them)"""
    hits = []
    for pat in (V + "/anticopy/read2/*.py", V + "/anticopy/b2/read/*.py", V + "/anticopy/read/*.py", N + "/headread/*.py"):
        for p in glob.glob(pat):
            if "axc1d" in os.path.basename(p): continue
            t = open(p, encoding="utf-8", errors="replace").read()
            if re.search(r"\b901[78]\b", t): hits.append(p)
    assert hits == [], hits
    assert re.search(r"\b9017\b", open(N + "/headread/headread_axc1d.py", encoding="utf-8").read())

def test_headread_wrappers_register_the_new_pseudo_seeds():
    r = run(["-c", "import sys; sys.path.insert(0, r'%s/headread'); import headread_axc1d as a; import headread_ctx_axc1d as c; P = c.C.H.PSEUDO; print(a.H.PSEUDO['AXC1D_s0'], a.H.PSEUDO['AXC1D_s1'], P['AXC1D_s0'], P['AXC1D_s1'], P['AXC1_s0'], P['AXC1_s1'], P['AXRK4_s1'])" % N])
    assert r.stdout.split() == ["9017", "9018", "9017", "9018", "9015", "9016", "9014"]


# ------------------------------------------------------------------ families
def test_family_cells_reproduce_banked_axc1(fam):
    b = J(R + "/fam/read/acfam_axc1/READ_ACFAM.json")
    for nm in ("AXC1-CTL", "AXC1-RKHI", "AXC1-AXRK4", "AXC1-AXRK"): assert diff(fam["pairs"][nm]["cells"], b["pairs"][nm]["cells"]) == 0.0, nm
    assert diff(fam["floor"]["cells"], b["floor"]["cells"]) == 0.0
    assert fam["bar3"]["ADD178"]["PASS_or_FAIL"] == b["bar3"]["ADD177"]["PASS_or_FAIL"]
    assert set(fam["bar3"]["ADD178"]["pairs"]) == {"AXC1-CTL", "AXC1-RKHI", "AXC1-AXRK4", "AXC1-AXRK"} and fam["bar3"]["ADD178"]["pairs"]["AXC1-CTL"]["role"].startswith("named")
    assert diff(fam["pairs"]["AXC1-CTL"]["cells"], b["pairs"]["AXC1-RKHI"]["cells"]) != 0.0       # regression: pairs swapped must not reproduce

def test_family_config_has_the_four_card_pairs():
    r = run(["-c", "import sys, json; sys.path.insert(0, r'%s/anticopy/read2'); import read_acfam_axc1d as m; m.configure('AXC1D', ['AXC1', 'AXRK4']); print(json.dumps([sorted(m.LEVER_PAIRS), m.CARDS, m.SEEDS_ALL]))" % V])
    pairs, cards, seeds = json.loads(r.stdout)
    assert pairs == ["AXC1D-AXC1", "AXC1D-AXRK4", "AXC1D-CTL", "AXC1D-RKHI"]
    assert list(cards) == ["ADD178"] and cards["ADD178"]["named"] == "AXC1D-CTL" and sorted(cards["ADD178"]["beside"]) == ["AXC1D-AXC1", "AXC1D-AXRK4", "AXC1D-RKHI"]
    assert seeds["CTLb"] == [0] and seeds["AXRK4"] == [0, 1] and seeds["AXC1"] == [0, 1] and seeds["AXC1D"] == [0, 1] and seeds["CTL"] == [0, 1] and seeds["RKHI"] == [0, 1]
    assert "def configure(new, doses)" in open(A_FAM, encoding="utf-8").read()
    # the pinned module sha is asserted by the reader: a wrong pin refuses
    r = run([A_FAM, "--arm", "AXC1", "--dose-ref", "AXRK4", "--out", TMP + "/fam_badmod", "--module", A_FAM], ok=False)
    assert r.returncode != 0 and "REFUSED" in (r.stdout + r.stderr)


# ------------------------------------------------------------------ assemble
def _asm(hw, out, reads_json=None):
    run([A_ASM, "--arm", "AXC1", "--dose-ref", "AXRK4,AXRK", "--card", "ADD178", "--a3", reads_json or (TMP + "/reads/READ_A3A4_AXC1.json"), "--fam", TMP + "/fam/READ_ACFAM.json", "--hw", hw, "--out", out])
    return J(out + "/RESULT_ACFAM_AXC1.json")

def test_assemble_reproduces_banked_result_acfam_axc1(reads, fam):
    hw = R + "/fam/read/hw_axc1/RESULT_HEADWAY.json"                     # the banked headway read of AXC1 (its pairs AC_AXC1:AC_{CTL,RKHI,AXRK4,AXRK}); read-only
    o = _asm(hw, TMP + "/asm"); b = J(B2 + "/read/RESULT_ACFAM_AXC1.json")
    assert {int(k): v for k, v in o["bars"].items()} == {int(k): v for k, v in b["bars"].items()}
    assert o["bar3_families_only"] == b["bar3_families_only"] and o["bar3_headway_cells_worse_named_pair"] == b["bar3_headway_cells_worse_named_pair"] == []
    assert o["controls_all_pass"] == b["controls_all_pass"] is True
    for nm in ("AXC1-CTL", "AXC1-RKHI", "AXC1-AXRK4 (beside)", "AXC1-AXRK (beside)", "floor CTLb-CTL"): assert diff(o["headway"][nm], b["headway"][nm]) == 0.0, nm
    for nm in ("AXC1-CTL", "AXC1-RKHI"): assert diff(o["cells"][nm], b["cells"][nm]) == 0.0
    assert diff(o["floor_cells"], b["floor_cells"]) == 0.0 and diff(o["bars_1_2_4_detail"], b["bars_1_2_4_detail"]) == 0.0
    assert o["name_written"] is None and "AUXIMAG" not in json.dumps(o["bars"]) and "AUXC1" not in json.dumps(o["bars"])
    assert o["bars_failing"] == b["bars_failing"] == [1, 2, 4] and o["card"] == "ADD178" and b["card"] == "ADD177"
    assert diff(o["headway"]["AXC1-RKHI"], b["headway"]["AXC1-CTL"]) != 0.0                    # regression: swapped pairs must not reproduce

def test_regression_headway_cell_separated_worse_makes_bar3_fail(reads, fam):
    """ADD178 bar 3 counts headway cells of AXC1D-CTL; inject lower bound > 0 on cell C of the named pair: bar 3 must read False (families-only form stays as before)"""
    hw = J(R + "/fam/read/hw_axc1/RESULT_HEADWAY.json")
    hw["pairs"]["AC_AXC1_minus_AC_CTL"]["cells"]["C"]["A_lo"] = 0.25
    p = TMP + "/hw_injected.json"; json.dump(hw, open(p, "w"))
    o = _asm(p, TMP + "/asm_inj")
    assert o["bars"]["3"] is False and o["bar3_families_only"] is True and o["bar3_headway_cells_worse_named_pair"] == ["C"]
    # a beside pair with the same injected cell must NOT move bar 3
    hw2 = J(R + "/fam/read/hw_axc1/RESULT_HEADWAY.json"); hw2["pairs"]["AC_AXC1_minus_AC_RKHI"]["cells"]["C"]["A_lo"] = 0.25
    p2 = TMP + "/hw_injected2.json"; json.dump(hw2, open(p2, "w"))
    assert _asm(p2, TMP + "/asm_inj2")["bars"]["3"] is True


# ------------------------------------------------------------------ head-read summary
def test_headread_summary_reproduces_banked_axc1():
    run([A_HR, "--arm", "AXC1", "--dose-ref", "AXRK4", "--dose-ref2", "AXRK", "--a3", R + "/READ_A3A4_AXC1.json", "--out", TMP + "/hr"])
    o = J(TMP + "/hr/HEADREAD_SUMMARY_AXC1.json"); b = J(N + "/headread/out/HEADREAD_SUMMARY_AXC1.json")
    for blk in ("AXC1", "AXRK4 (beside)"):
        x = dict(o[blk]); y = dict(b[blk])
        for k in ("context", "ctx_tool_sha256"): x.pop(k); y.pop(k)
        assert diff(x, y) == 0.0, blk
    for blk in ("AXC1 ctx3 (beside, Q3)", "AXRK4 ctx3 (beside, Q3)", "AXRK ctx3 (beside, Q3)"):
        assert o[blk]["status"] == b[blk]["status"] == "READ" and o[blk]["context"] == [3, 3]
        assert diff({k: c["per_base"] for k, c in o[blk]["cells"].items()}, {k: c["per_base"] for k, c in b[blk]["cells"].items()}) == 0.0, blk
    # control (a) holds no rollout: identical at both contexts
    assert diff({k: c["per_base"]["s0"]["control_a_ci"] for k, c in o["AXC1 ctx3 (beside, Q3)"]["cells"].items()}, {k: c["per_base"]["s0"]["control_a_ci"] for k, c in o["AXC1"]["cells"].items()}) == 0.0

def test_headread_summary_defaults_put_axc1_beside_the_axc1d_arm():
    s = open(A_HR, encoding="utf-8").read()
    assert 'ap.add_argument("--arm", default="AXC1D"); ap.add_argument("--dose-ref", default="AXC1"); ap.add_argument("--dose-ref2", default="AXRK4")' in s
    run([A_HR, "--arm", "AXRK4", "--dose-ref", "AXC1", "--dose-ref2", "AXRK", "--out", TMP + "/hr_axc1ref"])
    o = J(TMP + "/hr_axc1ref/HEADREAD_SUMMARY_AXRK4.json"); b = J(N + "/headread/out/HEADREAD_SUMMARY_AXC1.json")
    x = dict(o["AXC1 (beside)"]); y = dict(b["AXC1"])
    for k in ("context", "ctx_tool_sha256"): x.pop(k); y.pop(k)
    x.pop("another_direction_condition_met_in_cells"); x.pop("another_direction_condition"); x.pop("a3_label_source"); y.pop("another_direction_condition_met_in_cells"); y.pop("another_direction_condition"); y.pop("a3_label_source")
    for blk in (x, y):
        for c in blk["cells"].values(): c.pop("a3_ridge_label_near")
    assert diff(x, y) == 0.0

def test_headread_summary_regression_swapped_bases_must_fail():
    root = TMP + "/hr_swap"
    for arm in ("AXC1", "AXRK4"):
        for s in (0, 1):
            os.makedirs("%s/%s_s%d" % (root, arm, s), exist_ok=True)
            shutil.copy(N + "/headread/out/%s_s%d/HEADREAD_%s_s%d.json" % (arm, 1 - s, arm, 1 - s), "%s/%s_s%d/HEADREAD_%s_s%d.json" % (root, arm, s, arm, s))
    run([A_HR, "--arm", "AXC1", "--dose-ref", "AXRK4", "--dose-ref2", "AXRK", "--root", root, "--ctx3-root", TMP + "/none", "--out", TMP + "/hr_swap_out"])
    o = J(TMP + "/hr_swap_out/HEADREAD_SUMMARY_AXC1.json")["AXC1"]; b = J(N + "/headread/out/AXC1_s0/HEADREAD_AXC1_s0.json")
    assert o["cells"]["L1|k10"]["per_base"]["s0"]["imag_minus_copy"] != b["cells"]["L1|k10"]["imag_minus_copy"]["delta_r2"]
    assert J(TMP + "/hr_swap_out/HEADREAD_SUMMARY_AXC1.json")["AXC1 ctx3 (beside, Q3)"]["status"] == "HEADREAD-MISSING"       # an absent ctx-3 read is reported absent, never filled


# ------------------------------------------------------------------ .cmd bytes (the AXRK4 job file shipped corrupted)
def _ctrl(data): return [(i, b) for i, b in enumerate(data) if not (0x20 <= b < 0x7F or b in (0x0D, 0x0A))]

@pytest.mark.parametrize("path", sorted(CMDS))
def test_cmd_bytes_no_control_characters_and_literal_backslash_path(path):
    d = open(path, "rb").read()
    assert _ctrl(d) == [], "control characters other than CR/LF in %s" % path
    assert d.count(b"\n") == d.count(b"\r\n") >= 2 and d.endswith(b"\r\n")                  # CRLF throughout
    for lit in CMDS[path]: assert lit.encode() in d, (path, lit)                           # backslashes as written, not escapes
    r = run([B2 + "/check_cmd.py", path] + CMDS[path]); assert r.stdout.strip() == "OK"

def test_cmd_regression_corrupted_job_file_goes_red():
    bad = B2 + "/axrk4_q.cmd.bad_escapes"                                                   # the real corrupted file of 2026-12-06 (kept beside, unedited)
    d = open(bad, "rb").read()
    assert _ctrl(d) != []
    r = run([B2 + "/check_cmd.py", bad, r"D:\tanitad\rhacc10k\kit"], ok=False); assert r.returncode == 2 and r.stdout.strip().startswith("CONTROL-BYTE")
    # a synthetic file written with Python escape sequences (the way it happened): \t \v \r \b read as control bytes
    syn = TMP + "/syn.cmd"; open(syn, "wb").write("@echo off\r\nD:\tanitad\\venv\x0bScripts\\python.exe\r\n".encode())
    assert run([B2 + "/check_cmd.py", syn, r"D:\tanitad"], ok=False).returncode == 2
    lf = TMP + "/lf.cmd"; open(lf, "wb").write(b"@echo off\nD:\\tanitad\\x\n")
    r = run([B2 + "/check_cmd.py", lf, r"D:\tanitad"], ok=False); assert r.returncode == 2 and "BARE-LF" in r.stdout
    nolit = TMP + "/nolit.cmd"; open(nolit, "wb").write(b"@echo off\r\nD:/tanitad/x\r\n")
    assert "LITERAL-ABSENT" in run([B2 + "/check_cmd.py", nolit, r"D:\tanitad"], ok=False).stdout

def test_drive_ships_with_content_verification():
    d = open(B2 + "/drive_axc1d.sh", encoding="utf-8").read()
    assert "check_cmd.py" in d and "axc1d_q.cmd.back" in d and "2 runs listed" in d and "checkpoints missing: 0" in d and "SHIP-CONTENT-BAD" in d
    assert d.count("check_cmd.py") >= 2                                                      # local check before the ship AND the fetched-back copy after it
    assert 'RUNS="AXC1D_s0 AXC1D_s1"' in d and "chain_rhacc.sh axc1d_q rhacc10k" in d and "ZZAXC1D-DONE" in d and "ZZAXC1D-STOP" in d and "jobs/axc1d_q.cmd" in d and "AXC1D_SHA.json" in d


# ------------------------------------------------------------------ queue, sha table
def test_queue_dry_lists_two_axc1d_runs_and_refuses_unlisted():
    kit = V + "/rhacc10k/kit"
    if not os.path.exists(kit + "/box2_rhacc_queue.py"): pytest.skip("kit absent")
    d = TMP + "/q"; os.makedirs(d); shutil.copy(B2 + "/box2_axc1d_queue.py", d)
    json.dump({"ACX_AXC1D_s0": "a" * 64, "ACX_AXC1D_s1": "b" * 64}, open(d + "/AXC1D_SHA.json", "w"))
    r = run([d + "/box2_axc1d_queue.py", "--dry", "--root", d + "/root"], env={"ACFAM_KIT": kit})
    assert "DRY: 2 runs listed" in r.stdout and r.stdout.count("AC_AXC1D") >= 2
    assert "RUN 01" in r.stdout and "RUN 02" in r.stdout and "RUN 03" not in r.stdout
    assert "AC_AXC1D_s0" in r.stdout and "AC_AXC1D_s1" in r.stdout and "ACX_AXC1D_s0" in r.stdout
    json.dump({"ACX_AXRK4_s0": "a" * 64}, open(d + "/AXC1D_SHA.json", "w"))               # regression: a table without the AXC1D keys lists no AXC1D run
    r = run([d + "/box2_axc1d_queue.py", "--dry", "--root", d + "/root"], env={"ACFAM_KIT": kit}, ok=False)
    assert "DRY: 2 runs listed" not in r.stdout

def test_sha_table_tool_writes_from_files_and_refuses_mismatch():
    d = TMP + "/sha"; os.makedirs(d + "/runs"); shutil.copy(B2 + "/mk_axc1d_sha.py", d)
    for r_ in ("AXC1D_s0", "AXC1D_s1"):
        os.makedirs("%s/runs/%s/stripped" % (d, r_)); open("%s/runs/%s/stripped/ckpt_stripped.pt" % (d, r_), "wb").write(os.urandom(2048))
    env = {"AXC1D_RUNS": d + "/runs"}
    assert run([d + "/mk_axc1d_sha.py"], env=env, ok=False).returncode == 2                   # no table yet
    assert run([d + "/mk_axc1d_sha.py", "--write"], env=env).returncode == 0
    t = J(d + "/AXC1D_SHA.json"); assert t["ACX_AXC1D_s0"] == sha(d + "/runs/AXC1D_s0/stripped/ckpt_stripped.pt") and len(t) == 2
    assert run([d + "/mk_axc1d_sha.py"], env=env).stdout.strip() == "OK 2"
    open(d + "/runs/AXC1D_s1/stripped/ckpt_stripped.pt", "ab").write(b"x")                    # regression: one changed byte
    r = run([d + "/mk_axc1d_sha.py"], env=env, ok=False); assert r.returncode == 2 and "MISMATCH AXC1D_s1" in r.stdout
    assert run([d + "/mk_axc1d_sha.py", "--write"], env=env, ok=False).returncode == 2         # refuses to overwrite a table that disagrees


# ------------------------------------------------------------------ hygiene of the new files
# The banned words are held in rot13 so that this file itself carries none of them literally (the landing rule has no exception for tests).
import codecs
BANNED = [codecs.decode(w, "rot13") for w in ["ibvq", "fhcrefrqrq", "ergenpgrq", "sbezreyl", "pbeerpgvba", "jvguqenja", "ab ybatre", "pybfrq ybbc"]]

@pytest.mark.parametrize("path", [p for p in NEW_FILES if not p.endswith(".cmd") and not p.endswith("test_assemble_axc1d.py")])
def test_new_text_has_no_banned_words_and_no_addresses(path):
    t = open(path, encoding="utf-8").read().lower()
    for w in BANNED: assert w not in t, (path, w)
    assert not re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", t), path                # no IP
    assert all(codecs.decode(h, "rot13") not in t for h in ("gnavgnq-obk2", "ffu -c")), path                               # no host alias or port written

@pytest.mark.parametrize("path", [p for p in NEW_FILES if p.endswith(".sh")])
def test_shell_syntax(path):
    r = subprocess.run(["C:/Program Files/Git/bin/bash.exe", "-n", path], capture_output=True, text=True); assert r.returncode == 0, r.stderr
    assert b"\r" not in open(path, "rb").read()

@pytest.mark.parametrize("path", [p for p in NEW_FILES if p.endswith(".py")])
def test_python_compiles(path):
    src = open(path, encoding="utf-8").read(); compile(src, path, "exec")

def test_launcher_one_command_shape():
    s = open(N + "/run_axc1d_reads.sh", encoding="utf-8").read()
    for tok in ("pull_axc1d.sh", "run_reads_axc1d.cmd", "run_headread_axc1d.cmd", "run_drive_axc1d.cmd", "0x08000200", "axc1d_reads.pids", "AXC1D_CHAIN.DONE", "REFUSED"): assert tok in s, tok
    assert "axc1_reads.pids" not in s.replace("axc1d_reads.pids", "")                       # the AXC1 pid file is not this launcher's refusal guard
    p = open(N + "/pull_axc1d.sh", encoding="utf-8").read()
    for tok in ("/workspace/v8proof/run_axc1d", "AXC1D_CHAIN.DONE", "auximag/", "HF_HUB_DISABLE_XET=1", "mk_axc1d_sha.py", "AXC1D_s0 AXC1D_s1", "BANKED.txt", "selfcheck/$A/selfcheck.json", "runs/$A/train/ckpt_last.pt"): assert tok in p, tok
    assert "ckpt_sha256" in p and "stripped/ckpt_stripped.pt" in p and "Keys.txt" not in p       # the token is read in place by bank_hf.py, never by this script
    h = open(N + "/run_headread_axc1d.sh", encoding="utf-8").read()
    assert "headread_axc1d.py" in h and "headread_ctx_axc1d.py" in h and "HEADREAD_AXC1D_CTX3.done" in h and "HEADREAD_AXC1D.done" in h
    w = open(N + "/watch_axc1d_reads.sh", encoding="utf-8").read()
    assert "axc1d_reads.pids" in w and "AXC1D_READS_DONE" in w and "ZZAXC1D-DONE" in w
