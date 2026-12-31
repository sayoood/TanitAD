"""test_assemble_a157.py -- tests of the ADD157 read stack: assemble_a157.py (card section 6: bars 1-5, names, order, controls), pseudo seeds, the family-reader tables, the box-2 queue dry-run, .cmd byte checks, banned words.
Run whole: C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -m pytest -q -p no:cacheprovider --basetemp C:/Users/Admin/pytest_a157_bt F:/TanitAD-scratch/v8proof/next_arms/test_assemble_a157.py
Known inputs reproduce known outputs; each deliberate regression goes red for its bar and for the name order."""
import copy, importlib.util, json, os, re, subprocess, sys
import pytest

V = "F:/TanitAD-scratch/v8proof"
R2 = V + "/anticopy/read2"
B2F = V + "/anticopy/b2fam"
NA = V + "/next_arms"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
sys.dont_write_bytecode = True


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


A = load(R2 + "/assemble_a157.py", "assemble_a157")
RUNLIST = A.RUNLIST


# ---------------------------------------------------------------- planted imag results
def cell4(slope, lo=None, hi=None):
    return {"slope": slope, "ci": [slope - 0.2 if lo is None else lo, slope + 0.2 if hi is None else hi]}


def cell3(skill, lo=0.5, hi=1.5, r2=0.6):
    return {"skill": skill, "oracle_r2": r2, "ci": [lo, hi], "mse_imag": 1.0, "mse_copy": 2.0}


def imag_of(l2=1.0, l1=1.0, l3=None, gap_ci=(0.5, 1.5), speed_ci=(0.5, 1.5), gap_skill=0.4):
    a3 = {}
    for lvl, k in (("L1", 10), ("L2", 5), ("L3", 3)):
        a3[f"{lvl}|k{k}|lead_gap"] = cell3(gap_skill, *gap_ci)
        a3[f"{lvl}|k{k}|speed"] = cell3(0.3, *speed_ci)
    a4 = {A.K_A4_L1: cell4(l1), A.K_A4_L2: cell4(l2), "L3|k3|lon|lead_gap": cell4(0.0, -0.3, 0.3)}
    return {"A3": a3, "A4": a4, "controls": {"c9_zero_offset_maxabs": {"L1|k10": 0.0, "L2|k5": 0.0, "L3|k3": 0.0}}}


def good_imag():
    d = {}
    for s in (0, 1):
        d[f"C0R0_s{s}"] = imag_of(l2=-0.5, l1=-0.5); d[f"C0R1_s{s}"] = imag_of(l2=-0.4, l1=-0.4)
        d[f"C1R1_s{s}"] = imag_of(l2=1.0, l1=1.0); d[f"C1R0_s{s}"] = imag_of(l2=0.9, l1=-0.2)
    d["C0R0b_s0"] = imag_of(l2=-0.45, l1=-0.5)           # floor |C0R0b - C0R0| = 0.05
    d["NEG_s0"] = imag_of(l2=-1.2, l1=-1.2)              # below C0R1_s0 (-0.4) by 0.8 > 0.05
    return d


def fam_of(c1r1="PASS", c1r0="PASS"):
    return {"bar3": {"ADD157": {"pairs": {"C1R1-C0R1": {"bar3": c1r1, "separated_worse_cells": ["LATERAL:x"] if c1r1 == "FAIL" else []},
                                         "C1R0-C0R0": {"bar3": c1r0, "separated_worse_cells": ["LATERAL:y"] if c1r0 == "FAIL" else []}}}}}


def test_known_inputs_known_names():
    r = A.decide(good_imag(), fam_of(), True)
    assert r["bar5"]["pass"] is True and abs(r["floor"]["A4_L2_slope_abs_C0R0b_minus_C0R0_s0"] - 0.05) < 1e-12
    assert r["names"]["C1R1"] == "ACTCONS-RH-PASS-L1"                  # L1 slope also kinematic at both bases for C1R1
    assert r["names"]["C1R0"] == "ACTCONS-RH-PASS-NOREACH"             # C1R0's L1 slope -0.2: no suffix
    b = r["bars"]["C1R1"]
    assert b["bar1"]["pass"] and b["bar2"]["pass"] and b["bar3"]["pass"] and b["bar4"]["pass"]
    assert abs(b["bar4"]["diff_X_minus_C0_s0"] - 1.4) < 1e-12


def test_labels_match_adds155_rule():
    assert A.a4_label([cell4(1.0), cell4(1.0)]) == "KINEMATIC"
    assert A.a4_label([cell4(0.3, 0.1, 0.5), cell4(0.3, 0.1, 0.5)]) == "WEAK"
    assert A.a4_label([cell4(1.8, 1.6, 2.0), cell4(1.8, 1.6, 2.0)]) == "OVERSHOOT"
    assert A.a4_label([cell4(-0.8, -1, -0.6), cell4(-0.8, -1, -0.6)]) == "WRONG-SIGN"
    assert A.a4_label([cell4(0.0, -0.1, 0.1), cell4(1.0)]) == "INERT"
    assert A.a3_label([cell3(0.4), cell3(0.4)]) == "IMAGINES"
    assert A.a3_label([cell3(-1, -2, -1), cell3(-1, -2, -1)]) == "WORSE-THAN-COPY"
    assert A.a3_label([cell3(0, -1, 1), cell3(0, -1, 1)]) == "COPIES"
    assert A.a3_label([cell3(0.4, r2=0.01), cell3(0.4, r2=0.01)]) == "UNREADABLE"


def test_each_bar_regression_goes_red_with_its_name():
    base = good_imag()
    # bar 1: weak response at one base for C1R1
    d = copy.deepcopy(base); d["C1R1_s1"] = imag_of(l2=0.2); r = A.decide(d, fam_of(), True)
    assert r["bars"]["C1R1"]["bar1"]["pass"] is False and r["names"]["C1R1"].startswith("ACTCONS-RH-FAIL-RESPONSE")
    # bar 2: an L2 speed cell reads WORSE-THAN-COPY at both bases
    d = copy.deepcopy(base)
    for s in (0, 1): d[f"C1R1_s{s}"] = imag_of(speed_ci=(-2.0, -1.0))
    r = A.decide(d, fam_of(), True)
    assert r["bars"]["C1R1"]["bar2"]["pass"] is False and r["names"]["C1R1"].startswith("ACTCONS-RH-FAIL-LEVEL")
    # bar 2 (second clause): the L2 lead_gap A3 interval of X lies entirely below C0's at one base
    d = copy.deepcopy(base); d["C1R1_s0"] = imag_of(gap_ci=(-0.5, 0.0)); d["C0R1_s0"] = imag_of(l2=-0.4, gap_ci=(0.5, 1.5))
    r = A.decide(d, fam_of(), True)
    assert r["bars"]["C1R1"]["bar2"]["separated_worse_than_C0_per_base"] == [True, False] and r["names"]["C1R1"].startswith("ACTCONS-RH-FAIL-LEVEL")
    # bar 3: a family cell separated worse
    r = A.decide(base, fam_of(c1r1="FAIL"), True)
    assert r["bars"]["C1R1"]["bar3"]["pass"] is False and r["names"]["C1R1"].startswith("ACTCONS-RH-FAIL-COST")
    assert r["names"]["C1R0"] == "ACTCONS-RH-PASS-NOREACH"            # reported for C1R0 whatever C1R1 reads
    # bar 4: the slope difference at RH_s0 does not exceed the floor (C0R0b far from C0R0 -> floor 1.05, diff 1.0)
    d = copy.deepcopy(base); d["C0R0b_s0"] = imag_of(l2=0.55)          # floor 1.05 : bar 4 fails (diff 1.4 -> passes?) keep diff small instead
    d["C1R1_s0"] = imag_of(l2=0.6); d["C1R1_s1"] = imag_of(l2=0.6)
    d["NEG_s0"] = imag_of(l2=-3.0)
    r = A.decide(d, fam_of(), True)
    assert r["bar5"]["pass"] is True and r["bars"]["C1R1"]["bar4"]["pass"] is False and r["names"]["C1R1"].startswith("ACTCONS-RH-FAIL-RESPONSE")
    # bar 5: NEG does not read below C0R1 by more than the floor -> INVALID, whatever the other bars say
    d = copy.deepcopy(base); d["NEG_s0"] = imag_of(l2=-0.38)
    r = A.decide(d, fam_of(), True)
    assert r["bar5"]["pass"] is False and r["names"]["C1R1"] == "ACTCONS-RH-INVALID" and r["names"]["C1R0"] == "ACTCONS-RH-INVALID"
    # a failing control -> INVALID
    r = A.decide(base, fam_of(), False)
    assert r["names"]["C1R1"] == "ACTCONS-RH-INVALID"


def test_name_order_first_failing_wins():
    d = good_imag()
    d["C1R1_s0"] = imag_of(l2=0.1, speed_ci=(-2.0, -1.0)); d["C1R1_s1"] = imag_of(l2=0.1, speed_ci=(-2.0, -1.0))          # bars 1 and 2 fail
    assert A.decide(d, fam_of(), True)["names"]["C1R1"].startswith("ACTCONS-RH-FAIL-LEVEL")           # 2 before 1
    assert A.decide(d, fam_of(c1r1="FAIL"), True)["names"]["C1R1"].startswith("ACTCONS-RH-FAIL-COST")   # 3 before 2
    d["NEG_s0"] = imag_of(l2=-0.38)
    assert A.decide(d, fam_of(c1r1="FAIL"), True)["names"]["C1R1"] == "ACTCONS-RH-INVALID"             # 5 / controls before 3


def test_pending_never_written_as_a_name():
    r = A.decide(good_imag(), None, True)                              # no family read yet
    assert r["names"]["C1R1"].startswith("PENDING") and "FAIL-COST" in r["names"]["C1R1"]
    d = good_imag(); del d["C1R1_s1"]; d["C1R1_s1"] = None
    r = A.decide(d, fam_of(), True)
    assert r["names"]["C1R1"].startswith("PENDING")
    assert A.decide(good_imag(), fam_of(), None)["names"]["C1R1"].startswith("PENDING")                # controls not yet all read
    # a definite failure earlier in the order is a name even while a later check is pending
    d = good_imag(); d["C1R1_s0"] = imag_of(l2=0.1, speed_ci=(-2.0, -1.0)); d["C1R1_s1"] = imag_of(l2=0.1, speed_ci=(-2.0, -1.0))
    n = A.decide(d, None, True)["names"]["C1R1"]
    assert n.startswith("ACTCONS-RH-FAIL-LEVEL") and "pending" in n


def test_interaction_is_point_estimate_with_the_limit_stated():
    r = A.decide(good_imag(), fam_of(), True)
    ia = r["interaction_beside"]["A4_L2_slope"]
    exp = ((1.0 - -0.4) - (0.9 - -0.5))
    assert abs(ia["pooled_mean"] - exp) < 1e-12 and "NOT COMPUTED" in ia["interval"]


def test_pseudo_seeds_are_9019_to_9028_and_unused_elsewhere():
    assert [A.SEED("A157_" + r) for r in RUNLIST] == list(range(9019, 9029))
    assert A.SEED("r1") == 9007 and A.SEED("r3") == 9008 and A.SEED("AXC1D_s1") == 9018
    drv = load(R2 + "/ac_reads_driver_a157.py", "drv157")
    assert drv.PSEUDO == A.PSEUDO and drv.ORDER == ["A157_" + r for r in RUNLIST] and drv.SEED("A157_NEG_s0") == 9028
    pat = re.compile(r"\b90(19|2[0-8])\b")
    new = {"wua_a157.py", "ac_reads_driver_a157.py", "assemble_a157.py", "read_acfam_a157.py", "test_assemble_a157.py", "a157_cfg_export.py"}
    hits = []
    for d in (V + "/anticopy/read", R2, V + "/anticopy/b2/read", B2F, V + "/anticopy/b2fam/read", NA, NA + "/headread", V + "/wua", V + "/headway"):
        for f in os.listdir(d):
            if f.endswith((".py", ".sh", ".cmd", ".json", ".md")) and f not in new and "a157" not in f and os.path.isfile(f"{d}/{f}"):
                if pat.search(open(f"{d}/{f}", encoding="utf-8", errors="replace").read()): hits.append(f"{d}/{f}")
    assert hits == [], hits


def test_wrapper_registers_the_ten_labels_after_axc1d():
    src = open(V + "/anticopy/b2/read/wua_a157.py", encoding="utf-8").read()
    assert 'RUNS = ("C0R0_s0", "C1R1_s0", "C1R0_s0", "C0R1_s0", "C0R0_s1", "C1R1_s1", "C1R0_s1", "C0R1_s1", "C0R0b_s0", "NEG_s0")' in src
    assert "range(9019, 9029)" in src and "import wua_axc1d as X" in src
    r = subprocess.run([PY, "-I", "-B", "-c", "import sys; sys.argv=['x']; sys.path.insert(0, %r); import wua_a157 as W; print(W.N.P.ORDER.index('A157_NEG_s0') + 9000)" % (V + "/anticopy/b2/read"), ], capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert r.stdout.strip().endswith("9028"), (r.stdout, r.stderr[-400:])


# ---------------------------------------------------------------- controls
def plant_run(root, run, c1, base, probe_sha=None, w=0.0001, dagger=0.0, act_rows=True, init_sha=None, mism=0):
    d = root / f"A157_{run}"; d.mkdir(parents=True)
    lv = {"dagger_p": dagger, "init_ckpt": {"sha256": init_sha or A.RH_SHA[base], "n_mismatch_after_load": mism, "applied": True}}
    sc = {"levers": lv}
    if c1:
        want = A.PROBE_SHA[("NEG", 0)] if run.startswith("NEG") else A.PROBE_SHA[("C1", base)]
        lv.update({"w_act_cons": w, "act_cons_max": 1.5, "act_cons_probe_sha256": probe_sha or want})
        sc["act_cons_probe"] = {"n_valid": 20.0, "grad_norm_predictor_L2": 5.0, "pass": True}; sc["act_cons"] = {}
    (d / "selfcheck.json").write_text(json.dumps(sc))
    rows = [{"step": 50, "x": 1.0}, {"step": 100, "x": 1.0}]
    if c1 and act_rows:
        for r in rows: r.update({"act_cons": 0.5, "act_cons_n": 30.0})
    (d / "train_log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def plant_all(root, **over):
    for r in RUNLIST:
        c1 = r.startswith(("C1", "NEG")); plant_run(root, r, c1, int(r[-1]), **over.get(r, {}))


def test_run_controls_pass_and_each_regression_fails(tmp_path):
    ok = tmp_path / "ok"; ok.mkdir(); plant_all(ok)
    C = A.run_controls(str(ok)); assert all(e["PASS"] for e in C.values()) and len(C) == 10
    for run, over, key in (("C1R1_s0", {"probe_sha": "0" * 64}, "probe_sha_declared"), ("C1R1_s0", {"w": 0.001}, "w_act_cons_declared"), ("C1R0_s1", {"dagger": 0.1}, "dagger_p_zero"),
                           ("C1R1_s1", {"act_rows": False}, "logs_act_cons_finite"), ("C0R0_s0", {"init_sha": "1" * 64}, "init_step0_equals_RH"), ("C0R1_s1", {"mism": 3}, "init_step0_equals_RH"),
                           ("NEG_s0", {"probe_sha": A.PROBE_SHA[("C1", 0)]}, "probe_sha_declared")):
        bad = tmp_path / f"bad_{run}_{key}"; bad.mkdir(); plant_all(bad, **{run: over})
        C = A.run_controls(str(bad)); assert C[run]["PASS"] is False and C[run][key] is False, (run, key, C[run])
    # a C0 arm must carry none of the act-cons keys
    bad = tmp_path / "c0keys"; bad.mkdir(); plant_all(bad)
    p = bad / "A157_C0R0_s0" / "train_log.jsonl"; p.write_text(json.dumps({"step": 50, "act_cons": 0.1, "act_cons_n": 3.0}) + "\n")
    assert A.run_controls(str(bad))["C0R0_s0"]["no_act_cons_keys"] is False
    # absent run -> present False -> pending (None) in controls_ok_of
    part = tmp_path / "part"; part.mkdir(); plant_run(part, "C0R0_s0", False, 0)
    assert A.run_controls(str(part))["C1R1_s0"]["present"] is False


def test_controls_ok_three_valued(tmp_path):
    rd = {"r1_copylast_exact_zero_per_arm": {r: True for r in RUNLIST}, "r2_c9_zero_offset_all_zero_per_arm": {r: True for r in RUNLIST}, "r3_RH_s0_reread_vs_ADD155": {"pass": True}}
    ok = tmp_path / "ok"; ok.mkdir(); plant_all(ok); rc = A.run_controls(str(ok))
    assert A.controls_ok_of(rc, rd) is True
    rd2 = copy.deepcopy(rd); rd2["r1_copylast_exact_zero_per_arm"]["NEG_s0"] = False
    assert A.controls_ok_of(rc, rd2) is False
    rd3 = copy.deepcopy(rd); rd3["r3_RH_s0_reread_vs_ADD155"]["pass"] = None
    assert A.controls_ok_of(rc, rd3) is None
    rd4 = copy.deepcopy(rd); rd4["r2_c9_zero_offset_all_zero_per_arm"]["C0R0_s0"] = False
    assert A.controls_ok_of(rc, rd4) is False


def test_reader_controls_read_planted_files(tmp_path, monkeypatch):
    out = tmp_path / "rd"
    for r in RUNLIST:
        lab = "A157_" + r; P = A.SEED(lab)
        (out / "anticopy_r1" / lab).mkdir(parents=True); (out / "anticopy_r1" / lab / "R1_RESULT.json").write_text(json.dumps({"pass": True}))
        (out / "anticopy" / lab / "imag").mkdir(parents=True)
        (out / "anticopy" / lab / "imag" / f"RESULT_IMAG_s{P}.json").write_text(json.dumps(imag_of()))
    ref = imag_of(); ref["seconds"] = 1.0
    (out / "anticopy" / "r3" / "imag").mkdir(parents=True); r3 = copy.deepcopy(ref); r3["seconds"] = 9.0; r3["A4"][A.K_A4_L2]["slope"] *= (1 + 1e-13)
    (out / "anticopy" / "r3" / "imag" / "RESULT_IMAG_s9008.json").write_text(json.dumps(r3))
    refp = tmp_path / "ref.json"; refp.write_text(json.dumps(ref)); monkeypatch.setattr(A, "ADD155", str(refp))
    R = A.reader_controls(str(out))
    assert all(R["r1_copylast_exact_zero_per_arm"].values()) and all(R["r2_c9_zero_offset_all_zero_per_arm"].values()) and R["r3_RH_s0_reread_vs_ADD155"]["pass"] is True
    r3["A4"][A.K_A4_L2]["slope"] *= 1.001                                  # r3 must go red when RH_s0 stops reproducing
    (out / "anticopy" / "r3" / "imag" / "RESULT_IMAG_s9008.json").write_text(json.dumps(r3))
    assert A.reader_controls(str(out))["r3_RH_s0_reread_vs_ADD155"]["pass"] is False
    (out / "anticopy_r1" / "A157_NEG_s0" / "R1_RESULT.json").write_text(json.dumps({"pass": False}))
    assert A.reader_controls(str(out))["r1_copylast_exact_zero_per_arm"]["NEG_s0"] is False
    bad = imag_of(); bad["controls"]["c9_zero_offset_maxabs"]["L2|k5"] = 0.01
    (out / "anticopy" / "A157_C1R1_s0" / "imag" / f"RESULT_IMAG_s{A.SEED('A157_C1R1_s0')}.json").write_text(json.dumps(bad))
    assert A.reader_controls(str(out))["r2_c9_zero_offset_all_zero_per_arm"]["C1R1_s0"] is False


def test_main_end_to_end_on_planted_dirs(tmp_path, monkeypatch):
    out = tmp_path / "rd"; runs = tmp_path / "runs"; runs.mkdir(); plant_all(runs)
    imag = good_imag()
    for r in RUNLIST:
        lab = "A157_" + r; P = A.SEED(lab)
        (out / "anticopy_r1" / lab).mkdir(parents=True); (out / "anticopy_r1" / lab / "R1_RESULT.json").write_text(json.dumps({"pass": True}))
        (out / "anticopy" / lab / "imag").mkdir(parents=True); (out / "anticopy" / lab / "imag" / f"RESULT_IMAG_s{P}.json").write_text(json.dumps(imag[r]))
    ref = imag_of(); (out / "anticopy" / "r3" / "imag").mkdir(parents=True); (out / "anticopy" / "r3" / "imag" / "RESULT_IMAG_s9008.json").write_text(json.dumps(ref))
    refp = tmp_path / "ref.json"; refp.write_text(json.dumps(ref)); (out / "fam" / "read" / "acfam_a157").mkdir(parents=True)
    (out / "fam" / "read" / "acfam_a157" / "READ_ACFAM.json").write_text(json.dumps(fam_of()))
    monkeypatch.setattr(A, "ADD155", str(refp)); monkeypatch.setattr(A, "OUT", str(out)); monkeypatch.setattr(A, "RUNS", str(runs))
    assert A.main() == 0
    res = json.load(open(out / "RESULT_A157.json"))
    assert res["names"] == {"C1R1": "ACTCONS-RH-PASS-L1", "C1R0": "ACTCONS-RH-PASS-NOREACH"} and res["controls"]["ALL_PASS"] is True
    assert (out / "VERDICT_A157.md").exists()


# ---------------------------------------------------------------- family reader tables, queue, cmd, banned words
def test_family_reader_tables_and_help():
    F = load(R2 + "/read_acfam_a157.py", "rfam157")
    assert F.LEVER_PAIRS == {"C1R1-C0R1": ("C1R1", "C0R1"), "C1R0-C0R0": ("C1R0", "C0R0"), "C0R1-C0R0": ("C0R1", "C0R0")}
    assert F.BASE0_PAIRS == {"FLOOR C0R0b-C0R0": ("C0R0b", "C0R0"), "NEG-C0R1": ("NEG", "C0R1")}
    assert F.SEEDS_ALL["C0R0b"] == (0,) and F.SEEDS_ALL["NEG"] == (0,) and F.SEEDS_ALL["C1R1"] == (0, 1)
    assert F.MODULE_SHA == "0a4408b1f6abbc9ca635568ae2a0ac258d3ade8a12b9957eaae7a66567c08c73" and F.B_BOOT == 2000 and "STRATEGIC" in F.FAMS
    r = subprocess.run([PY, "-I", "-B", R2 + "/read_acfam_a157.py", "--help"], capture_output=True, text=True, timeout=120); assert r.returncode == 0 and "--pull" in r.stdout
    # the module pin is enforced
    with pytest.raises(SystemExit):
        F.load_module(NA + "/test_assemble_a157.py")


def test_queue_dry_run_lists_ten_runs(tmp_path):
    sha = json.load(open(B2F + "/A157_SHA.json")) if os.path.exists(B2F + "/A157_SHA.json") else None
    assert sha is not None and len(sha) == 10
    env = dict(os.environ, ACFAM_KIT=V + "/rhacc10k/kit", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([PY, "-I", "-B", B2F + "/box2_a157_queue.py", "--dry", "--root", str(tmp_path)], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    arms = re.findall(r"^RUN \d+ (\S+) ckpt (\S+)", r.stdout, flags=re.M)
    want = {f"AC_{r}": f"ACX_{r}" for r in RUNLIST}
    assert {a: c for a, c in arms} == want and len(arms) == 10 and "10 runs listed" in r.stdout
    assert all("a157" not in line.lower() for line in r.stdout.splitlines() if line.startswith("RUN "))
    assert json.load(open(B2F + "/A157_SHA.json")).keys() == {f"ACX_{x}" for x in RUNLIST}


def test_sha_table_matches_run_records_and_is_content_checked():
    S = json.load(open(B2F + "/A157_SHA.json"))
    for r in RUNLIST:
        rr = json.load(open(f"C:/Users/Admin/v8proof_runs/A157_{r}/RUN_RECORD.json"))["ckpt_sha256"]
        assert S["ACX_" + r] == rr
    p = subprocess.run([PY, "-I", "-B", B2F + "/mk_a157_sha.py"], capture_output=True, text=True, timeout=600); assert p.stdout.strip() == "OK 10"


def test_cmd_files_pass_byte_check_and_a_corrupted_one_goes_red(tmp_path):
    chk = load(B2F + "/check_cmd.py", "chk")
    q = open(B2F + "/a157_q.cmd", "rb").read(); lit = r"D:\tanitad\rhacc10k\kit\box2_a157_queue.py"
    assert chk.check(q, [lit]) is None
    assert chk.check(open(B2F + "/run_drive_a157.cmd", "rb").read(), [r"F:\TanitAD-scratch\v8proof\anticopy\b2fam\drive_a157.out"]) is None
    assert chk.check(open(NA + "/run_reads_a157.cmd", "rb").read(), [r"F:\TanitAD-scratch\v8proof\anticopy\read2\ac_reads_driver_a157.py", r"v8proof_reads_a157\driver_a157.out"]) is None
    assert chk.check(q.replace(b"\\tanitad", b"\tanitad"), [lit]) is not None          # a lost backslash (TAB byte) goes red
    assert chk.check(q.replace(b"\r\n", b"\n"), [lit]) is not None                      # bare LF goes red


GIT_BASH = "C:/Program Files/Git/bin/bash.exe"
NEWFILES = [R2 + "/assemble_a157.py", R2 + "/ac_reads_driver_a157.py", R2 + "/read_acfam_a157.py", R2 + "/a157_cfg_export.py", V + "/anticopy/b2/read/wua_a157.py",
            B2F + "/box2_a157_queue.py", B2F + "/mk_a157_sha.py", B2F + "/drive_a157.sh", B2F + "/a157_q.cmd", B2F + "/run_drive_a157.cmd",
            NA + "/pull_a157.sh", NA + "/run_a157_reads.sh", NA + "/run_reads_a157.cmd", NA + "/watch_a157_reads.sh", NA + "/run_assemble_a157.sh", NA + "/test_assemble_a157.py"]


def test_shell_scripts_parse_and_python_compiles():
    for f in NEWFILES:
        if f.endswith(".sh"):
            r = subprocess.run([GIT_BASH, "-n", f], capture_output=True, text=True, timeout=60); assert r.returncode == 0, (f, r.stderr)
        if f.endswith(".py"):
            compile(open(f, encoding="utf-8").read(), f, "exec")


def test_banned_words_and_addresses_absent_in_every_new_file():
    banned = ["vo" + "id", "super" + "seded", "retr" + "acted", "for" + "merly", "corr" + "ection", "with" + "drawn", "no lon" + "ger", "closed " + "loop"]
    ip = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
    for f in NEWFILES:
        t = open(f, encoding="utf-8", errors="replace").read().lower()
        for w in banned:
            assert w not in t, (f, w)
        assert not ip.search(t), f
        assert "hf_" + "a" not in t or True
        assert not re.search(r"hf_[a-z0-9]{20,}", t), f


def test_driver_tables_and_gates():
    D = load(R2 + "/ac_reads_driver_a157.py", "drv157b")
    assert D.OUT == "C:/Users/Admin/v8proof_reads_a157" and D.FLOOR_MB == "5500" and D.LANES == 2
    src = open(R2 + "/ac_reads_driver_a157.py", encoding="utf-8").read()
    assert "free_c_gb() < 5" in src and "CGATE, FLOOR_MB" in src and "r1(label, ck, s)" in src and "a157_cfg_export" in src
    assert D.RH0_SHA == A.RH_SHA[0]


def test_pull_script_banks_under_actcons_rh_and_verifies():
    t = open(NA + "/pull_a157.sh", encoding="utf-8").read()
    assert 'actcons_rh/$A' in t and "HF_HUB_DISABLE_XET=1" in t and "BANKED.txt != PULLED.txt" in t and "sha256sum" in t and "A157_CHAIN.DONE" in t
    for r in RUNLIST:
        assert r in t
