"""test_assemble_a179.py -- tests of the ADD179 read stack: assemble_a179.py (card sections 5 and 6: bars 1-5, names, order, build / trainer / reader / ceiling controls), pseudo seeds, the ceiling instrument, the family-reader tables, the box-2 queue dry-run, .cmd byte checks, banned words.
Run whole: C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -m pytest -q -p no:cacheprovider --basetemp C:/Users/Admin/pytest_a179_bt F:/TanitAD-scratch/v8proof/next_arms/test_assemble_a179.py
Known inputs reproduce known outputs; each deliberate regression goes red for its bar, its control and the name order."""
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


A = load(R2 + "/assemble_a179.py", "assemble_a179")
RUNLIST = A.RUNLIST
K2, K1, K3 = A.K_A4_L2, A.K_A4_L1, A.K_A3_L2GAP


# ---------------------------------------------------------------- planted imag results
def cell4(slope, lo=None, hi=None):
    return {"slope": slope, "ci": [slope - 0.05 if lo is None else lo, slope + 0.05 if hi is None else hi]}


def cell3(skill, lo=0.5, hi=1.5, r2=0.6):
    return {"skill": skill, "oracle_r2": r2, "ci": [lo, hi], "mse_imag": 1.0, "mse_copy": 2.0}


def imag_of(l2=0.17, l1=0.17, gap_ci=(0.5, 1.5), speed_ci=(0.5, 1.5), gap_skill=0.4, lo=None):
    a3 = {}
    for lvl, k in (("L1", 10), ("L2", 5), ("L3", 3)):
        a3[f"{lvl}|k{k}|lead_gap"] = cell3(gap_skill, *gap_ci)
        a3[f"{lvl}|k{k}|speed"] = cell3(0.3, *speed_ci)
    a4 = {K1: cell4(l1), K2: cell4(l2, lo=lo), "L3|k3|lon|lead_gap": cell4(0.0, -0.3, 0.3)}
    return {"A3": a3, "A4": a4, "controls": {"c9_zero_offset_maxabs": {"L1|k10": 0.0, "L2|k5": 0.0, "L3|k3": 0.0}}}


FLOOR = 0.25688
CSTAR = 0.17                                       # c* of every C1P arm in the good fixture


def good_imag():
    d = {}
    for s in (0, 1, 2):
        d[f"C0R0_s{s}"] = imag_of(l2=-0.95)
        d[f"C1P_s{s}"] = imag_of(l2=0.17)             # ratio 1.0 against c* 0.17; lower bound 0.12 > 0
    d["NEG3_s0"] = imag_of(l2=-1.8)                 # below C0R0_s0 (-0.95) by 0.85 > floor; C1P_s0 above C0R0_s0 by 1.12 > floor
    return d


def good_ceil():
    return {f"C1P_s{s}": CSTAR for s in (0, 1, 2)}


def fam_of(c1p="PASS"):
    return {"bar3": {"ADD179": {"pairs": {"C1P-C0R0": {"bar3": c1p, "separated_worse_cells": ["LATERAL:x"] if c1p == "FAIL" else []}}}}}


def D(imag=None, ceil=None, fam="ok", ok=True, floor=FLOOR):
    return A.decide(good_imag() if imag is None else imag, good_ceil() if ceil is None else ceil, fam_of() if fam == "ok" else fam, ok, floor)


def name(**kw): return D(**kw)["names"]["C1P"]


def test_known_inputs_known_names():
    r = D()
    assert r["names"]["C1P"] == "ACTCONS-CAL-PASS"
    b = r["bars"]["C1P"]
    assert b["bar1"]["pass"] and b["bar2"]["pass"] and b["bar3"]["pass"] and b["bar4"]["pass"] and r["bar5"]["pass"] is True
    assert abs(b["bar4"]["diff_X_minus_C0R0_s0"] - 1.12) < 1e-12 and abs(r["bar5"]["drop_C0R0_minus_NEG3"] - 0.85) < 1e-12
    assert [round(p["ratio_s_over_cstar"], 6) for p in b["bar1"]["per_base"]] == [1.0, 1.0, 1.0]
    assert b["A4_uncalibrated_ADD155_label_beside"] == "WEAK"           # ADD155's uncalibrated band [0.5, 1.5] reads this calibrated arm as WEAK: beside, decides nothing


def test_labels_match_adds155_rule():
    assert A.a4_label([cell4(1.0)] * 3) == "KINEMATIC" and A.a4_label([cell4(0.3, 0.1, 0.5)] * 3) == "WEAK" and A.a4_label([cell4(-0.8, -1, -0.6)] * 3) == "WRONG-SIGN"
    assert A.a3_label([cell3(0.4)] * 3) == "IMAGINES" and A.a3_label([cell3(-1, -2, -1)] * 3) == "WORSE-THAN-COPY" and A.a3_label([cell3(0, -1, 1)] * 3) == "COPIES"
    assert A.a3_label([cell3(0.4, r2=0.01)] * 3) == "UNREADABLE"


def test_bar1_each_condition_and_the_suffix():
    # lower bound <= 0 at one base
    d = good_imag(); d["C1P_s1"] = imag_of(l2=0.17, lo=-0.01)
    r = D(imag=d); assert r["bars"]["C1P"]["bar1"]["pass"] is False and r["names"]["C1P"] == "ACTCONS-CAL-FAIL-RESPONSE-2OF3"
    # ratio above 1.5 at one base (slope 0.30 / c* 0.17 = 1.76)
    d = good_imag(); d["C1P_s2"] = imag_of(l2=0.30); r = D(imag=d)
    assert r["bars"]["C1P"]["bar1"]["per_base"][2]["ratio_in_band"] is False and r["names"]["C1P"] == "ACTCONS-CAL-FAIL-RESPONSE-2OF3"
    # ratio below 0.5 (0.05 / 0.17 = 0.29) at two bases: exactly one base holds -> no suffix
    d = good_imag(); d["C1P_s1"] = imag_of(l2=0.05, lo=0.01); d["C1P_s2"] = imag_of(l2=0.05, lo=0.01)
    assert name(imag=d) == "ACTCONS-CAL-FAIL-RESPONSE"
    # wrong sign at all three: no suffix
    d = good_imag()
    for s in (0, 1, 2): d[f"C1P_s{s}"] = imag_of(l2=-0.5)
    assert name(imag=d) == "ACTCONS-CAL-FAIL-RESPONSE"
    # the ratio is against the arm's OWN ceiling: a bigger c* at base 1 moves the ratio below the band
    c = good_ceil(); c["C1P_s1"] = 0.5
    r = D(ceil=c); assert r["bars"]["C1P"]["bar1"]["per_base"][1]["ratio_in_band"] is False and r["names"]["C1P"] == "ACTCONS-CAL-FAIL-RESPONSE-2OF3"
    # ceiling absent -> pending, never a name
    c = good_ceil(); c["C1P_s0"] = None
    assert name(ceil=c).startswith("PENDING")


def test_each_other_bar_regression_goes_red_with_its_name():
    base = good_imag()
    d = copy.deepcopy(base)
    for s in (0, 1, 2): d[f"C1P_s{s}"] = imag_of(speed_ci=(-2.0, -1.0))
    r = D(imag=d); assert r["bars"]["C1P"]["bar2"]["pass"] is False and r["names"]["C1P"] == "ACTCONS-CAL-FAIL-LEVEL"
    d = copy.deepcopy(base); d["C1P_s2"] = imag_of(gap_ci=(-0.5, 0.0))                 # A3 lead_gap interval of X entirely below C0R0's at one base
    r = D(imag=d); assert r["bars"]["C1P"]["bar2"]["separated_worse_than_C0R0_per_base"] == [False, False, True] and r["names"]["C1P"] == "ACTCONS-CAL-FAIL-LEVEL"
    r = D(fam=fam_of("FAIL")); assert r["bars"]["C1P"]["bar3"]["pass"] is False and r["names"]["C1P"] == "ACTCONS-CAL-FAIL-COST"
    # bar 4: slope difference at RH_s0 not above the floor (C1P_s0 0.17 vs C0R0_s0 -0.01: diff 0.18 < 0.257); NEG3 kept far below
    d = copy.deepcopy(base); d["C0R0_s0"] = imag_of(l2=-0.01); d["NEG3_s0"] = imag_of(l2=-1.8)
    r = D(imag=d); assert r["bar5"]["pass"] is True and r["bars"]["C1P"]["bar4"]["pass"] is False and r["names"]["C1P"] == "ACTCONS-CAL-FAIL-RESPONSE"
    # bar 5: NEG3 not below C0R0_s0 by more than the floor -> INVALID, whatever the other bars say
    d = copy.deepcopy(base); d["NEG3_s0"] = imag_of(l2=-0.80)                          # C0R0_s0 -0.95: NEG3 is ABOVE it
    r = D(imag=d); assert r["bar5"]["pass"] is False and r["names"]["C1P"] == "ACTCONS-CAL-INVALID"
    d = copy.deepcopy(base); d["NEG3_s0"] = imag_of(l2=-1.10)                          # below by 0.15 < 0.257
    assert name(imag=d) == "ACTCONS-CAL-INVALID"
    assert name(ok=False) == "ACTCONS-CAL-INVALID"                                      # a failing control


def test_name_order_first_failing_wins():
    d = good_imag()
    for s in (0, 1, 2): d[f"C1P_s{s}"] = imag_of(l2=-0.2, speed_ci=(-2.0, -1.0))        # bars 1, 2 and 4 fail
    assert name(imag=d) == "ACTCONS-CAL-FAIL-LEVEL"                                      # 2 before 1
    assert name(imag=d, fam=fam_of("FAIL")) == "ACTCONS-CAL-FAIL-COST"                    # 3 before 2
    d["NEG3_s0"] = imag_of(l2=-0.90)
    assert name(imag=d, fam=fam_of("FAIL")) == "ACTCONS-CAL-INVALID"                      # 5 before 3
    assert name(fam=fam_of("FAIL"), ok=False) == "ACTCONS-CAL-INVALID"                    # controls before 3


def test_pending_never_written_as_a_name_and_earlier_pending_blocks_a_later_name():
    assert name(fam=None).startswith("PENDING") and "FAIL-COST" in name(fam=None)
    d = good_imag(); d["C1P_s1"] = None
    assert name(imag=d).startswith("PENDING")
    assert name(ok=None).startswith("PENDING")
    assert name(floor=None).startswith("PENDING")
    # a later definite failure never becomes the name while an EARLIER check is undecided (the family read is pending, bar 2 fails)
    d = good_imag()
    for s in (0, 1, 2): d[f"C1P_s{s}"] = imag_of(speed_ci=(-2.0, -1.0))
    n = name(imag=d, fam=None)
    assert n.startswith("PENDING") and "first failing so far: ACTCONS-CAL-FAIL-LEVEL" in n
    # a definite failure earlier in the order IS a name while a later check is pending
    assert name(imag=d, ok=True, fam=fam_of("PASS")) == "ACTCONS-CAL-FAIL-LEVEL"
    c = good_ceil(); c["C1P_s0"] = None
    assert name(imag=d, ceil=c) == "ACTCONS-CAL-FAIL-LEVEL" or name(imag=d, ceil=c).startswith("PENDING")


# ---------------------------------------------------------------- pseudo seeds, wrapper, driver tables
def test_pseudo_seeds_are_9029_to_9033_and_unused_elsewhere():
    assert [A.SEED("A179_" + r) for r in RUNLIST] == [9029, 9030, 9031, 9032, 9033]
    assert A.SEED("r1") == 9007 and A.SEED("r3") == 9008 and A.SEED("A157_NEG_s0") == 9028
    drv = load(R2 + "/ac_reads_driver_a179.py", "drv179")
    assert drv.PSEUDO == A.PSEUDO and drv.ORDER == ["A179_" + r for r in RUNLIST] and drv.SEED("A179_C1P_s2") == 9033 and drv.RUNLIST == RUNLIST
    pat = re.compile(r"\b(9029|903[0-4])\b")
    new = {"wua_a179.py", "ac_reads_driver_a179.py", "assemble_a179.py", "read_acfam_a179.py", "test_assemble_a179.py", "a179_cfg_export.py", "wua_a157.py", "test_assemble_a157.py"}
    hits = []
    for d in (V + "/anticopy/read", R2, V + "/anticopy/b2/read", B2F, V + "/anticopy/b2fam/read", NA, NA + "/headread", V + "/wua", V + "/headway"):
        if not os.path.isdir(d): continue
        for f in os.listdir(d):
            if f.endswith((".py", ".sh", ".cmd", ".json", ".md")) and f not in new and "a179" not in f.lower() and os.path.isfile(f"{d}/{f}"):
                if pat.search(open(f"{d}/{f}", encoding="utf-8", errors="replace").read()): hits.append(f"{d}/{f}")
    assert hits == [] or hits == [NA + "/HANDOFF_A179.md"], hits         # the coordinator's own handoff names the card's seeds


def test_wrapper_registers_the_five_labels_after_a157():
    src = open(V + "/anticopy/b2/read/wua_a179.py", encoding="utf-8").read()
    assert 'RUNS = ("C1P_s0", "NEG3_s0", "C1P_s1", "C0R0_s2", "C1P_s2")' in src and "range(9029, 9034)" in src and "import wua_a157 as X" in src
    r = subprocess.run([PY, "-I", "-B", "-c", "import sys; sys.argv=['x']; sys.path.insert(0, %r); import wua_a179 as W; print([W.N.P.ORDER.index('A179_' + r) + 9000 for r in W.RUNS])" % (V + "/anticopy/b2/read")],
                       capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert r.stdout.strip().endswith("[9029, 9030, 9031, 9032, 9033]"), (r.stdout, r.stderr[-400:])


def test_driver_tables_gates_and_reused_ceilings():
    Dr = load(R2 + "/ac_reads_driver_a179.py", "drv179b")
    assert Dr.OUT == "C:/Users/Admin/v8proof_reads_a179" and Dr.FLOOR_MB == "5500" and Dr.LANES == 2 and Dr.RH0_SHA == A.RH_SHA[0]
    assert Dr.REUSED == {"A157_C0R0_s0": 9019, "A157_C0R0_s1": 9023} and A.REUSED_SEED == {"C0R0_s0": 9019, "C0R0_s1": 9023}
    src = open(R2 + "/ac_reads_driver_a179.py", encoding="utf-8").read()
    assert "free_c_gb() < 5" in src and "CGATE, FLOOR_MB" in src and "r1(label, ck, s)" in src and "a179_cfg_export" in src and "ceiling(label," in src and "do_reused_ceilings" in src
    # the driver keeps the extraction npz (only the tokgrid is deleted) so the ceiling can be read
    assert "_tokgrid.npy" in src and "os.remove(tg)" in src and src.count("os.remove(") == 1
    for lab, P in (("A157_C0R0_s0", 9019), ("A157_C0R0_s1", 9023)):
        assert os.path.exists(f"C:/Users/Admin/v8proof_reads_a157/anticopy/{lab}/ext/WUA_RH_s{P}.npz"), lab        # the reused extractions still exist on disk


# ---------------------------------------------------------------- ceiling instrument and ceiling control
def test_ceiling_instrument_reproduces_the_base_reading_and_the_reused_controls_pass(tmp_path):
    out = tmp_path / "c"
    r = subprocess.run([PY, "-I", "-B", R2 + "/reader_ceiling_a179.py", "--ext", "C:/Users/Admin/wua_work/ext/WUA_RH_s0.npz", "--label", "RH_s0", "--out", str(out)], capture_output=True, text=True, timeout=900, env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))
    assert r.returncode == 0, r.stderr[-600:]
    j = json.load(open(out / "READER_CEILING.json"))
    assert abs(j["lead_gap"]["reader_ceiling_slope"] - 0.167) < 0.001 and abs(j["lead_gap"]["ci"][0] - 0.097) < 0.001 and abs(j["lead_gap"]["ci"][1] - 0.256) < 0.001      # card section 1, row 260
    assert j["lead_gap"]["n_pairs"] == 1453 and j["lead_gap"]["n_clips"] == 56 and len(j["ext_sha256"]) == 64


def test_ceiling_control_inside_and_outside_the_base_intervals():
    ok = A.ceiling_control({"A157_C0R0_s0": 0.1687, "A157_C0R0_s1": 0.1664}); assert ok["PASS"] is True
    assert A.ceiling_control({"A157_C0R0_s0": 0.30, "A157_C0R0_s1": 0.1664})["PASS"] is False            # above [0.097, 0.256]
    assert A.ceiling_control({"A157_C0R0_s0": 0.1687, "A157_C0R0_s1": 0.05})["PASS"] is False             # below [0.096, 0.261]
    assert A.ceiling_control({"A157_C0R0_s0": 0.1687, "A157_C0R0_s1": None})["PASS"] is None
    assert A.CEIL_BASE_INTERVAL == {0: [0.097, 0.256], 1: [0.096, 0.261]}


def test_floor_loader_and_the_reused_reads_on_disk():
    f, c = A.load_floor("C:/Users/Admin/v8proof_reads_a157")
    assert abs(f - 0.256882239173961) < 1e-12 and c["pass"] is True and "RESULT_A157.json" in c["key_path"] and "floor.A4_L2_slope_abs_C0R0b_minus_C0R0_s0" in c["key_path"]
    im = A.gather_imag(out_dir="C:/Users/Admin/nonexistent_a179", reused_dir="C:/Users/Admin/v8proof_reads_a157")
    assert abs(im["C0R0_s0"]["A4"][K2]["slope"] - (-0.965835014621032)) < 1e-12 and im["C0R0_s1"] is not None and im["C1P_s0"] is None


def test_floor_cross_check_goes_red_when_the_key_disagrees(tmp_path):
    root = tmp_path / "r157"
    for lab, P, sl in (("A157_C0R0_s0", 9019, -0.9), ("A157_C0R0b_s0", 9027, -0.7)):
        d = root / "anticopy" / lab / "imag"; d.mkdir(parents=True); (d / f"RESULT_IMAG_s{P}.json").write_text(json.dumps(imag_of(l2=sl)))
    (root / "RESULT_A157.json").write_text(json.dumps({"floor": {"A4_L2_slope_abs_C0R0b_minus_C0R0_s0": 0.2}}))
    f, c = A.load_floor(str(root)); assert c["pass"] is True
    (root / "RESULT_A157.json").write_text(json.dumps({"floor": {"A4_L2_slope_abs_C0R0b_minus_C0R0_s0": 0.3}}))
    f, c = A.load_floor(str(root)); assert c["pass"] is False
    assert A.load_floor(str(tmp_path / "none"))[0] is None


# ---------------------------------------------------------------- build controls (planted, then the real files)
def plant_build(root, c=(0.236, 0.249, 0.235), ci_lo=(0.197, 0.211, 0.197)):
    import torch
    pd = root / "probe"; pd.mkdir(parents=True)
    cal = {"bases": {}, "files": {}}
    gens = {}
    for b in (0, 1, 2):
        w = torch.randn(128, dtype=torch.float32); gen = {"schema": "x", "w": w, "b": 3.5 * (b + 1), "meta": {"base_sha256": A.RH_SHA[b]}}
        gp = root / f"base_probe_s{b}.pt"; torch.save(gen, gp); gens[b] = gen
        cr = float(c[b])
        cal["bases"][f"RH_s{b}"] = {"base_probe": str(gp), "c": cr, "c_r": cr, "ci": [ci_lo[b], cr + 0.05], "w_act_cons": 1e-4 * cr}
        torch.save({"schema": "x", "w": w / cr, "b": 3.5 * (b + 1) / cr, "meta": {"base_sha256": A.RH_SHA[b]}}, pd / f"PROBE179_RH_s{b}.pt")
    torch.save({"schema": "x", "w": gens[0]["w"] * (-1.0 / 3.0), "b": -3.5 / 3.0, "meta": {"base_sha256": A.RH_SHA[0]}}, pd / "PROBE179_RH_s0_N3.pt")
    names = {"s0": "PROBE179_RH_s0.pt", "s1": "PROBE179_RH_s1.pt", "s2": "PROBE179_RH_s2.pt", "s0_N3": "PROBE179_RH_s0_N3.pt"}
    for k, n in names.items(): cal["files"][k] = A.sha_file(str(pd / n))
    (pd / "CALIB179.json").write_text(json.dumps(cal))
    (pd / "PROBES.sha256").write_text("".join(f"{cal['files'][k]}  {n}\n" for k, n in names.items()))
    pj = {"probes": dict(cal["files"]), "w": {"s0": f"{1e-4 * c[0]:.3g}", "s1": f"{1e-4 * c[1]:.3g}", "s2": f"{1e-4 * c[2]:.3g}", "s0_N3": "0.0003"}}
    pj["w"] = {k: float(v) for k, v in pj["w"].items()}
    (root / "PROBES_ADD179.json").write_text(json.dumps(pj))
    return pd, root / "PROBES_ADD179.json", cal, gens


def test_build_controls_pass_and_each_regression_fails(tmp_path):
    import torch
    ok = tmp_path / "ok"; pd, pj, cal, gens = plant_build(ok)
    C, exp = A.build_controls(str(pd), str(pj)); assert C["PASS"] is True, C
    assert exp["W"]["s0_N3"] == 0.0003
    # calib refusal fired in effect: c_r <= 0, or the interval includes 0
    b = tmp_path / "b1"; pd, pj, cal, _ = plant_build(b); cal["bases"]["RH_s1"]["c_r"] = 0.0; (pd / "CALIB179.json").write_text(json.dumps(cal))
    assert A.build_controls(str(pd), str(pj))[0]["calib_refusal_did_not_fire"] is False
    b = tmp_path / "b2"; pd, pj, cal, _ = plant_build(b, ci_lo=(0.197, -0.01, 0.197))
    assert A.build_controls(str(pd), str(pj))[0]["calib_refusal_did_not_fire"] is False
    # a probe file changed after calibration: sha differs
    b = tmp_path / "b3"; pd, pj, cal, _ = plant_build(b); p = torch.load(pd / "PROBE179_RH_s2.pt", weights_only=False); p["b"] += 1.0; torch.save(p, pd / "PROBE179_RH_s2.pt")
    C = A.build_controls(str(pd), str(pj))[0]; assert C["probe_files_sha_equal_calib"] is False and C["PASS"] is False
    # PROBES.sha256 disagrees
    b = tmp_path / "b4"; pd, pj, cal, _ = plant_build(b); (pd / "PROBES.sha256").write_text("0" * 64 + "  PROBE179_RH_s0.pt\n")
    assert A.build_controls(str(pd), str(pj))[0]["probes_sha256_file_equals_calib"] is False
    # meta.base_sha256 differs from the base checkpoint
    b = tmp_path / "b5"; pd, pj, cal, _ = plant_build(b)
    p = torch.load(pd / "PROBE179_RH_s1.pt", weights_only=False); p["meta"]["base_sha256"] = "1" * 64; torch.save(p, pd / "PROBE179_RH_s1.pt")
    cal["files"]["s1"] = A.sha_file(str(pd / "PROBE179_RH_s1.pt")); (pd / "CALIB179.json").write_text(json.dumps(cal)); pjd = json.load(open(pj)); pjd["probes"]["s1"] = cal["files"]["s1"]; open(pj, "w").write(json.dumps(pjd))
    (pd / "PROBES.sha256").write_text("".join(f"{cal['files'][k]}  {n}\n" for k, n in {"s0": "PROBE179_RH_s0.pt", "s1": "PROBE179_RH_s1.pt", "s2": "PROBE179_RH_s2.pt", "s0_N3": "PROBE179_RH_s0_N3.pt"}.items()))
    assert A.build_controls(str(pd), str(pj))[0]["probe_meta_base_sha256_equals_base_checkpoint"] is False
    # w not equal g_b / c_r (a probe scaled by the wrong constant)
    b = tmp_path / "b6"; pd, pj, cal, _ = plant_build(b)
    p = torch.load(pd / "PROBE179_RH_s0.pt", weights_only=False); p["w"] = p["w"] * 1.5; torch.save(p, pd / "PROBE179_RH_s0.pt")
    cal["files"]["s0"] = A.sha_file(str(pd / "PROBE179_RH_s0.pt")); (pd / "CALIB179.json").write_text(json.dumps(cal)); pjd = json.load(open(pj)); pjd["probes"]["s0"] = cal["files"]["s0"]; open(pj, "w").write(json.dumps(pjd))
    (pd / "PROBES.sha256").write_text("".join(f"{cal['files'][k]}  {n}\n" for k, n in {"s0": "PROBE179_RH_s0.pt", "s1": "PROBE179_RH_s1.pt", "s2": "PROBE179_RH_s2.pt", "s0_N3": "PROBE179_RH_s0_N3.pt"}.items()))
    assert A.build_controls(str(pd), str(pj))[0]["probe_w_equals_base_w_over_c_r_and_neg3_is_minus_third"] is False
    # NEG3 is not minus one third of g_0
    b = tmp_path / "b7"; pd, pj, cal, gens = plant_build(b)
    p = torch.load(pd / "PROBE179_RH_s0_N3.pt", weights_only=False); p["w"] = gens[0]["w"] * (-0.5); torch.save(p, pd / "PROBE179_RH_s0_N3.pt")
    cal["files"]["s0_N3"] = A.sha_file(str(pd / "PROBE179_RH_s0_N3.pt")); (pd / "CALIB179.json").write_text(json.dumps(cal)); pjd = json.load(open(pj)); pjd["probes"]["s0_N3"] = cal["files"]["s0_N3"]; open(pj, "w").write(json.dumps(pjd))
    (pd / "PROBES.sha256").write_text("".join(f"{cal['files'][k]}  {n}\n" for k, n in {"s0": "PROBE179_RH_s0.pt", "s1": "PROBE179_RH_s1.pt", "s2": "PROBE179_RH_s2.pt", "s0_N3": "PROBE179_RH_s0_N3.pt"}.items()))
    assert A.build_controls(str(pd), str(pj))[0]["probe_w_equals_base_w_over_c_r_and_neg3_is_minus_third"] is False
    # PROBES_ADD179.json W wrong
    b = tmp_path / "b8"; pd, pj, cal, _ = plant_build(b); pjd = json.load(open(pj)); pjd["w"]["s1"] = 0.0001; open(pj, "w").write(json.dumps(pjd))
    assert A.build_controls(str(pd), str(pj))[0]["probes_json_W_equals_0.0001_c_r_and_neg3_0.0003"] is False


def test_build_controls_on_the_real_probe_files():
    C, exp = A.build_controls()
    assert C["PASS"] is True, C
    assert exp["W"] == {"s0": 2.36e-05, "s1": 2.49e-05, "s2": 2.35e-05, "s0_N3": 0.0003}


# ---------------------------------------------------------------- trainer controls
def plant_run(root, run, exp, **o):
    d = root / f"A179_{run}"; d.mkdir(parents=True)
    c1 = run.startswith(("C1P", "NEG3")); base = int(run[-1])
    lv = {"dagger_p": o.get("dagger", 0.0), "init_ckpt": {"sha256": o.get("init_sha", A.RH_SHA[base]), "n_mismatch_after_load": o.get("mism", 0), "applied": True}}
    sc = {"declared_vs_built": o.get("dvb", "PASS"), "live": {"pass": True, "terms": {"ade": 1.9, "total": o.get("total", 19.0)}, "missing_terms": [], "unexpected_terms": []}, "levers": lv}
    sha, w = A.expected_of(run, exp)
    if c1:
        lv.update({"w_act_cons": o.get("w", w), "act_cons_max": 1.5, "act_cons_probe_sha256": o.get("probe_sha", sha)})
        sc["act_cons_probe"] = {"n_valid": o.get("n_valid", 20.0), "grad_norm_predictor_L2": 5.0, "grad_norm_macro_L2": o.get("macro", 3.0), "grad_norm_act_embed": 2.0, "grad_abs_sum_elsewhere": o.get("elsewhere", 0.0),
                                "control_all_invalid_term": o.get("inv_term", 0.0), "control_all_invalid_has_graph": False, "pass": o.get("ap_pass", True)}
        sc["act_cons"] = {}
    (d / "selfcheck.json").write_text(json.dumps(sc))
    if not o.get("no_pass"):
        (d / "PASS.json").write_text(json.dumps({"run": run, "PASS": o.get("pass", True), "argv_sha256": "a" * 64, "probe_sha256": o.get("probe_sha", sha) if c1 else None}))
    (d / "RUN_RECORD.json").write_text(json.dumps({"run": run, "argv_sha256": o.get("argv_sha", "a" * 64), "ckpt_sha256": "c" * 64}))
    rows = [{"step": 50, "x": 1.0}, {"step": 100, "x": 1.0}]
    if c1 and o.get("act_rows", True):
        for r in rows: r.update({"act_cons": 0.5, "act_cons_n": 30.0})
    if (not c1) and o.get("c0_keys"):
        rows[0].update({"act_cons": 0.5, "act_cons_n": 3.0})
    (d / "train_log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


EXP = {"files": {"s0": "1" * 64, "s1": "2" * 64, "s2": "3" * 64, "s0_N3": "4" * 64}, "W": {"s0": 2.36e-05, "s1": 2.49e-05, "s2": 2.35e-05, "s0_N3": 0.0003}}


def plant_all(root, **over):
    for r in RUNLIST: plant_run(root, r, EXP, **over.get(r, {}))


def test_run_controls_pass_and_each_regression_fails(tmp_path):
    ok = tmp_path / "ok"; ok.mkdir(); plant_all(ok)
    C = A.run_controls(str(ok), EXP); assert all(e["PASS"] for e in C.values()) and len(C) == 5, C
    cases = (("C1P_s0", {"probe_sha": "0" * 64}, "probe_sha_declared"), ("C1P_s0", {"w": 0.0001}, "w_act_cons_equals_CALIB_W"), ("NEG3_s0", {"w": 0.0001}, "w_act_cons_equals_CALIB_W"),
             ("C1P_s1", {"dagger": 0.1}, "dagger_p_zero"), ("C1P_s2", {"act_rows": False}, "logs_act_cons_finite"), ("C0R0_s2", {"init_sha": "1" * 64}, "init_step0_equals_RH"),
             ("C1P_s1", {"mism": 3}, "init_step0_equals_RH"), ("C1P_s2", {"n_valid": 0.0}, "selfcheck_n_valid_positive"), ("C1P_s0", {"macro": 0.0}, "grad_norms_positive_L2_predictor_macro_actembed"),
             ("C1P_s0", {"elsewhere": 1e-9}, "grad_exactly_zero_elsewhere"), ("C1P_s0", {"inv_term": 0.1}, "all_invalid_control_exactly_zero_no_graph"), ("C1P_s0", {"ap_pass": False}, "act_cons_probe_pass"),
             ("C1P_s0", {"dvb": "FAIL"}, "selfcheck_declared_vs_built_PASS"), ("C1P_s0", {"pass": False}, "PASS_json_pass"), ("C1P_s0", {"argv_sha": "b" * 64}, "run_record_argv_equals_PASS"),
             ("C1P_s0", {"total": float("inf")}, "glive_terms_finite"), ("NEG3_s0", {"probe_sha": EXP["files"]["s0"]}, "probe_sha_declared"), ("C0R0_s2", {"c0_keys": True}, "no_act_cons_keys"))
    for run, over, key in cases:
        bad = tmp_path / f"bad_{run}_{key}"; bad.mkdir(); plant_all(bad, **{run: over})
        C = A.run_controls(str(bad), EXP); assert C[run]["PASS"] is False and C[run][key] is False, (run, key, C[run])
    part = tmp_path / "part"; part.mkdir(); plant_run(part, "C1P_s0", EXP)
    assert A.run_controls(str(part), EXP)["C1P_s1"]["present"] is False
    miss = tmp_path / "miss"; miss.mkdir(); plant_all(miss, **{"C1P_s0": {"no_pass": True}}); assert A.run_controls(str(miss), EXP)["C1P_s0"]["present"] is False


def planted_reader(out, imag=None):
    for r in RUNLIST:
        lab = "A179_" + r; P = A.SEED(lab)
        (out / "anticopy_r1" / lab).mkdir(parents=True); (out / "anticopy_r1" / lab / "R1_RESULT.json").write_text(json.dumps({"pass": True}))
        (out / "anticopy" / lab / "imag").mkdir(parents=True)
        (out / "anticopy" / lab / "imag" / f"RESULT_IMAG_s{P}.json").write_text(json.dumps((imag or {}).get(r) or imag_of()))


def test_reader_controls_read_planted_files_and_regressions_fail(tmp_path, monkeypatch):
    out = tmp_path / "rd"; planted_reader(out)
    ref = imag_of(); ref["seconds"] = 1.0
    (out / "anticopy" / "r3" / "imag").mkdir(parents=True); r3 = copy.deepcopy(ref); r3["seconds"] = 9.0; r3["A4"][K2]["slope"] *= (1 + 1e-13)
    (out / "anticopy" / "r3" / "imag" / "RESULT_IMAG_s9008.json").write_text(json.dumps(r3))
    refp = tmp_path / "ref.json"; refp.write_text(json.dumps(ref)); monkeypatch.setattr(A, "ADD155", str(refp))
    R = A.reader_controls(str(out))
    assert all(R["r1_copylast_exact_zero_per_arm"].values()) and all(R["r2_c9_zero_offset_all_zero_per_arm"].values()) and R["r3_RH_s0_reread_vs_ADD155"]["pass"] is True
    r3["A4"][K2]["slope"] *= 1.001                                       # r3 must go red when RH_s0 stops reproducing
    (out / "anticopy" / "r3" / "imag" / "RESULT_IMAG_s9008.json").write_text(json.dumps(r3))
    assert A.reader_controls(str(out))["r3_RH_s0_reread_vs_ADD155"]["pass"] is False
    (out / "anticopy_r1" / "A179_NEG3_s0" / "R1_RESULT.json").write_text(json.dumps({"pass": False}))
    assert A.reader_controls(str(out))["r1_copylast_exact_zero_per_arm"]["NEG3_s0"] is False
    bad = imag_of(); bad["controls"]["c9_zero_offset_maxabs"]["L2|k5"] = 0.01
    (out / "anticopy" / "A179_C1P_s0" / "imag" / f"RESULT_IMAG_s{A.SEED('A179_C1P_s0')}.json").write_text(json.dumps(bad))
    assert A.reader_controls(str(out))["r2_c9_zero_offset_all_zero_per_arm"]["C1P_s0"] is False


def test_all_controls_three_valued():
    rd = {"r1_copylast_exact_zero_per_arm": {r: True for r in RUNLIST}, "r2_c9_zero_offset_all_zero_per_arm": {r: True for r in RUNLIST}, "r3_RH_s0_reread_vs_ADD155": {"pass": True}}
    run_c = {r: {"present": True, "PASS": True} for r in RUNLIST}; ceil_c = {"PASS": True}; fl = {"pass": True}
    assert A.all_controls({"PASS": True}, run_c, rd, ceil_c, fl) is True
    assert A.all_controls({"PASS": False}, run_c, rd, ceil_c, fl) is False                 # build
    rc = copy.deepcopy(run_c); rc["NEG3_s0"]["PASS"] = False; assert A.all_controls({"PASS": True}, rc, rd, ceil_c, fl) is False            # trainer
    rd2 = copy.deepcopy(rd); rd2["r1_copylast_exact_zero_per_arm"]["C0R0_s2"] = False; assert A.all_controls({"PASS": True}, run_c, rd2, ceil_c, fl) is False   # reader r1
    rd3 = copy.deepcopy(rd); rd3["r3_RH_s0_reread_vs_ADD155"]["pass"] = None; assert A.all_controls({"PASS": True}, run_c, rd3, ceil_c, fl) is None
    assert A.all_controls({"PASS": True}, run_c, rd, {"PASS": False}, fl) is False         # ceiling control
    assert A.all_controls({"PASS": True}, run_c, rd, ceil_c, {"pass": False}) is False     # floor source
    rc2 = copy.deepcopy(run_c); rc2["C1P_s1"] = {"present": False}; assert A.all_controls({"PASS": True}, rc2, rd, ceil_c, fl) is None


def test_main_end_to_end_on_planted_dirs(tmp_path, monkeypatch):
    out = tmp_path / "rd"; runs = tmp_path / "runs"; runs.mkdir(); reused = tmp_path / "r157"
    ib = tmp_path / "bld"; pd, pj, cal, _ = plant_build(ib)
    exp = {"files": cal["files"], "W": json.load(open(pj))["w"]}
    plant_all(runs)
    # plant_run used EXP; replant with the real planted build values
    import shutil; shutil.rmtree(runs); runs.mkdir()
    for r in RUNLIST: plant_run(runs, r, exp)
    imag = good_imag(); planted_reader(out, imag)
    for lab, P in (("A157_C0R0_s0", 9019), ("A157_C0R0_s1", 9023)):
        d = reused / "anticopy" / lab / "imag"; d.mkdir(parents=True); (d / f"RESULT_IMAG_s{P}.json").write_text(json.dumps(imag["C0R0_" + lab[-2:]]))
    d = reused / "anticopy" / "A157_C0R0b_s0" / "imag"; d.mkdir(parents=True); (d / "RESULT_IMAG_s9027.json").write_text(json.dumps(imag_of(l2=-0.95 + FLOOR)))
    (reused / "RESULT_A157.json").write_text(json.dumps({"floor": {"A4_L2_slope_abs_C0R0b_minus_C0R0_s0": FLOOR}}))
    for r in RUNLIST:
        c = out / "ceiling" / f"A179_{r}"; c.mkdir(parents=True); (c / "READER_CEILING.json").write_text(json.dumps({"lead_gap": {"reader_ceiling_slope": CSTAR}}))
    for b, c0 in ((0, 0.1687), (1, 0.1664)):
        c = out / "ceiling" / f"A157_C0R0_s{b}"; c.mkdir(parents=True); (c / "READER_CEILING.json").write_text(json.dumps({"lead_gap": {"reader_ceiling_slope": c0}}))
    ref = imag_of(); (out / "anticopy" / "r3" / "imag").mkdir(parents=True); (out / "anticopy" / "r3" / "imag" / "RESULT_IMAG_s9008.json").write_text(json.dumps(ref))
    refp = tmp_path / "ref.json"; refp.write_text(json.dumps(ref)); (out / "fam" / "read" / "acfam_a179").mkdir(parents=True)
    (out / "fam" / "read" / "acfam_a179" / "READ_ACFAM.json").write_text(json.dumps(fam_of()))
    for k, v in (("ADD155", str(refp)), ("OUT", str(out)), ("RUNS", str(runs)), ("REUSED", str(reused)), ("CALIB", str(pd)), ("PROBES_JSON", str(pj))): monkeypatch.setattr(A, k, v)
    assert A.main() == 0
    res = json.load(open(out / "RESULT_A179.json"))
    assert res["names"] == {"C1P": "ACTCONS-CAL-PASS"} and res["controls"]["ALL_PASS"] is True and abs(res["floor"] - FLOOR) < 1e-12
    assert "RESULT_A157.json" in res["floor_key_path"] and (out / "VERDICT_A179.md").exists()
    # a deliberate regression of the build control turns the whole file INVALID
    import torch
    p = torch.load(pd / "PROBE179_RH_s2.pt", weights_only=False); p["b"] += 1.0; torch.save(p, pd / "PROBE179_RH_s2.pt")
    assert A.main() == 0 and json.load(open(out / "RESULT_A179.json"))["names"]["C1P"] == "ACTCONS-CAL-INVALID"


# ---------------------------------------------------------------- family reader tables, queue, cmd, scripts, banned words
def test_family_reader_tables_and_help():
    F = load(R2 + "/read_acfam_a179.py", "rfam179")
    assert F.LEVER_PAIRS == {"C1P-C0R0": ("C1P", "C0R0")} and F.BASE0_PAIRS == {"FLOOR C0R0b-C0R0": ("C0R0b", "C0R0"), "NEG3-C0R0": ("NEG3", "C0R0")}
    assert F.SEEDS_ALL == {"C0R0": (0, 1, 2), "C1P": (0, 1, 2), "NEG3": (0,), "C0R0b": (0,)}
    assert F.MODULE_SHA == "0a4408b1f6abbc9ca635568ae2a0ac258d3ade8a12b9957eaae7a66567c08c73" and F.B_BOOT == 2000 and F.FAMS == ("LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC")
    r = subprocess.run([PY, "-I", "-B", R2 + "/read_acfam_a179.py", "--help"], capture_output=True, text=True, timeout=120); assert r.returncode == 0 and "--pull" in r.stdout
    with pytest.raises(SystemExit):
        F.load_module(NA + "/test_assemble_a179.py")                      # the module pin is enforced


def test_family_reader_on_an_empty_pull_reports_every_family_not_read(tmp_path):
    out = tmp_path / "o"; pull = tmp_path / "p"; pull.mkdir()
    r = subprocess.run([PY, "-I", "-B", R2 + "/read_acfam_a179.py", "--pull", str(pull), "--out", str(out)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-500:]
    j = json.load(open(out / "READ_ACFAM.json"))
    assert j["bar3"]["ADD179"]["PASS_or_FAIL"] == "INCOMPLETE" and all(j["families"][f]["C1P-C0R0"]["status"] == "NOT-READ" for f in j["families"])
    assert A.decide(good_imag(), good_ceil(), j, True, FLOOR)["names"]["C1P"].startswith("PENDING")          # an incomplete family read never becomes a name


def test_queue_dry_run_lists_five_runs(tmp_path):
    env = dict(os.environ, ACFAM_KIT=V + "/rhacc10k/kit", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([PY, "-I", "-B", B2F + "/box2_a179_queue.py", "--dry", "--root", str(tmp_path)], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    arms = re.findall(r"^RUN \d+ (\S+) ckpt (\S+)", r.stdout, flags=re.M)
    assert {a: c for a, c in arms} == {"AC_C1P_s0": "ACX_C1P_s0", "AC_NEG3_s0": "ACX_NEG3_s0", "AC_C1P_s1": "ACX_C1P_s1", "AC_C0R0_s2": "ACX_C0R0_s2", "AC_C1P_s2": "ACX_C1P_s2"}
    assert len(arms) == 5 and "5 runs listed" in r.stdout


def test_sha_table_matches_run_records_and_is_content_checked():
    S = json.load(open(B2F + "/A179_SHA.json"))
    assert sorted(S) == sorted("ACX_" + r for r in RUNLIST)
    for r in RUNLIST:
        assert S["ACX_" + r] == json.load(open(f"C:/Users/Admin/v8proof_runs/A179_{r}/RUN_RECORD.json"))["ckpt_sha256"]
    p = subprocess.run([PY, "-I", "-B", B2F + "/mk_a179_sha.py"], capture_output=True, text=True, timeout=600); assert p.stdout.strip() == "OK 5"


def test_cmd_files_pass_byte_check_and_a_corrupted_one_goes_red():
    chk = load(B2F + "/check_cmd.py", "chk")
    q = open(B2F + "/a179_q.cmd", "rb").read(); lit = r"D:\tanitad\rhacc10k\kit\box2_a179_queue.py"
    assert chk.check(q, [lit]) is None
    assert chk.check(open(B2F + "/run_drive_a179.cmd", "rb").read(), [r"F:\TanitAD-scratch\v8proof\anticopy\b2fam\drive_a179.out"]) is None
    assert chk.check(open(NA + "/run_reads_a179.cmd", "rb").read(), [r"F:\TanitAD-scratch\v8proof\anticopy\read2\ac_reads_driver_a179.py", r"v8proof_reads_a179\driver_a179.out"]) is None
    assert chk.check(q.replace(b"\\tanitad", b"\tanitad"), [lit]) is not None
    assert chk.check(q.replace(b"\r\n", b"\n"), [lit]) is not None


GIT_BASH = "C:/Program Files/Git/bin/bash.exe"
NEWFILES = [R2 + "/assemble_a179.py", R2 + "/ac_reads_driver_a179.py", R2 + "/read_acfam_a179.py", R2 + "/a179_cfg_export.py", R2 + "/reader_ceiling_a179.py", V + "/anticopy/b2/read/wua_a179.py",
            B2F + "/box2_a179_queue.py", B2F + "/mk_a179_sha.py", B2F + "/drive_a179.sh", B2F + "/a179_q.cmd", B2F + "/run_drive_a179.cmd", B2F + "/A179_SHA.json",
            NA + "/run_a179_reads.sh", NA + "/run_reads_a179.cmd", NA + "/watch_a179_reads.sh", NA + "/run_assemble_a179.sh", NA + "/test_assemble_a179.py"]


def test_shell_scripts_parse_and_python_compiles():
    for f in NEWFILES:
        if f.endswith(".sh"):
            r = subprocess.run([GIT_BASH, "-n", f], capture_output=True, text=True, timeout=60); assert r.returncode == 0, (f, r.stderr)
        if f.endswith(".py"):
            compile(open(f, encoding="utf-8").read(), f, "exec")


def test_launch_scripts_gate_on_the_pull_log_and_refuse_twice():
    t = open(NA + "/run_a179_reads.sh", encoding="utf-8").read()
    assert "PULL_BANK_DONE" in t and "pull_a179.log" in t and "REFUSED" in t and "a179_reads.pids" in t and "0x08000200" in t and "run_reads_a179.cmd" in t and "run_drive_a179.cmd" in t and "exit 6" in t
    w = open(NA + "/watch_a179_reads.sh", encoding="utf-8").read()
    assert "A179READS_STOP" in w and "A179READS_DEAD" in w and "A179READS_ALLDONE" in w and "A179_READS_DONE.txt" in w and "ZZA179-DONE" in w
    a = open(NA + "/run_assemble_a179.sh", encoding="utf-8").read()
    assert "read_acfam_a179.py" in a and "assemble_a179.py" in a and "AC_C0R0b_s0" in a and "verify_pull.py" in a and "--seeds 0,1,2" in a
    d = open(B2F + "/drive_a179.sh", encoding="utf-8").read()
    assert 'RUNS="C1P_s0 NEG3_s0 C1P_s1 C0R0_s2 C1P_s2"' in d and "BOX2_BUSY.txt" in d and "5 runs listed" in d and "ZZA179-DONE" in d and "chain_rhacc.sh a179_q" in d
    # the launch script is not fooled by a pull log without the marker
    import tempfile
    assert "grep -aq PULL_BANK_DONE" in t


def test_banned_words_and_addresses_absent_in_every_new_file():
    banned = ["vo" + "id", "super" + "seded", "retr" + "acted", "for" + "merly", "corr" + "ection", "with" + "drawn", "no lon" + "ger", "closed " + "loop"]
    ip = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
    for f in NEWFILES:
        t = open(f, encoding="utf-8", errors="replace").read().lower()
        for w in banned:
            assert w not in t, (f, w)
        assert not ip.search(t), f
        assert not re.search(r"hf_[a-z0-9]{20,}", t), f
