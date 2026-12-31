"""test_assemble_a180.py -- tests of the ADD180 read stack: assemble_a180.py (card sections 5 and 6: bars 1-5 for L1F_s0 and U2_s0, names, order, -NOREG / -WRONG-SIGN suffixes, pending rule, build / trainer / reader / ceiling / floor / NEG3 controls with regression arms),
pseudo seeds, the family-reader tables, the box-2 queue dry-run, .cmd byte checks, scripts, banned words.
Run whole: C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -m pytest -q -p no:cacheprovider --basetemp C:/Users/Admin/pytest_a180_bt F:/TanitAD-scratch/v8proof/next_arms/test_assemble_a180.py"""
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


A = load(R2 + "/assemble_a180.py", "assemble_a180")
K1, K2 = A.K_A4_L1, A.K_A4_L2
G1, G2 = A.K_A3_L1GAP, A.K_A3_L2GAP


def cell4(slope, lo=None, hi=None):
    return {"slope": slope, "ci": [slope - 0.05 if lo is None else lo, slope + 0.05 if hi is None else hi]}


def cell3(skill, lo=0.5, hi=1.5, r2=0.6):
    return {"skill": skill, "oracle_r2": r2, "ci": [lo, hi], "mse_imag": 1.0, "mse_copy": 2.0}


def imag_of(l1=-0.5, l2=-0.95, gap_ci=(0.5, 1.5), speed_ci=(0.5, 1.5), lo1=None, lo2=None):
    a3 = {}
    for lvl, k in (("L1", 5), ("L1", 10), ("L2", 5), ("L2", 15), ("L3", 5)):
        a3[f"{lvl}|k{k}|lead_gap"] = cell3(0.4, *gap_ci)
        a3[f"{lvl}|k{k}|speed"] = cell3(0.3, *speed_ci)
    a4 = {K1: cell4(l1, lo=lo1), K2: cell4(l2, lo=lo2), "L3|k3|lon|lead_gap": cell4(0.0, -0.3, 0.3)}
    return {"A3": a3, "A4": a4, "controls": {"c9_zero_offset_maxabs": {"L1|k10": 0.0, "L2|k5": 0.0, "L3|k3": 0.0}}}


FLOORS = {1: 0.4222, 2: 0.25688}
CSTAR = {"L1F_s0": 0.152, "U2_s0": 0.169}
NEG3 = {"neg3": -1.305, "c0r0": -0.966}


def good_imag():
    return {"C0R0_s0": imag_of(l1=-0.49, l2=-0.966), "L1F_s0": imag_of(l1=0.15, l2=-0.9), "U2_s0": imag_of(l1=-0.5, l2=0.17)}


def fam_of(l1f="PASS", u2="PASS"):
    f = lambda s: {"bar3": s, "separated_worse_cells": ["LATERAL:x"] if s == "FAIL" else []}
    return {"bar3": {"ADD180": {"pairs": {"L1F-C0R0": f(l1f), "U2-C0R0": f(u2)}}}}


def D(imag=None, ceil=None, fam="ok", ok=None, floors=None, neg3="d"):
    return A.decide(good_imag() if imag is None else imag, dict(CSTAR) if ceil is None else ceil, fam_of() if fam == "ok" else fam,
                    {"L1F_s0": True, "U2_s0": True} if ok is None else ok, dict(FLOORS) if floors is None else floors, dict(NEG3) if neg3 == "d" else neg3)


def nm(arm, **kw): return D(**kw)["names"][arm]


def test_known_inputs_known_names():
    r = D()
    assert r["names"] == {"L1F_s0": "ACTCONS-L1-PASS-PENDING-NEG-NOREG", "U2_s0": "ACTCONS-U2-PASS"}
    for a in A.RUNLIST:
        b = r["bars"][a]
        assert b["bar1"]["pass"] and b["bar2"]["pass"] and b["bar3"]["pass"] and b["bar4"]["pass"]
    assert abs(r["bars"]["L1F_s0"]["bar4"]["diff_X_minus_C0R0_s0"] - 0.64) < 1e-12 and abs(r["bars"]["U2_s0"]["bar4"]["diff_X_minus_C0R0_s0"] - 1.136) < 1e-12
    assert abs(r["bars"]["L1F_s0"]["bar1"]["ratio_s_over_cstar"] - 0.15 / 0.152) < 1e-12 and r["bars"]["L1F_s0"]["cell"] == K1 and r["bars"]["U2_s0"]["cell"] == K2
    assert r["bars"]["U2_s0"]["bar5"]["pass"] is True and r["bars"]["L1F_s0"]["bar5"]["pass"] is None and "OPEN" in r["bars"]["L1F_s0"]["bar5"]["status"]
    assert abs(r["bars"]["U2_s0"]["bar5"]["drop_C0R0_minus_NEG3"] - 0.339) < 1e-12
    assert r["bars"]["L1F_s0"]["A4_other_level_cell_beside"]["cell"] == K2 and r["bars"]["U2_s0"]["A4_other_level_cell_beside"]["cell"] == K1


def test_bar1_conditions_use_the_arms_own_level_and_ceiling():
    d = good_imag(); d["L1F_s0"] = imag_of(l1=0.15, lo1=-0.01)
    r = D(imag=d); assert r["bars"]["L1F_s0"]["bar1"]["pass"] is False and r["names"]["L1F_s0"] == "ACTCONS-L1-FAIL-RESPONSE-NOREG"
    d = good_imag(); d["U2_s0"] = imag_of(l2=0.30)
    assert nm("U2_s0", imag=d) == "ACTCONS-U2-FAIL-RESPONSE"
    d = good_imag(); d["U2_s0"] = imag_of(l2=0.05, lo2=0.01)
    assert nm("U2_s0", imag=d) == "ACTCONS-U2-FAIL-RESPONSE"
    c = dict(CSTAR); c["L1F_s0"] = 0.5
    assert nm("L1F_s0", ceil=c) == "ACTCONS-L1-FAIL-RESPONSE-NOREG" and nm("U2_s0", ceil=c) == "ACTCONS-U2-PASS"
    c = dict(CSTAR); c["U2_s0"] = None
    assert nm("U2_s0", ceil=c).startswith("PENDING") and nm("L1F_s0", ceil=c) == "ACTCONS-L1-PASS-PENDING-NEG-NOREG"


def test_wrong_sign_suffix_after_noreg_and_only_on_fail_response():
    d = good_imag(); d["L1F_s0"] = imag_of(l1=-0.5); d["U2_s0"] = imag_of(l2=-0.5)
    r = D(imag=d)
    assert r["names"] == {"L1F_s0": "ACTCONS-L1-FAIL-RESPONSE-NOREG-WRONG-SIGN", "U2_s0": "ACTCONS-U2-FAIL-RESPONSE-WRONG-SIGN"}
    r = D(imag=d, fam=fam_of("FAIL", "FAIL"))
    assert r["names"] == {"L1F_s0": "ACTCONS-L1-FAIL-COST-NOREG", "U2_s0": "ACTCONS-U2-FAIL-COST"} and r["bars"]["L1F_s0"]["negative_slope_beside"] is True
    d = good_imag(); d["L1F_s0"]["A4"][K1] = {"slope": 0.0, "ci": [-0.1, 0.1]}
    assert nm("L1F_s0", imag=d) == "ACTCONS-L1-FAIL-RESPONSE-NOREG"


def test_bar2_each_sub_condition():
    d = good_imag(); d["L1F_s0"] = imag_of(l1=0.15, speed_ci=(-2.0, -1.0))
    r = D(imag=d); assert r["bars"]["L1F_s0"]["bar2"]["pass"] is False and "L1|k5|speed" in r["bars"]["L1F_s0"]["bar2"]["worse_than_copy_cells"] and r["names"]["L1F_s0"] == "ACTCONS-L1-FAIL-LEVEL-NOREG"
    d = good_imag(); d["U2_s0"] = imag_of(l2=0.17, gap_ci=(-2.0, -1.0))
    r = D(imag=d); assert "L1|k10|lead_gap" in r["bars"]["U2_s0"]["bar2"]["worse_than_copy_cells"] and r["names"]["U2_s0"] == "ACTCONS-U2-FAIL-LEVEL"
    d = good_imag(); d["C0R0_s0"] = imag_of(l1=-0.49, l2=-0.966, gap_ci=(1.0, 2.0)); d["U2_s0"] = imag_of(l2=0.17, gap_ci=(0.1, 0.9))
    r = D(imag=d); b = r["bars"]["U2_s0"]["bar2"]
    assert b["worse_than_copy_cells"] == [] and b["separated_worse_than_C0R0"][G1] is True and b["pass"] is False
    d["U2_s0"] = imag_of(l2=0.17, gap_ci=(0.9, 1.9)); assert D(imag=d)["bars"]["U2_s0"]["bar2"]["pass"] is True


def test_bar3_bar4_bar5_and_names():
    assert nm("L1F_s0", fam=fam_of("FAIL", "PASS")) == "ACTCONS-L1-FAIL-COST-NOREG" and nm("U2_s0", fam=fam_of("FAIL", "PASS")) == "ACTCONS-U2-PASS"
    assert nm("U2_s0", fam=fam_of("PASS", "FAIL")) == "ACTCONS-U2-FAIL-COST"
    r = D(floors={1: 0.70, 2: 0.25688}); assert r["bars"]["L1F_s0"]["bar4"]["pass"] is False and r["names"]["L1F_s0"] == "ACTCONS-L1-FAIL-RESPONSE-NOREG" and r["names"]["U2_s0"] == "ACTCONS-U2-PASS"
    assert nm("U2_s0", neg3={"neg3": -1.10, "c0r0": -0.966}) == "ACTCONS-U2-INVALID" and nm("L1F_s0", neg3={"neg3": -1.10, "c0r0": -0.966}) == "ACTCONS-L1-PASS-PENDING-NEG-NOREG"
    assert nm("L1F_s0", ok={"L1F_s0": False, "U2_s0": True}) == "ACTCONS-L1-INVALID-NOREG" and nm("U2_s0", ok={"L1F_s0": False, "U2_s0": True}) == "ACTCONS-U2-PASS"
    assert nm("U2_s0", ok={"L1F_s0": True, "U2_s0": False}) == "ACTCONS-U2-INVALID"


def test_name_order_first_failing_wins():
    d = good_imag(); d["L1F_s0"] = imag_of(l1=-0.6, speed_ci=(-2.0, -1.0)); d["U2_s0"] = imag_of(l2=-0.2, speed_ci=(-2.0, -1.0))
    assert nm("L1F_s0", imag=d) == "ACTCONS-L1-FAIL-LEVEL-NOREG" and nm("U2_s0", imag=d) == "ACTCONS-U2-FAIL-LEVEL"
    f = fam_of("FAIL", "FAIL")
    assert nm("L1F_s0", imag=d, fam=f) == "ACTCONS-L1-FAIL-COST-NOREG" and nm("U2_s0", imag=d, fam=f) == "ACTCONS-U2-FAIL-COST"
    assert nm("U2_s0", imag=d, fam=f, ok={"L1F_s0": True, "U2_s0": False}) == "ACTCONS-U2-INVALID"
    assert nm("U2_s0", imag=d, fam=f, neg3={"neg3": -0.9, "c0r0": -0.966}) == "ACTCONS-U2-INVALID"


def test_pending_never_a_name_and_earlier_pending_blocks_a_later_name():
    assert nm("L1F_s0", fam=None).startswith("PENDING") and "FAIL-COST" in nm("L1F_s0", fam=None)
    d = good_imag(); d["U2_s0"] = None
    assert nm("U2_s0", imag=d).startswith("PENDING") and nm("L1F_s0", imag=d) == "ACTCONS-L1-PASS-PENDING-NEG-NOREG"
    assert nm("U2_s0", ok={"L1F_s0": True, "U2_s0": None}).startswith("PENDING")
    assert nm("U2_s0", floors={1: 0.422, 2: None}).startswith("PENDING")
    assert nm("U2_s0", neg3=None).startswith("PENDING")
    d = good_imag(); d["L1F_s0"] = imag_of(l1=0.15, speed_ci=(-2.0, -1.0))
    n = nm("L1F_s0", imag=d, fam=None)
    assert n.startswith("PENDING") and "first failing so far: ACTCONS-L1-FAIL-LEVEL-NOREG" in n
    assert nm("L1F_s0", imag=d, fam=fam_of()) == "ACTCONS-L1-FAIL-LEVEL-NOREG"


def test_labels_match_adds155_rule():
    assert A.a4_label([cell4(1.0)]) == "KINEMATIC" and A.a4_label([cell4(0.3, 0.1, 0.5)]) == "WEAK" and A.a4_label([cell4(-0.8, -1, -0.6)]) == "WRONG-SIGN"
    assert A.a3_label([cell3(0.4)]) == "IMAGINES" and A.a3_label([cell3(-1, -2, -1)]) == "WORSE-THAN-COPY" and A.a3_label([cell3(0, -1, 1)]) == "COPIES"


def test_pseudo_seeds_9034_9035_and_unused_elsewhere():
    assert [A.SEED("A180_" + r) for r in A.RUNLIST] == [9034, 9035] and A.SEED("A179_C1P_s2") == 9033 and A.SEED("r3") == 9008
    drv = load(R2 + "/ac_reads_driver_a180.py", "drv180")
    assert drv.PSEUDO == A.PSEUDO and drv.ORDER == ["A180_L1F_s0", "A180_U2_s0"] and drv.SEED("A180_U2_s0") == 9035 and drv.LEVEL == {"L1F_s0": 1, "U2_s0": 2}
    pat = re.compile(r"\b(9034|9035)\b")
    new = {"wua_a180.py", "ac_reads_driver_a180.py", "assemble_a180.py", "read_acfam_a180.py", "test_assemble_a180.py", "a180_cfg_export.py"}
    hits = []
    for d in (V + "/anticopy/read", R2, V + "/anticopy/b2/read", B2F, NA, V + "/wua", V + "/headway"):
        if not os.path.isdir(d): continue
        for f in os.listdir(d):
            if f.endswith((".py", ".sh", ".cmd")) and f not in new and "a180" not in f.lower() and "a179" not in f.lower() and os.path.isfile(f"{d}/{f}"):
                if pat.search(open(f"{d}/{f}", encoding="utf-8", errors="replace").read()): hits.append(f"{d}/{f}")
    assert hits == [], hits


def test_wrapper_registers_the_two_labels_after_a179():
    r = subprocess.run([PY, "-I", "-B", "-c", "import sys; sys.argv=['x']; sys.path.insert(0, %r); import wua_a180 as W; print([W.N.P.ORDER.index('A180_' + r) + 9000 for r in W.RUNS])" % (V + "/anticopy/b2/read")],
                       capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert r.stdout.strip().endswith("[9034, 9035]"), (r.stdout, r.stderr[-400:])


def test_driver_tables_gates_and_levels():
    Dr = load(R2 + "/ac_reads_driver_a180.py", "drv180b")
    assert Dr.OUT == "C:/Users/Admin/v8proof_reads_a180" and Dr.FLOOR_MB == "5500" and Dr.RH0_SHA == A.RH_SHA and Dr.REUSED == {"A157_C0R0_s0": 9019}
    src = open(R2 + "/ac_reads_driver_a180.py", encoding="utf-8").read()
    assert "free_c_gb() < 5" in src and "CGATE, FLOOR_MB" in src and "r1(label, ck, s)" in src and "a180_cfg_export" in src and "LEVEL[run]" in src and "for lv in (1, 2)" in src and "own_probe_read180.py" in src
    assert "_tokgrid.npy" in src and src.count("os.remove(") == 1
    assert os.path.exists("C:/Users/Admin/v8proof_reads_a157/anticopy/A157_C0R0_s0/ext/WUA_RH_s9019.npz")
    assert os.path.exists(Dr.CEIL) and os.path.exists(Dr.OWNP)


def test_reader_ceiling_instrument_reproduces_the_reused_controls_at_both_levels(tmp_path):
    ext = "C:/Users/Admin/v8proof_reads_a157/anticopy/A157_C0R0_s0/ext/WUA_RH_s9019.npz"
    got = {}
    for lv in (1, 2):
        r = subprocess.run([PY, "-I", "-B", V + "/actcons180/read/reader_ceiling_a180.py", "--ext", ext, "--label", "A157_C0R0_s0", "--level", str(lv), "--out", str(tmp_path / "c")], capture_output=True, text=True, timeout=900, env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))
        assert r.returncode == 0, r.stderr[-600:]
        got[lv] = json.load(open(tmp_path / "c" / f"READER_CEILING_L{lv}.json"))["lead_gap"]["reader_ceiling_slope"]
    assert round(got[1], 3) == 0.152 and round(got[2], 3) == 0.169
    assert A.ceiling_control({"A157_C0R0_s0|L1": got[1], "A157_C0R0_s0|L2": got[2]})["PASS"] is True


def test_ceiling_control_regressions(tmp_path):
    a = json.load(open(V + "/actcons180/read/ceiling/A157_C0R0_s0/READER_CEILING_L1.json"))["lead_gap"]["reader_ceiling_slope"]
    b = json.load(open("C:/Users/Admin/v8proof_reads_a179/RESULT_A179.json"))["reader_ceilings_c_star_lead_gap_L2_k5"]["A157_C0R0_s0"]
    assert A.ceiling_control({"A157_C0R0_s0|L1": a, "A157_C0R0_s0|L2": b})["PASS"] is True
    assert A.ceiling_control({"A157_C0R0_s0|L1": a * 1.2, "A157_C0R0_s0|L2": b})["PASS"] is False
    assert A.ceiling_control({"A157_C0R0_s0|L1": a, "A157_C0R0_s0|L2": b + 0.01})["PASS"] is False
    assert A.ceiling_control({"A157_C0R0_s0|L1": a, "A157_C0R0_s0|L2": None})["PASS"] is None
    assert A.ceiling_control({"A157_C0R0_s0|L1": a, "A157_C0R0_s0|L2": b}, a179_dir=str(tmp_path))["PASS"] is None


def test_floors_real_and_cross_check_regression(tmp_path):
    f, c = A.load_floors("C:/Users/Admin/v8proof_reads_a157")
    assert abs(f[2] - 0.256882239173961) < 1e-12 and c[2]["pass"] is True and 0.4215 < f[1] < 0.4225 and c[1]["pass"] is True and "floor.A4_L1_slope" in c[1]["key_path"]
    root = tmp_path / "r157"
    for lab, P, l1, l2 in (("A157_C0R0_s0", 9019, -0.5, -0.9), ("A157_C0R0b_s0", 9027, -0.922, -0.643)):
        d = root / "anticopy" / lab / "imag"; d.mkdir(parents=True); (d / f"RESULT_IMAG_s{P}.json").write_text(json.dumps(imag_of(l1=l1, l2=l2)))
    (root / "RESULT_A157.json").write_text(json.dumps({"floor": {A.FLOOR_KEY[1]: 0.422, A.FLOOR_KEY[2]: 0.257}}))
    f, c = A.load_floors(str(root)); assert c[1]["pass"] is True and c[2]["pass"] is True
    (root / "RESULT_A157.json").write_text(json.dumps({"floor": {A.FLOOR_KEY[1]: 0.5, A.FLOOR_KEY[2]: 0.257}}))
    f, c = A.load_floors(str(root)); assert c[1]["pass"] is False and c[2]["pass"] is True
    assert A.load_floors(str(tmp_path / "none"))[0] == {1: None, 2: None}


def test_neg3_source_real_and_regression(tmp_path):
    n, c = A.load_neg3()
    assert abs(n["neg3"] - (-1.304910687847125)) < 1e-12 and abs(n["c0r0"] - (-0.965835014621032)) < 1e-12 and c["pass"] is True
    a179 = tmp_path / "a179"; r157 = tmp_path / "r157"
    (a179 / "anticopy/A179_NEG3_s0/imag").mkdir(parents=True); (r157 / "anticopy/A157_C0R0_s0/imag").mkdir(parents=True)
    (a179 / "RESULT_A179.json").write_text(json.dumps({"bar5": {"NEG3_s0_slope": -1.3, "C0R0_s0_slope": -0.9}}))
    (a179 / "anticopy/A179_NEG3_s0/imag/RESULT_IMAG_s9030.json").write_text(json.dumps(imag_of(l2=-1.3)))
    (r157 / "anticopy/A157_C0R0_s0/imag/RESULT_IMAG_s9019.json").write_text(json.dumps(imag_of(l2=-0.9)))
    assert A.load_neg3(str(a179), str(r157))[1]["pass"] is True
    (a179 / "anticopy/A179_NEG3_s0/imag/RESULT_IMAG_s9030.json").write_text(json.dumps(imag_of(l2=-1.2)))
    assert A.load_neg3(str(a179), str(r157))[1]["pass"] is False
    assert A.load_neg3(str(tmp_path / "x"), str(r157))[0] is None


def test_build_controls_real_files_pass():
    C, exp = A.build_controls()
    assert C["L1F_s0"]["PASS"] is True and C["U2_s0"]["PASS"] is True, C
    assert exp["W"] == {"L1F_s0": 2.45e-05, "U2_s0": 0.000166717} and exp["files"]["L1F_s0"].startswith("94bbdc6d") and exp["files"]["U2_s0"].startswith("03c9abe3")


def plant_build(root):
    import shutil
    pd = root / "probe"; pd.mkdir(parents=True)
    for n in ("PROBE180_L1_RH_s0.pt", "PROBE180_L1RAW_RH_s0.pt", "PROBE180_U2_RH_s0.pt", "L1PROBE180_s0.json", "U2PROBE180_s0.json"): shutil.copy(f"{A.PROBE_DIR}/{n}", pd / n)
    pj = json.load(open(A.PROBES_JSON)); pj["sources"] = {"L1PROBE180_s0.json": A.sha_file(str(pd / "L1PROBE180_s0.json")), "U2PROBE180_s0.json": A.sha_file(str(pd / "U2PROBE180_s0.json"))}
    pj["probes"] = {"L1F_s0": A.sha_file(str(pd / "PROBE180_L1_RH_s0.pt")), "U2_s0": A.sha_file(str(pd / "PROBE180_U2_RH_s0.pt"))}
    (root / "PROBES.json").write_text(json.dumps(pj)); shutil.copy(A.IDENTITY, root / "identity.json")
    return pd, root / "PROBES.json", root / "identity.json", pj


def refresh(pd, pj_path, pj):
    pj["probes"] = {"L1F_s0": A.sha_file(str(pd / "PROBE180_L1_RH_s0.pt")), "U2_s0": A.sha_file(str(pd / "PROBE180_U2_RH_s0.pt"))}
    pj_path.write_text(json.dumps(pj))


def test_build_controls_each_regression_fails(tmp_path):
    import torch
    ok = tmp_path / "ok"; pd, pjp, idp, pj = plant_build(ok)
    C, _ = A.build_controls(str(pd), str(pjp), str(idp)); assert C["L1F_s0"]["PASS"] and C["U2_s0"]["PASS"], C
    b = tmp_path / "b1"; pd, pjp, idp, pj = plant_build(b)
    p = torch.load(pd / "PROBE180_L1_RH_s0.pt", weights_only=False); p["b"] += 1.0; torch.save(p, pd / "PROBE180_L1_RH_s0.pt")
    C, _ = A.build_controls(str(pd), str(pjp), str(idp)); assert C["L1F_s0"]["probe_file_sha_equals_PROBES_ADD180"] is False and C["L1F_s0"]["PASS"] is False and C["U2_s0"]["PASS"] is True
    b = tmp_path / "b2"; pd, pjp, idp, pj = plant_build(b)
    p = torch.load(pd / "PROBE180_L1_RH_s0.pt", weights_only=False); p["meta"]["level"] = 2; torch.save(p, pd / "PROBE180_L1_RH_s0.pt"); refresh(pd, pjp, pj)
    assert A.build_controls(str(pd), str(pjp), str(idp))[0]["L1F_s0"]["probe_meta_level_1"] is False
    b = tmp_path / "b3"; pd, pjp, idp, pj = plant_build(b)
    p = torch.load(pd / "PROBE180_U2_RH_s0.pt", weights_only=False); p["meta"]["base_sha256"] = "1" * 64; torch.save(p, pd / "PROBE180_U2_RH_s0.pt"); refresh(pd, pjp, pj)
    assert A.build_controls(str(pd), str(pjp), str(idp))[0]["U2_s0"]["probe_meta_base_sha256_equals_RH_s0"] is False
    b = tmp_path / "b4"; pd, pjp, idp, pj = plant_build(b)
    p = torch.load(pd / "PROBE180_L1_RH_s0.pt", weights_only=False); p["w"] = p["w"] * 1.5; torch.save(p, pd / "PROBE180_L1_RH_s0.pt"); refresh(pd, pjp, pj)
    assert A.build_controls(str(pd), str(pjp), str(idp))[0]["L1F_s0"]["probe_w_equals_raw_w_over_c_r1"] is False
    b = tmp_path / "b5"; pd, pjp, idp, pj = plant_build(b)
    p = torch.load(pd / "PROBE180_U2_RH_s0.pt", weights_only=False); p["w"] = p["w"] * 2.0; p["b"] = torch.tensor(1.0); torch.save(p, pd / "PROBE180_U2_RH_s0.pt"); refresh(pd, pjp, pj)
    C = A.build_controls(str(pd), str(pjp), str(idp))[0]["U2_s0"]; assert C["probe_norm_equals_build_record"] is False and C["probe_b_zero_and_form_u_response_direction"] is False
    b = tmp_path / "b6"; pd, pjp, idp, pj = plant_build(b); pj["w"]["U2_s0"] = "0.0001"; pj["w"]["L1F_s0"] = "0.0001"; refresh(pd, pjp, pj)
    C = A.build_controls(str(pd), str(pjp), str(idp))[0]; assert C["U2_s0"]["W_equals_stiffness_matched_W_C1P"] is False and C["L1F_s0"]["W_equals_0.0001_c_r1"] is False
    b = tmp_path / "b7"; pd, pjp, idp, pj = plant_build(b); (pd / "L1PROBE180_s0.json").write_text("{}")
    assert A.build_controls(str(pd), str(pjp), str(idp))[0]["L1F_s0"]["probes_json_source_sha_equals_file"] is False
    b = tmp_path / "b8"; pd, pjp, idp, pj = plant_build(b); idn = json.load(open(idp)); idn["shapes"]["M1"]["max_abs_diff"] = 1e-9; idp.write_text(json.dumps(idn))
    assert A.build_controls(str(pd), str(pjp), str(idp))[0]["L1F_s0"]["trainer_identity_at_default_level_max_abs_diff_zero"] is False


def plant_run(root, run, exp, **o):
    S = A.ARM[run]; d = root / f"A180_{run}"; d.mkdir(parents=True)
    lv = {"dagger_p": o.get("dagger", 0.0), "init_ckpt": {"sha256": o.get("init_sha", A.RH_SHA), "n_mismatch_after_load": o.get("mism", 0), "applied": True},
          "w_act_cons": o.get("w", exp["W"][run]), "act_cons_max": 1.5, "act_cons_probe_sha256": o.get("probe_sha", exp["files"][run])}
    ap = {"n_valid": o.get("n_valid", 20.0), "grad_abs_sum_elsewhere": o.get("elsewhere", 0.0), "control_all_invalid_term": o.get("inv_term", 0.0), "control_all_invalid_has_graph": False, "pass": o.get("ap_pass", True), "grad_norm_act_embed": o.get("emb", 2.0)}
    if S["level"] == 1:
        lv["act_cons_level"] = o.get("lvkey", 1); ap["grad_norm_predictor_L1"] = o.get("pred", 5.0)
        if o.get("l2key"): ap["grad_norm_macro_L2"] = 1.0
        built = {"level": o.get("blevel", 1), "l1_k": 10, "probe_level": 1, "reads": [[6, 1.2], [10, 2.0]]}
    else:
        ap.update({"grad_norm_predictor_L2": o.get("pred", 5.0), "grad_norm_macro_L2": o.get("macro", 3.0)})
        if o.get("l1key"): ap["grad_norm_predictor_L1"] = 1.0
        if o.get("lvkey"): lv["act_cons_level"] = 2
        built = {"level": o.get("blevel", 2), "l2_k": 5}
    sc = {"declared_vs_built": o.get("dvb", "PASS"), "live": {"pass": True, "terms": {"ade": 1.9, "total": o.get("total", 19.0)}, "missing_terms": [], "unexpected_terms": []}, "levers": lv, "act_cons_probe": ap, "act_cons": built}
    (d / "selfcheck.json").write_text(json.dumps(sc))
    if not o.get("no_pass"): (d / "PASS.json").write_text(json.dumps({"run": run, "PASS": o.get("pass", True), "argv_sha256": "a" * 64, "probe_sha256": o.get("probe_sha", exp["files"][run])}))
    (d / "RUN_RECORD.json").write_text(json.dumps({"run": run, "argv_sha256": o.get("argv_sha", "a" * 64), "ckpt_sha256": "c" * 64}))
    rows = [{"step": 50}, {"step": 100}]
    if o.get("act_rows", True):
        for r in rows: r.update({"act_cons": 0.5, "act_cons_n": 30.0})
    (d / "train_log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


EXP = {"files": {"L1F_s0": "94bbdc6d" + "1" * 56, "U2_s0": "03c9abe3" + "2" * 56}, "W": {"L1F_s0": 2.45e-05, "U2_s0": 0.000166717}}


def plant_all(root, **over):
    for r in A.RUNLIST: plant_run(root, r, EXP, **over.get(r, {}))


def test_run_controls_pass_and_each_regression_fails(tmp_path):
    ok = tmp_path / "ok"; ok.mkdir(); plant_all(ok)
    C = A.run_controls(str(ok), EXP); assert all(e["PASS"] for e in C.values()) and len(C) == 2, C
    cases = (("L1F_s0", {"probe_sha": "0" * 64}, "probe_sha_declared"), ("L1F_s0", {"w": 0.0001}, "w_act_cons_equals_PROBES_ADD180"), ("U2_s0", {"w": 0.0001}, "w_act_cons_equals_PROBES_ADD180"),
             ("U2_s0", {"probe_sha": "04c9abe3" + "2" * 56}, "probe_sha_declared"), ("L1F_s0", {"dagger": 0.1}, "dagger_p_zero"), ("U2_s0", {"act_rows": False}, "logs_act_cons_finite"),
             ("L1F_s0", {"init_sha": "1" * 64}, "init_step0_equals_RH"), ("U2_s0", {"mism": 3}, "init_step0_equals_RH"), ("L1F_s0", {"n_valid": 0.0}, "selfcheck_n_valid_positive"),
             ("L1F_s0", {"pred": 0.0}, "grad_norms_positive_L1_predictor_actembed"), ("L1F_s0", {"emb": 0.0}, "grad_norms_positive_L1_predictor_actembed"), ("U2_s0", {"macro": 0.0}, "grad_norms_positive_L2_predictor_macro_actembed"),
             ("L1F_s0", {"l2key": True}, "no_level2_reach_key"), ("U2_s0", {"l1key": True}, "no_level1_reach_key"), ("L1F_s0", {"blevel": 2}, "built_record_level1_k10_probe_level1_reads"),
             ("U2_s0", {"blevel": 1}, "built_record_level2_k5"), ("L1F_s0", {"lvkey": 2}, "levers_act_cons_level_1"), ("U2_s0", {"lvkey": True}, "no_levers_act_cons_level_key"),
             ("L1F_s0", {"elsewhere": 1e-9}, "grad_abs_sum_elsewhere_exactly_zero"), ("U2_s0", {"inv_term": 0.1}, "all_invalid_control_exactly_zero_no_graph"), ("U2_s0", {"ap_pass": False}, "act_cons_probe_pass"),
             ("L1F_s0", {"dvb": "FAIL"}, "selfcheck_declared_vs_built_PASS"), ("U2_s0", {"pass": False}, "PASS_json_pass"), ("L1F_s0", {"argv_sha": "b" * 64}, "run_record_argv_equals_PASS"),
             ("U2_s0", {"total": float("inf")}, "glive_terms_finite"))
    for i, (run, over, key) in enumerate(cases):
        bad = tmp_path / f"bad{i}"; bad.mkdir(); plant_all(bad, **{run: over})
        C = A.run_controls(str(bad), EXP); assert C[run]["PASS"] is False and C[run][key] is False, (run, key, C[run])
    part = tmp_path / "part"; part.mkdir(); plant_run(part, "L1F_s0", EXP)
    assert A.run_controls(str(part), EXP)["U2_s0"]["present"] is False
    miss = tmp_path / "miss"; miss.mkdir(); plant_all(miss, **{"L1F_s0": {"no_pass": True}}); assert A.run_controls(str(miss), EXP)["L1F_s0"]["present"] is False


def test_run_controls_on_the_real_pulled_runs():
    _, exp = A.build_controls()
    C = A.run_controls(A.RUNS, exp)
    assert all(e["present"] and e["PASS"] for e in C.values()), C


def planted_reader(out):
    for r in A.RUNLIST:
        lab = "A180_" + r; P = A.SEED(lab)
        (out / "anticopy_r1" / lab).mkdir(parents=True); (out / "anticopy_r1" / lab / "R1_RESULT.json").write_text(json.dumps({"pass": True}))
        (out / "anticopy" / lab / "imag").mkdir(parents=True); (out / "anticopy" / lab / "imag" / f"RESULT_IMAG_s{P}.json").write_text(json.dumps(imag_of()))


def test_reader_controls_and_regressions(tmp_path, monkeypatch):
    out = tmp_path / "rd"; planted_reader(out)
    ref = imag_of(); ref["seconds"] = 1.0
    (out / "anticopy" / "r3" / "imag").mkdir(parents=True); r3 = copy.deepcopy(ref); r3["seconds"] = 9.0; r3["A4"][K2]["slope"] *= (1 + 1e-13)
    (out / "anticopy" / "r3" / "imag" / "RESULT_IMAG_s9008.json").write_text(json.dumps(r3))
    refp = tmp_path / "ref.json"; refp.write_text(json.dumps(ref)); monkeypatch.setattr(A, "ADD155", str(refp))
    R = A.reader_controls(str(out))
    assert all(R["r1_copylast_exact_zero_per_arm"].values()) and all(R["r2_c9_zero_offset_all_zero_per_arm"].values()) and R["r3_RH_s0_reread_vs_ADD155"]["pass"] is True
    r3["A4"][K2]["slope"] *= 1.001
    (out / "anticopy" / "r3" / "imag" / "RESULT_IMAG_s9008.json").write_text(json.dumps(r3)); assert A.reader_controls(str(out))["r3_RH_s0_reread_vs_ADD155"]["pass"] is False
    (out / "anticopy_r1" / "A180_U2_s0" / "R1_RESULT.json").write_text(json.dumps({"pass": False})); assert A.reader_controls(str(out))["r1_copylast_exact_zero_per_arm"]["U2_s0"] is False
    bad = imag_of(); bad["controls"]["c9_zero_offset_maxabs"]["L1|k10"] = 0.01
    (out / "anticopy" / "A180_L1F_s0" / "imag" / f"RESULT_IMAG_s{A.SEED('A180_L1F_s0')}.json").write_text(json.dumps(bad)); assert A.reader_controls(str(out))["r2_c9_zero_offset_all_zero_per_arm"]["L1F_s0"] is False


def test_arm_controls_three_valued_and_per_arm():
    bc = {a: {"PASS": True} for a in A.RUNLIST}; rc = {a: {"present": True, "PASS": True} for a in A.RUNLIST}
    rd = {"r1_copylast_exact_zero_per_arm": {a: True for a in A.RUNLIST}, "r2_c9_zero_offset_all_zero_per_arm": {a: True for a in A.RUNLIST}, "r3_RH_s0_reread_vs_ADD155": {"pass": True}}
    cc = {"L1": {"pass": True}, "L2": {"pass": True}, "PASS": True}; fc = {1: {"pass": True}, 2: {"pass": True}}; nc = {"pass": True}
    f = lambda a, **kw: A.arm_controls_ok(a, kw.get("bc", bc), kw.get("rc", rc), kw.get("rd", rd), kw.get("cc", cc), kw.get("fc", fc), kw.get("nc", nc))
    assert f("L1F_s0") is True and f("U2_s0") is True
    c1 = {"L1": {"pass": False}, "L2": {"pass": True}}
    assert f("L1F_s0", cc=c1) is False and f("U2_s0", cc=c1) is True
    f2 = {1: {"pass": True}, 2: {"pass": False}}
    assert f("U2_s0", fc=f2) is False and f("L1F_s0", fc=f2) is True
    assert f("U2_s0", nc={"pass": False}) is False and f("L1F_s0", nc={"pass": False}) is True
    b2 = copy.deepcopy(bc); b2["U2_s0"]["PASS"] = False; assert f("U2_s0", bc=b2) is False and f("L1F_s0", bc=b2) is True
    r2 = copy.deepcopy(rc); r2["L1F_s0"] = {"present": False}; assert f("L1F_s0", rc=r2) is None
    rd2 = copy.deepcopy(rd); rd2["r3_RH_s0_reread_vs_ADD155"]["pass"] = False; assert f("L1F_s0", rd=rd2) is False and f("U2_s0", rd=rd2) is False


def test_main_end_to_end_on_planted_dirs(tmp_path, monkeypatch):
    out = tmp_path / "rd"; runs = tmp_path / "runs"; runs.mkdir(); reused = tmp_path / "r157"; a179 = tmp_path / "a179"
    ib = tmp_path / "bld"; pd, pjp, idp, pj = plant_build(ib)
    exp = {"files": dict(pj["probes"]), "W": {a: float(pj["w"][a]) for a in A.RUNLIST}}
    for r in A.RUNLIST: plant_run(runs, r, exp)
    imag = good_imag(); planted_reader(out)
    for r in A.RUNLIST: (out / "anticopy" / f"A180_{r}" / "imag" / f"RESULT_IMAG_s{A.SEED('A180_' + r)}.json").write_text(json.dumps(imag[r]))
    d = reused / "anticopy" / "A157_C0R0_s0" / "imag"; d.mkdir(parents=True); (d / "RESULT_IMAG_s9019.json").write_text(json.dumps(imag["C0R0_s0"]))
    d = reused / "anticopy" / "A157_C0R0b_s0" / "imag"; d.mkdir(parents=True)
    (d / "RESULT_IMAG_s9027.json").write_text(json.dumps(imag_of(l1=-0.49 - FLOORS[1], l2=-0.966 - FLOORS[2])))
    (reused / "RESULT_A157.json").write_text(json.dumps({"floor": {A.FLOOR_KEY[1]: FLOORS[1], A.FLOOR_KEY[2]: FLOORS[2]}}))
    monkeypatch.setattr(A, "FLOOR_CARD", {1: round(FLOORS[1], 3), 2: round(FLOORS[2], 3)})
    (a179 / "anticopy/A179_NEG3_s0/imag").mkdir(parents=True); (a179 / "anticopy/A179_NEG3_s0/imag/RESULT_IMAG_s9030.json").write_text(json.dumps(imag_of(l2=NEG3["neg3"])))
    (a179 / "RESULT_A179.json").write_text(json.dumps({"bar5": {"NEG3_s0_slope": NEG3["neg3"], "C0R0_s0_slope": NEG3["c0r0"]}, "reader_ceilings_c_star_lead_gap_L2_k5": {"A157_C0R0_s0": 0.1687}}))
    l1art = tmp_path / "l1.json"; l1art.write_text(json.dumps({"lead_gap": {"reader_ceiling_slope": 0.1518}}))
    for lab, lv, c in (("A180_L1F_s0", 1, 0.152), ("A180_U2_s0", 2, 0.169), ("A157_C0R0_s0", 1, 0.1518), ("A157_C0R0_s0", 2, 0.1687)):
        cd = out / "ceiling" / lab; cd.mkdir(parents=True, exist_ok=True); (cd / f"READER_CEILING_L{lv}.json").write_text(json.dumps({"lead_gap": {"reader_ceiling_slope": c}}))
    ref = imag_of(); (out / "anticopy" / "r3" / "imag").mkdir(parents=True, exist_ok=True); (out / "anticopy" / "r3" / "imag" / "RESULT_IMAG_s9008.json").write_text(json.dumps(ref))
    refp = tmp_path / "ref.json"; refp.write_text(json.dumps(ref)); (out / "fam" / "read" / "acfam_a180").mkdir(parents=True)
    (out / "fam" / "read" / "acfam_a180" / "READ_ACFAM.json").write_text(json.dumps(fam_of()))
    for k, v in (("ADD155", str(refp)), ("OUT", str(out)), ("RUNS", str(runs)), ("REUSED", str(reused)), ("A179", str(a179)), ("PROBE_DIR", str(pd)), ("PROBES_JSON", str(pjp)), ("IDENTITY", str(idp)), ("CEIL_ART_L1", str(l1art))): monkeypatch.setattr(A, k, v)
    monkeypatch.setattr(A, "CEIL_CARD", {1: 0.152, 2: 0.169})
    assert A.main() == 0
    res = json.load(open(out / "RESULT_A180.json"))
    assert res["names"] == {"L1F_s0": "ACTCONS-L1-PASS-PENDING-NEG-NOREG", "U2_s0": "ACTCONS-U2-PASS"}, res["controls"]["ALL_PASS_per_arm"]
    assert (out / "VERDICT_A180.md").exists()
    import torch
    p = torch.load(pd / "PROBE180_U2_RH_s0.pt", weights_only=False); p["b"] = torch.tensor(1.0); torch.save(p, pd / "PROBE180_U2_RH_s0.pt")
    assert A.main() == 0
    r2 = json.load(open(out / "RESULT_A180.json"))
    assert r2["names"]["U2_s0"] == "ACTCONS-U2-INVALID" and r2["names"]["L1F_s0"] == "ACTCONS-L1-PASS-PENDING-NEG-NOREG"


def test_family_reader_tables_and_empty_pull(tmp_path):
    F = load(R2 + "/read_acfam_a180.py", "rfam180")
    assert F.LEVER_PAIRS == {"L1F-C0R0": ("L1F", "C0R0"), "U2-C0R0": ("U2", "C0R0")} and F.BASE0_PAIRS == {"FLOOR C0R0b-C0R0": ("C0R0b", "C0R0")}
    assert F.SEEDS_ALL == {"C0R0": (0,), "L1F": (0,), "U2": (0,), "C0R0b": (0,)} and F.MODULE_SHA == "0a4408b1f6abbc9ca635568ae2a0ac258d3ade8a12b9957eaae7a66567c08c73" and F.B_BOOT == 2000
    with pytest.raises(SystemExit): F.load_module(NA + "/test_assemble_a180.py")
    out = tmp_path / "o"; pull = tmp_path / "p"; pull.mkdir()
    r = subprocess.run([PY, "-I", "-B", R2 + "/read_acfam_a180.py", "--pull", str(pull), "--out", str(out)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-500:]
    j = json.load(open(out / "READ_ACFAM.json"))
    assert set(j["bar3"]["ADD180"]["PASS_or_FAIL"]) == {"L1F-C0R0", "U2-C0R0"} and all(v == "INCOMPLETE" for v in j["bar3"]["ADD180"]["PASS_or_FAIL"].values())
    assert all(j["families"][f][p]["status"] == "NOT-READ" for f in j["families"] for p in ("L1F-C0R0", "U2-C0R0"))
    n = A.decide(good_imag(), CSTAR, j, {"L1F_s0": True, "U2_s0": True}, FLOORS, NEG3)["names"]
    assert n["L1F_s0"].startswith("PENDING") and n["U2_s0"].startswith("PENDING")


def test_queue_dry_run_lists_two_runs(tmp_path):
    env = dict(os.environ, ACFAM_KIT=V + "/rhacc10k/kit", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([PY, "-I", "-B", B2F + "/box2_a180_queue.py", "--dry", "--root", str(tmp_path)], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    arms = re.findall(r"^RUN \d+ (\S+) ckpt (\S+)", r.stdout, flags=re.M)
    assert {a: c for a, c in arms} == {"AC_L1F_s0": "ACX_L1F_s0", "AC_U2_s0": "ACX_U2_s0"} and "2 runs listed" in r.stdout


def test_sha_table_matches_run_records_and_is_content_checked():
    S = json.load(open(B2F + "/A180_SHA.json"))
    assert sorted(S) == ["ACX_L1F_s0", "ACX_U2_s0"] and S["ACX_L1F_s0"].startswith("815cf986") and S["ACX_U2_s0"].startswith("97ecbd56")
    for r in A.RUNLIST: assert S["ACX_" + r] == json.load(open(f"C:/Users/Admin/v8proof_runs/A180_{r}/RUN_RECORD.json"))["ckpt_sha256"]
    p = subprocess.run([PY, "-I", "-B", B2F + "/mk_a180_sha.py"], capture_output=True, text=True, timeout=600); assert p.stdout.strip() == "OK 2"


def test_cmd_files_pass_byte_check_and_a_corrupted_one_goes_red():
    chk = load(B2F + "/check_cmd.py", "chk")
    q = open(B2F + "/a180_q.cmd", "rb").read(); lit = r"D:\tanitad\rhacc10k\kit\box2_a180_queue.py"
    assert chk.check(q, [lit]) is None
    assert chk.check(open(B2F + "/run_drive_a180.cmd", "rb").read(), [r"F:\TanitAD-scratch\v8proof\anticopy\b2fam\drive_a180.out"]) is None
    assert chk.check(open(NA + "/run_reads_a180.cmd", "rb").read(), [r"F:\TanitAD-scratch\v8proof\anticopy\read2\ac_reads_driver_a180.py", r"v8proof_reads_a180\driver_a180.out"]) is None
    assert chk.check(q.replace(b"\\tanitad", b"\tanitad"), [lit]) is not None
    assert chk.check(q.replace(b"\r\n", b"\n"), [lit]) is not None


GIT_BASH = "C:/Program Files/Git/bin/bash.exe"
NEWFILES = [R2 + "/assemble_a180.py", R2 + "/ac_reads_driver_a180.py", R2 + "/read_acfam_a180.py", R2 + "/a180_cfg_export.py", V + "/anticopy/b2/read/wua_a180.py",
            B2F + "/box2_a180_queue.py", B2F + "/mk_a180_sha.py", B2F + "/drive_a180.sh", B2F + "/a180_q.cmd", B2F + "/run_drive_a180.cmd", B2F + "/A180_SHA.json",
            NA + "/run_a180_reads.sh", NA + "/run_reads_a180.cmd", NA + "/watch_a180_reads.sh", NA + "/run_assemble_a180.sh", NA + "/test_assemble_a180.py"]


def test_shell_scripts_parse_and_python_compiles():
    for f in NEWFILES:
        if f.endswith(".sh"):
            r = subprocess.run([GIT_BASH, "-n", f], capture_output=True, text=True, timeout=60); assert r.returncode == 0, (f, r.stderr)
        if f.endswith(".py"): compile(open(f, encoding="utf-8").read(), f, "exec")


def test_launch_scripts_gate_and_markers():
    t = open(NA + "/run_a180_reads.sh", encoding="utf-8").read()
    assert "grep -aq PULL_BANK_DONE" in t and "pull_a180b.log" in t and "REFUSED" in t and "a180_reads.pids" in t and "0x08000200" in t and "run_reads_a180.cmd" in t and "run_drive_a180.cmd" in t and "exit 6" in t and "a179" not in t.lower()
    w = open(NA + "/watch_a180_reads.sh", encoding="utf-8").read()
    assert "A180READS_STOP" in w and "A180READS_DEAD" in w and "A180READS_ALLDONE" in w and "A180_READS_DONE.txt" in w and "ZZA180-DONE" in w and "a179" not in w.lower()
    a = open(NA + "/run_assemble_a180.sh", encoding="utf-8").read()
    assert "read_acfam_a180.py" in a and "assemble_a180.py" in a and "AC_C0R0b_s0" in a and "AC_C0R0_s0" in a and "AC_C0R0_s1" not in a and "verify_pull.py" in a and "a179" not in a.lower()
    d = open(B2F + "/drive_a180.sh", encoding="utf-8").read()
    assert 'RUNS="L1F_s0 U2_s0"' in d and "BOX2_BUSY.txt" in d and "2 runs listed" in d and "ZZA180-DONE" in d and "chain_rhacc.sh a180_q" in d and "a179" not in d.lower()


def test_banned_words_and_addresses_absent_in_every_new_file():
    banned = ["vo" + "id", "super" + "seded", "retr" + "acted", "for" + "merly", "corr" + "ection", "with" + "drawn", "no lon" + "ger", "closed " + "loop"]
    ip = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
    for f in NEWFILES:
        t = open(f, encoding="utf-8", errors="replace").read().lower()
        for w in banned: assert w not in t, (f, w)
        assert not ip.search(t), f
        assert not re.search(r"hf_[a-z0-9]{20,}", t), f
