"""test_assemble_a181.py -- tests of the ADD181 read stack: assemble_a181.py (card sections 5 and 6: bars 1-5 for U2M77_s0 and U2D3_s0, every name and suffix, every committed consequence, the dose curve, the W-ratio control 2.31, build / trainer / reader / ceiling
controls with regression arms), pseudo seeds 9036 / 9037, driver and family-reader tables, the box-2 queue dry-run, .cmd byte checks, scripts, banned words.
Run whole: C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -m pytest -q -p no:cacheprovider --basetemp F:/TanitAD-scratch/v8proof/next_arms/a181_build_tmp/bt F:/TanitAD-scratch/v8proof/next_arms/test_assemble_a181.py"""
import copy, importlib.util, json, os, re, shutil, subprocess, sys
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


A = load(R2 + "/assemble_a181.py", "assemble_a181")
K2, G1, G2, K1 = A.K2, A.K3_L1, A.K3_L2, A.B.K_A4_L1
M77, D3 = "U2M77_s0", "U2D3_s0"
NAME = A.PREFIX


def cell4(slope, lo=None, hi=None):
    return {"slope": slope, "ci": [slope - 0.05 if lo is None else lo, slope + 0.05 if hi is None else hi]}


def cell3(skill, lo=0.5, hi=1.5, r2=0.6):
    return {"skill": skill, "oracle_r2": r2, "ci": [lo, hi], "mse_imag": 1.0, "mse_copy": 2.0}


def imag_of(l1=-0.5, l2=-0.95, gap_ci=(0.5, 1.5), speed_ci=(0.5, 1.5), lo2=None):
    a3 = {}
    for lvl, k in (("L1", 5), ("L1", 10), ("L2", 5), ("L2", 15), ("L3", 5)):
        a3[f"{lvl}|k{k}|lead_gap"] = cell3(0.4, *gap_ci)
        a3[f"{lvl}|k{k}|speed"] = cell3(0.3, *speed_ci)
    a4 = {K1: cell4(l1), K2: cell4(l2, lo=lo2), "L3|k3|lon|lead_gap": cell4(0.0, -0.3, 0.3)}
    return {"A3": a3, "A4": a4, "controls": {"c9_zero_offset_maxabs": {"L1|k10": 0.0, "L2|k5": 0.0, "L3|k3": 0.0}}}


FLOORS = {2: 0.25688}
CSTAR = {M77: 0.168, D3: 0.168, "U2_s0": 0.168, "C0R0_s0": 0.169}
NEG3 = {"neg3": -1.305, "c0r0": -0.966}
C0 = -0.966


def imags(s77=0.17, s3=0.17, su2=0.508, **kw):
    """slopes of the two arms (and the reused U2_s0); an arm slope s gets a tight interval around it"""
    return {"C0R0_s0": imag_of(l2=C0), M77: imag_of(l2=s77, **kw), D3: imag_of(l2=s3), "U2_s0": imag_of(l2=su2)}


def fam_of(m77="PASS", d3="PASS"):
    f = lambda s: {"bar3": s, "separated_worse_cells": ["LATERAL:heading"] if s == "FAIL" else []}
    return {"bar3": {"ADD181": {"pairs": {"U2M77-C0R0": f(m77), "U2D3-C0R0": f(d3)}}}}


OWN_ON = {M77: {"on_target": True}, D3: {"on_target": True}}


def D(imag=None, ceil=None, fam="ok", ok=None, floors=None, neg3="d", own="d"):
    return A.decide(imags() if imag is None else imag, dict(CSTAR) if ceil is None else ceil, fam_of() if fam == "ok" else fam, {M77: True, D3: True} if ok is None else ok,
                    dict(FLOORS) if floors is None else floors, dict(NEG3) if neg3 == "d" else neg3, dict(OWN_ON) if own == "d" else own)


def ids(r): return [c["id"] for c in r["consequences"]]


# ---------------------------------------------------------------- names and suffixes
def test_pass_name_both_arms():
    r = D()
    assert r["names"] == {M77: NAME + "PASS", D3: NAME + "PASS"}, r["bars"]


def test_each_base_name_in_card_order():
    assert D(ok={M77: False, D3: True})["names"][M77] == NAME + "INVALID" and D(ok={M77: False, D3: True})["names"][D3] == NAME + "PASS"
    assert D(neg3={"neg3": -1.0, "c0r0": -0.966})["names"][M77] == NAME + "INVALID"                       # bar 5 fails -> INVALID
    r = D(fam=fam_of("FAIL", "PASS")); assert r["names"][M77] == NAME + "FAIL-COST" and r["names"][D3] == NAME + "PASS"
    bad = imags(); bad[M77] = imag_of(l2=0.17, gap_ci=(-2.0, -0.5))                                       # WORSE-THAN-COPY on lead_gap / speed cells
    r = D(imag=bad); assert r["names"][M77] == NAME + "FAIL-LEVEL" and r["bars"][M77]["bar2"]["worse_than_copy_cells"]
    r = D(imag=imags(s77=0.40)); assert r["names"][M77] == NAME + "FAIL-RESPONSE-OVER"                       # ratio 2.38 > 1.5
    r = D(imag=imags(s77=0.02)); assert r["names"][M77] == NAME + "FAIL-RESPONSE"                            # s / c* 0.12 < 0.5, lower bound not above 0 not needed: ratio out of band
    # first failing wins: cost and response both fail -> FAIL-COST; invalid and cost -> INVALID
    r = D(imag=imags(s77=0.40), fam=fam_of("FAIL", "PASS")); assert r["names"][M77].startswith(NAME + "FAIL-COST")
    r = D(imag=imags(s77=0.40), fam=fam_of("FAIL", "PASS"), ok={M77: False, D3: True}); assert r["names"][M77] == NAME + "INVALID"


def test_wrong_sign_and_over_suffixes():
    r = D(imag=imags(s77=-0.30)); assert r["names"][M77] == NAME + "FAIL-RESPONSE-WRONG-SIGN" and r["bars"][M77]["flags_beside"]["wrong_sign"] is True
    r = D(imag=imags(s77=-0.30), fam=fam_of("FAIL", "PASS")); assert r["names"][M77] == NAME + "FAIL-COST-WRONG-SIGN"          # suffix on every non-INVALID FAIL name
    r = D(imag=imags(s77=0.40), fam=fam_of("FAIL", "PASS")); assert r["names"][M77] == NAME + "FAIL-COST-OVER" and r["bars"][M77]["flags_beside"]["over_1p5"] is True
    r = D(imag=imags(s77=0.40), ok={M77: False, D3: True}); assert r["names"][M77] == NAME + "INVALID"                       # no suffix on INVALID
    r = D(imag=imags(s77=0.252)); assert r["names"][M77] == NAME + "FAIL-RESPONSE-OVER" or r["names"][M77] == NAME + "PASS"      # ratio 1.5 edge: not over when equal
    assert D(imag=imags(s77=0.252))["bars"][M77]["flags_beside"]["over_1p5"] is (0.252 / 0.168 > 1.5)


def test_bar4_floor_and_bar1_band_edges():
    r = D(imag=imags(s77=0.088)); assert r["bars"][M77]["bar1"]["ratio_in_band"] is True and r["bars"][M77]["bar4"]["pass"] is True      # diff 1.054 > 0.257
    r = D(imag=imags(s77=0.083)); assert r["bars"][M77]["bar1"]["ratio_in_band"] is False and r["names"][M77].startswith(NAME + "FAIL-RESPONSE")
    r = D(floors={2: 2.0}); assert r["bars"][M77]["bar4"]["pass"] is False and r["names"][M77] == NAME + "FAIL-RESPONSE"


def test_pending_never_a_name():
    r = D(fam=None); assert r["names"][M77].startswith("PENDING") and r["consequences"][0]["id"] == "UNDECIDED"
    r = D(ceil={M77: None, D3: 0.168, "U2_s0": 0.168}); assert r["names"][M77].startswith("PENDING") and r["names"][D3] == NAME + "PASS"
    r = D(ok={M77: None, D3: True}); assert r["names"][M77].startswith("PENDING (undecided checks: INVALID")
    r = D(ok={M77: None, D3: True}, fam=fam_of("FAIL", "PASS")); assert "first failing so far: " + NAME + "FAIL-COST" in r["names"][M77]        # an earlier pending check blocks a later name
    assert D(imag={"C0R0_s0": imag_of(l2=C0), M77: None, D3: None})["names"][M77].startswith("PENDING")


# ---------------------------------------------------------------- dose curve and consequences
def test_dose_curve_output():
    r = D(imag=imags(s77=0.20, s3=0.10, su2=0.508))
    pts = r["dose_curve"]
    assert [p["W"] for p in pts] == [0.0, 5.55723e-05, 1.28372e-04, 1.66717e-04] and [p["arm"] for p in pts] == ["C0R0_s0", D3, M77, "U2_s0"]
    assert [p["slope"] for p in pts] == [C0, 0.10, 0.20, 0.508] and all(len(p["ci"]) == 2 for p in pts)
    assert pts[1]["in_band_0.084_0.252"] is True and pts[3]["in_band_0.084_0.252"] is False and pts[3]["source"].startswith("ADD180")
    assert abs(pts[2]["ratio_s_over_cstar"] - 0.20 / 0.168) < 1e-12


def test_consequence_one_pass():
    r = D(imag=imags(s77=0.17, s3=0.02), fam=fam_of("PASS", "PASS"))       # D3 fails response (ratio 0.12), M77 passes
    assert r["names"][M77] == NAME + "PASS" and r["names"][D3].startswith(NAME + "FAIL-RESPONSE")
    c = r["consequences"][0]; assert c["id"] == "ONE-PASS" and c["carry"] == M77 and c["W"] == 1.28372e-04 and "RH_s1 and RH_s2" in c["text"]
    r = D(imag=imags(s77=0.02, s3=0.17)); assert r["consequences"][0]["id"] == "ONE-PASS" and r["consequences"][0]["carry"] == D3


def test_consequence_both_pass_carries_lower_W():
    c = D()["consequences"][0]; assert c["id"] == "BOTH-PASS" and c["carry"] == D3 and c["W"] == 5.55723e-05 and ids(D()) == ["BOTH-PASS"]


def test_consequence_bracket_and_interpolation():
    # no PASS: D3 below the band (0.05), M77 above (0.40, ratio 2.4), U2_s0 above (0.508): the pair (D3, M77) crosses c* = 0.168
    r = D(imag=imags(s77=0.40, s3=0.05))
    c = [x for x in r["consequences"] if x["id"] == "BRACKET-INTERPOLATE"]; assert c, r["consequences"]
    c = c[0]; ip = c["interpolations"][0]
    assert ip["pair"] == [D3, M77] and abs(ip["c_star_target"] - 0.168) < 1e-12
    want = 5.55723e-05 + (0.168 - 0.05) * (1.28372e-04 - 5.55723e-05) / (0.40 - 0.05)
    assert abs(ip["W_interpolated"] - want) < 1e-15 and c["next_W"] == ip["W_interpolated"] and c["below_0.084"] == [D3] and "U2_s0" in c["above_0.252"]
    # bracket through ADD180's U2 alone: D3 and M77 below the band, U2_s0 above -> the pair (M77, U2_s0)
    r = D(imag=imags(s77=0.05, s3=0.02)); c = [x for x in r["consequences"] if x["id"] == "BRACKET-INTERPOLATE"][0]
    assert c["interpolations"][0]["pair"] == [M77, "U2_s0"] and 1.28372e-04 < c["next_W"] < 1.66717e-04
    # all three above the band: no bracket
    assert "BRACKET-INTERPOLATE" not in ids(D(imag=imags(s77=0.40, s3=0.30)))
    # non-monotone bracket with no crossing pair is stated, never invented
    ip = A.interpolate([{"arm": "a", "W": 1.0, "slope": 0.5, "c_star": 0.1}, {"arm": "b", "W": 2.0, "slope": 0.6, "c_star": 0.1}]); assert ip == []


def test_consequence_in_band_fails_bar2_vector_target():
    bad = imags(s77=0.17); bad[M77] = imag_of(l2=0.17, speed_ci=(-2.0, -0.5))
    r = D(imag=bad, fam=fam_of("PASS", "PASS"))
    assert r["names"][M77] == NAME + "FAIL-LEVEL" and "IN-BAND-FAILS-BAR2" in ids(r)
    c = [x for x in r["consequences"] if x["id"] == "IN-BAND-FAILS-BAR2"][0]; assert c["arm"] == M77 and "vector" in c["text"]
    # out of band (ratio 2.4) with the same level failure does not fire it
    bad2 = imags(s77=0.40); bad2[M77] = imag_of(l2=0.40, speed_ci=(-2.0, -0.5)); assert "IN-BAND-FAILS-BAR2" not in ids(D(imag=bad2, fam=fam_of("PASS", "PASS")))


def test_consequence_both_fail_response_low_with_own_probe():
    r = D(imag=imags(s77=0.03, s3=0.02))
    assert r["names"][M77].startswith(NAME + "FAIL-RESPONSE") and r["names"][D3].startswith(NAME + "FAIL-RESPONSE")
    assert "BOTH-FAIL-RESPONSE-LOW-OWN-ON-TARGET" in ids(r)
    r = D(imag=imags(s77=0.03, s3=0.02), own={M77: {"on_target": True}, D3: {"on_target": False}})
    assert "BOTH-FAIL-RESPONSE-LOW-OWN-ON-TARGET" not in ids(r) and "BOTH-FAIL-RESPONSE-LOW-OWN-NOT-CONFIRMED" in ids(r)
    r = D(imag=imags(s77=0.03, s3=0.02), own=None); assert "BOTH-FAIL-RESPONSE-LOW-OWN-NOT-CONFIRMED" in ids(r)


def test_consequence_fail_cost_and_invalid_and_none():
    r = D(fam=fam_of("FAIL", "PASS")); fc = [x for x in r["consequences"] if x["id"] == "FAIL-COST"]
    assert fc and fc[0]["arm"] == M77 and fc[0]["separated_worse_cells"] == ["LATERAL:heading"] and "ONE-PASS" in ids(r) and "not promoted" in fc[0]["text"]
    r = D(ok={M77: False, D3: True}); assert ids(r) == ["INVALID"] and r["consequences"][0]["arms"] == [M77] and "no dose moves" in r["consequences"][0]["text"]
    r = D(neg3={"neg3": -1.0, "c0r0": -0.966}); assert ids(r) == ["INVALID"] and r["consequences"][0]["arms"] == [M77, D3]
    # every dose above the band on one side, no PASS: nothing committed matches, stated as such
    r = D(imag=imags(s77=0.40, s3=0.30)); assert ids(r) == ["NONE-COMMITTED"]


# ---------------------------------------------------------------- controls
def test_w_ratio_control(tmp_path):
    def plant(w77, w3):
        for r, w in ((M77, w77), (D3, w3)):
            d = tmp_path / f"A181_{r}"; d.mkdir(parents=True, exist_ok=True); (d / "selfcheck.json").write_text(json.dumps({"levers": {"w_act_cons": w}}))
    plant(1.28372e-04, 5.55723e-05); c = A.w_ratio_control(str(tmp_path)); assert c["pass"] is True and abs(c["ratio_U2M77_over_U2D3"] - 2.31) < 1e-4
    plant(5.55723e-05, 1.28372e-04); assert A.w_ratio_control(str(tmp_path))["pass"] is False                 # swapped argv
    plant(1.28372e-04, 5.5e-05); assert A.w_ratio_control(str(tmp_path))["pass"] is False
    plant(1.28372e-04 * (1 + 1.5e-4), 5.55723e-05); assert A.w_ratio_control(str(tmp_path))["pass"] is False  # just over the 1e-4 relative tolerance
    assert A.w_ratio_control(str(tmp_path / "none"))["pass"] is None
    # a failed ratio makes every arm INVALID through arm_controls_ok
    bc = {a: {"PASS": True} for a in A.RUNLIST}; rc = {a: {"present": True, "PASS": True} for a in A.RUNLIST}
    rd = {"r1_copylast_exact_zero_per_arm": {a: True for a in A.RUNLIST}, "r2_c9_zero_offset_all_zero_per_arm": {a: True for a in A.RUNLIST}, "r3_RH_s0_reread_vs_ADD155": {"pass": True}}
    f = lambda **kw: A.arm_controls_ok(M77, bc, rc, rd, kw.get("cc", {"pass": True}), {2: {"pass": True}}, {"pass": True}, kw.get("wr", {"pass": True}))
    assert f() is True and f(wr={"pass": False}) is False and f(wr={"pass": None}) is None and f(cc={"pass": False}) is False


def test_build_controls_real_files_pass_and_regressions(tmp_path):
    import torch
    C, exp = A.build_controls()
    assert C[M77]["PASS"] is True and C[D3]["PASS"] is True, C
    assert exp["W"] == {M77: 0.000128372, D3: 5.55723e-05} and all(v.startswith("03c9abe3") for v in exp["files"].values())
    pd = tmp_path / "probe"; pd.mkdir()
    for n in ("PROBE180_U2_RH_s0.pt", "U2PROBE180_s0.json"): shutil.copy(f"{A.PROBE_DIR}/{n}", pd / n)
    pj = json.load(open(A.PROBES_JSON)); pjp = tmp_path / "P.json"; pjp.write_text(json.dumps(pj))
    C, _ = A.build_controls(str(pd), str(pjp)); assert C[M77]["PASS"] and C[D3]["PASS"]
    p = torch.load(pd / "PROBE180_U2_RH_s0.pt", weights_only=False); p["b"] = torch.tensor(1.0); torch.save(p, pd / "PROBE180_U2_RH_s0.pt")
    C, _ = A.build_controls(str(pd), str(pjp)); assert C[M77]["probe_file_sha_equals_PROBES_ADD181"] is False and C[M77]["PASS"] is False
    pj2 = copy.deepcopy(pj); pj2["w"][M77] = "0.0001"; pjp.write_text(json.dumps(pj2)); shutil.copy(f"{A.PROBE_DIR}/PROBE180_U2_RH_s0.pt", pd / "PROBE180_U2_RH_s0.pt")
    C, _ = A.build_controls(str(pd), str(pjp)); assert C[M77]["probes_json_W_equals_card_section_2"] is False and C[M77]["probes_json_W_is_factor_times_parent"] is False and C[D3]["PASS"] is True
    pj3 = copy.deepcopy(pj); pj3["sources"]["PROBES_ADD180.json"] = "0" * 64; pjp.write_text(json.dumps(pj3))
    assert A.build_controls(str(pd), str(pjp))[0][D3]["probes_add180_source_sha_equals_file"] is False


EXP = {"files": {M77: "03c9abe3" + "2" * 56, D3: "03c9abe3" + "2" * 56}, "W": {M77: 0.000128372, D3: 5.55723e-05}}


def plant_run(root, run, exp, **o):
    d = root / f"A181_{run}"; d.mkdir(parents=True)
    lv = {"dagger_p": o.get("dagger", 0.0), "init_ckpt": {"sha256": o.get("init_sha", A.B.RH_SHA), "n_mismatch_after_load": o.get("mism", 0), "applied": True},
          "w_act_cons": o.get("w", exp["W"][run]), "act_cons_probe_sha256": o.get("probe_sha", exp["files"][run])}
    if o.get("lvkey"): lv["act_cons_level"] = o["lvkey"]
    ap = {"n_valid": o.get("n_valid", 20.0), "grad_abs_sum_elsewhere": o.get("elsewhere", 0.0), "control_all_invalid_term": o.get("inv_term", 0.0), "control_all_invalid_has_graph": False, "pass": o.get("ap_pass", True),
          "grad_norm_act_embed": 2.0, "grad_norm_predictor_L2": o.get("pred", 5.0), "grad_norm_macro_L2": 3.0}
    if o.get("l1key"): ap["grad_norm_predictor_L1"] = 1.0
    sc = {"declared_vs_built": o.get("dvb", "PASS"), "live": {"pass": True, "terms": {"ade": 1.9, "total": 19.0}, "missing_terms": [], "unexpected_terms": []}, "levers": lv, "act_cons_probe": ap, "act_cons": {"level": o.get("blevel", 2), "l2_k": 5}}
    (d / "selfcheck.json").write_text(json.dumps(sc))
    (d / "PASS.json").write_text(json.dumps({"run": run, "PASS": True, "argv_sha256": "a" * 64, "probe_sha256": o.get("probe_sha", exp["files"][run])}))
    (d / "RUN_RECORD.json").write_text(json.dumps({"run": run, "argv_sha256": "a" * 64, "ckpt_sha256": "c" * 64}))
    (d / "train_log.jsonl").write_text("\n".join(json.dumps({"step": s, "act_cons": 0.5, "act_cons_n": 30.0}) for s in (50, 100)) + "\n")


def test_run_controls_pass_and_regressions(tmp_path):
    ok = tmp_path / "ok"; ok.mkdir()
    for r in A.RUNLIST: plant_run(ok, r, EXP)
    C = A.run_controls(str(ok), EXP); assert all(e["PASS"] for e in C.values()) and len(C) == 2, C
    cases = ((M77, {"w": 5.55723e-05}, "w_act_cons_equals_section_2_W"), (D3, {"w": 1.28372e-04}, "w_act_cons_equals_section_2_W"), (M77, {"probe_sha": "04c9abe3" + "2" * 56}, "probe_sha_declared"),
             (D3, {"mism": 2}, "init_step0_equals_RH"), (D3, {"l1key": True}, "no_level1_reach_key"), (M77, {"blevel": 1}, "built_record_level2_k5"), (M77, {"lvkey": 1}, "levers_declare_level_2_or_default"),
             (D3, {"elsewhere": 1e-9}, "grad_abs_sum_elsewhere_exactly_zero"), (M77, {"inv_term": 0.1}, "all_invalid_control_exactly_zero_no_graph"), (D3, {"n_valid": 0.0}, "selfcheck_n_valid_positive"),
             (M77, {"dvb": "FAIL"}, "selfcheck_declared_vs_built_PASS"), (D3, {"dagger": 0.2}, "dagger_p_zero"))
    for i, (run, over, key) in enumerate(cases):
        bad = tmp_path / f"bad{i}"; bad.mkdir()
        for r in A.RUNLIST: plant_run(bad, r, EXP, **(over if r == run else {}))
        C = A.run_controls(str(bad), EXP); assert C[run]["PASS"] is False and C[run][key] is False, (run, key)
        other = D3 if run == M77 else M77; assert C[other]["PASS"] is True
    part = tmp_path / "part"; part.mkdir(); plant_run(part, M77, EXP); assert A.run_controls(str(part), EXP)[D3]["present"] is False


def test_ceiling_control_and_loaders(tmp_path):
    b = json.load(open("C:/Users/Admin/v8proof_reads_a179/RESULT_A179.json"))["reader_ceilings_c_star_lead_gap_L2_k5"]["A157_C0R0_s0"]
    assert A.ceiling_control({"C0R0_s0": b})["pass"] is True and A.ceiling_control({"C0R0_s0": b + 0.01})["pass"] is False and A.ceiling_control({"C0R0_s0": None})["pass"] is None
    assert A.ceiling_control({"C0R0_s0": b}, a179_dir=str(tmp_path))["pass"] is None
    # the reused U2_s0 files are really there and agree
    im = A.gather_imag(); assert im["C0R0_s0"] is not None and im["U2_s0"] is not None
    assert A.u2_source_check(im)["pass"] is True
    cs = A.load_ceilings(); assert cs["C0R0_s0"] is None or round(cs["C0R0_s0"], 3) == 0.169          # the new driver writes it later
    assert cs["U2_s0"] is not None and abs(cs["U2_s0"] - 0.1683) < 1e-3
    assert A.u2_source_check(dict(im, U2_s0=imag_of(l2=0.0)))["pass"] is False


def test_floors_and_neg3_real_sources():
    f, c = A.B.load_floors(A.REUSED); assert c[2]["pass"] is True and round(f[2], 3) == 0.257
    n, nc = A.B.load_neg3(A.A179, A.REUSED); assert nc["pass"] is True and n["neg3"] < n["c0r0"] - 0.257


def test_reader_controls(tmp_path, monkeypatch):
    out = tmp_path / "rd"
    for r in A.RUNLIST:
        lab = "A181_" + r; P = A.SEED(lab)
        (out / "anticopy_r1" / lab).mkdir(parents=True); (out / "anticopy_r1" / lab / "R1_RESULT.json").write_text(json.dumps({"pass": True}))
        (out / "anticopy" / lab / "imag").mkdir(parents=True); (out / "anticopy" / lab / "imag" / f"RESULT_IMAG_s{P}.json").write_text(json.dumps(imag_of()))
    ref = imag_of(); (out / "anticopy" / "r3" / "imag").mkdir(parents=True); (out / "anticopy" / "r3" / "imag" / "RESULT_IMAG_s9008.json").write_text(json.dumps(ref))
    refp = tmp_path / "ref.json"; refp.write_text(json.dumps(ref)); monkeypatch.setattr(A, "ADD155", str(refp))
    R = A.reader_controls(str(out)); assert all(R["r1_copylast_exact_zero_per_arm"].values()) and all(R["r2_c9_zero_offset_all_zero_per_arm"].values()) and R["r3_RH_s0_reread_vs_ADD155"]["pass"] is True
    (out / "anticopy_r1" / "A181_U2D3_s0" / "R1_RESULT.json").write_text(json.dumps({"pass": False})); assert A.reader_controls(str(out))["r1_copylast_exact_zero_per_arm"][D3] is False


def test_own_probe_and_family_beside(tmp_path):
    p = tmp_path / "o.json"
    ent = lambda s, lo, hi: {"own_probe_slope": s, "ci": [lo, hi]}
    p.write_text(json.dumps({"arms": {f"{M77}|U2": ent(1.04, 0.9, 1.2), f"{D3}|U2": ent(0.7, 0.55, 0.85), f"{M77}|g_b": ent(0.1, 0, 0.2), "U2_s0|U2": ent(1.038, 0.912, 1.156), "C0R0_s0|U2": ent(-5.7, -6, -5)}}))
    own, raw = A.own_probe_summary(str(p)); assert own[M77]["on_target"] is True and own[D3]["on_target"] is False and own["U2_s0"]["on_target"] is True and own[M77]["g_b_slope"] == 0.1
    assert A.own_probe_summary(str(tmp_path / "none.json"))[0] is None
    cell = lambda d, w, f: {"D": d, "interval": [d - 0.1, d + 0.1], "separated_worse": w, "floor_C0R0b_minus_C0R0": {"D": f, "interval": [f - 0.1, f + 0.1], "abs_D_below_floor": abs(d) <= abs(f)}}
    fam = {"pairs": {"U2M77-C0R0": {"cells": {"LATERAL:a": cell(0.3, True, 0.2), "LONGITUDINAL:b": cell(0.01, False, 0.05)}}, "U2D3-C0R0": {"cells": {}}},
           "floor": {"cells": {"LATERAL:a": {"separated_worse": True}, "LATERAL:c": {"separated_worse": False}}}}
    fb = A.family_beside(fam); assert fb[M77]["n_cells"] == 2 and len(fb[M77]["separated_worse"]) == 1 and fb[M77]["n_abs_D_within_floor_D"] == 1 and fb[M77]["floor_pair_separated_worse_cells"] == ["LATERAL:a"] and fb[D3]["n_cells"] == 0
    assert A.family_beside(None) == {M77: None, D3: None}


def test_main_end_to_end_on_planted_dirs(tmp_path, monkeypatch):
    import torch
    out = tmp_path / "rd"; runs = tmp_path / "runs"; runs.mkdir(); reused = tmp_path / "r157"; a179 = tmp_path / "a179"; a180 = tmp_path / "a180"
    pd = tmp_path / "probe"; pd.mkdir()
    for n in ("PROBE180_U2_RH_s0.pt", "U2PROBE180_s0.json"): shutil.copy(f"{A.PROBE_DIR}/{n}", pd / n)
    pj = json.load(open(A.PROBES_JSON)); pjp = tmp_path / "P.json"; pjp.write_text(json.dumps(pj))
    exp = {"files": dict(pj["probes"]), "W": {a: float(pj["w"][a]) for a in A.RUNLIST}}
    for r in A.RUNLIST: plant_run(runs, r, exp)
    im = imags()
    for r in A.RUNLIST:
        lab = "A181_" + r; P = A.SEED(lab)
        (out / "anticopy_r1" / lab).mkdir(parents=True); (out / "anticopy_r1" / lab / "R1_RESULT.json").write_text(json.dumps({"pass": True}))
        (out / "anticopy" / lab / "imag").mkdir(parents=True); (out / "anticopy" / lab / "imag" / f"RESULT_IMAG_s{P}.json").write_text(json.dumps(im[r]))
        cd = out / "ceiling" / lab; cd.mkdir(parents=True); (cd / "READER_CEILING_L2.json").write_text(json.dumps({"lead_gap": {"reader_ceiling_slope": 0.168}}))
    d = reused / "anticopy" / "A157_C0R0_s0" / "imag"; d.mkdir(parents=True); (d / "RESULT_IMAG_s9019.json").write_text(json.dumps(im["C0R0_s0"]))
    d = reused / "anticopy" / "A157_C0R0b_s0" / "imag"; d.mkdir(parents=True); (d / "RESULT_IMAG_s9027.json").write_text(json.dumps(imag_of(l1=-0.5 - 0.4222, l2=C0 - FLOORS[2])))
    (reused / "RESULT_A157.json").write_text(json.dumps({"floor": {A.B.FLOOR_KEY[1]: 0.4222, A.B.FLOOR_KEY[2]: FLOORS[2]}}))
    monkeypatch.setattr(A.B, "FLOOR_CARD", {1: 0.422, 2: round(FLOORS[2], 3)})
    (a179 / "anticopy/A179_NEG3_s0/imag").mkdir(parents=True); (a179 / "anticopy/A179_NEG3_s0/imag/RESULT_IMAG_s9030.json").write_text(json.dumps(imag_of(l2=NEG3["neg3"])))
    (a179 / "RESULT_A179.json").write_text(json.dumps({"bar5": {"NEG3_s0_slope": NEG3["neg3"], "C0R0_s0_slope": NEG3["c0r0"]}, "reader_ceilings_c_star_lead_gap_L2_k5": {"A157_C0R0_s0": 0.1687}}))
    s180 = A.SEED("A180_U2_s0"); (a180 / "anticopy/A180_U2_s0/imag").mkdir(parents=True); (a180 / "anticopy/A180_U2_s0/imag" / f"RESULT_IMAG_s{s180}.json").write_text(json.dumps(im["U2_s0"]))
    (a180 / "ceiling/A180_U2_s0").mkdir(parents=True); (a180 / "ceiling/A180_U2_s0/READER_CEILING_L2.json").write_text(json.dumps({"lead_gap": {"reader_ceiling_slope": 0.168}}))
    (a180 / "RESULT_A180.json").write_text(json.dumps({"bars": {"U2_s0": {"bar1": {"slope": im["U2_s0"]["A4"][K2]["slope"]}}}}))
    cd = out / "ceiling/A157_C0R0_s0"; cd.mkdir(parents=True); (cd / "READER_CEILING_L2.json").write_text(json.dumps({"lead_gap": {"reader_ceiling_slope": 0.1687}}))
    ref = imag_of(); (out / "anticopy/r3/imag").mkdir(parents=True); (out / "anticopy/r3/imag/RESULT_IMAG_s9008.json").write_text(json.dumps(ref))
    refp = tmp_path / "ref.json"; refp.write_text(json.dumps(ref)); (out / "fam/read/acfam_a181").mkdir(parents=True); (out / "fam/read/acfam_a181/READ_ACFAM.json").write_text(json.dumps(fam_of()))
    for k, v in (("ADD155", str(refp)), ("OUT", str(out)), ("RUNS", str(runs)), ("REUSED", str(reused)), ("A179", str(a179)), ("A180D", str(a180)), ("PROBE_DIR", str(pd)), ("PROBES_JSON", str(pjp))): monkeypatch.setattr(A, k, v)
    assert A.main() == 0
    res = json.load(open(out / "RESULT_A181.json"))
    assert res["names"] == {M77: NAME + "PASS", D3: NAME + "PASS"}, res["controls"]["ALL_PASS_per_arm"]
    assert [c["id"] for c in res["consequences"]] == ["BOTH-PASS"] and res["controls"]["W_ratio_2.31"]["pass"] is True and len(res["dose_curve"]) == 4
    v = (out / "VERDICT_A181.md").read_text(encoding="utf-8"); assert "Dose curve" in v and "BOTH-PASS" in v
    # swap the two built W values in the trainer selfchecks: both arms INVALID, no dose moves
    for r, w in ((M77, 5.55723e-05), (D3, 1.28372e-04)):
        sc = json.load(open(runs / f"A181_{r}/selfcheck.json")); sc["levers"]["w_act_cons"] = w; (runs / f"A181_{r}/selfcheck.json").write_text(json.dumps(sc))
    assert A.main() == 0
    r2 = json.load(open(out / "RESULT_A181.json")); assert r2["names"] == {M77: NAME + "INVALID", D3: NAME + "INVALID"} and [c["id"] for c in r2["consequences"]] == ["INVALID"]


# ---------------------------------------------------------------- stack tables
def test_pseudo_seeds_9036_9037():
    assert [A.SEED("A181_" + r) for r in A.RUNLIST] == [9036, 9037] and A.SEED("A180_U2_s0") == A.SEED("A181_U2M77_s0") - 1 and A.SEED("A179_C1P_s2") == 9033 and A.SEED("r3") == 9008
    drv = load(R2 + "/ac_reads_driver_a181.py", "drv181")
    assert drv.PSEUDO == A.PSEUDO and drv.ORDER == ["A181_U2M77_s0", "A181_U2D3_s0"] and drv.SEED("A181_U2D3_s0") == 9037 and drv.LEVEL == {M77: 2, D3: 2}
    pat = re.compile(r"\b(9036|9037)\b"); new = {"test_assemble_a181.py"}
    hits = []
    for d in (V + "/anticopy/read", R2, V + "/anticopy/b2/read", B2F, NA, V + "/wua", V + "/headway"):
        if not os.path.isdir(d): continue
        for f in os.listdir(d):
            if f.endswith((".py", ".sh", ".cmd")) and f not in new and "181" not in f.lower() and os.path.isfile(f"{d}/{f}"):
                if pat.search(open(f"{d}/{f}", encoding="utf-8", errors="replace").read()): hits.append(f"{d}/{f}")
    assert hits == [], hits


def test_wrapper_registers_the_two_labels():
    r = subprocess.run([PY, "-I", "-B", "-c", "import sys; sys.argv=['x']; sys.path.insert(0, %r); import wua_a181 as W; print([W.N.P.ORDER.index('A181_' + r) + 9000 for r in W.RUNS])" % (V + "/anticopy/b2/read")],
                       capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert r.stdout.strip().endswith("[9036, 9037]"), (r.stdout, r.stderr[-400:])


def test_driver_tables_gates_and_levels():
    Dr = load(R2 + "/ac_reads_driver_a181.py", "drv181b")
    assert Dr.OUT == "C:/Users/Admin/v8proof_reads_a181" and Dr.FLOOR_MB == "5500" and Dr.RH0_SHA == A.B.RH_SHA and Dr.REUSED == {"A157_C0R0_s0": 9019} and Dr.RUNLIST == ["U2M77_s0", "U2D3_s0"]
    src = open(R2 + "/ac_reads_driver_a181.py", encoding="utf-8").read()
    assert "free_c_gb() < 5" in src and "CGATE, FLOOR_MB" in src and "r1(label, ck, s)" in src and "a181_cfg_export" in src and "LEVEL[run]" in src and "ceiling(label, npz, 2)" in src and "for lv in (1, 2)" not in src
    assert "_tokgrid.npy" in src and src.count("os.remove(") == 1 and "U2M77_s0|U2" in src and "U2D3_s0|U2" in src and "U2_s0|U2" in src
    assert os.path.exists(Dr.CEIL) and os.path.exists(Dr.OWNP) and "actcons180/read/reader_ceiling_a180.py" in src
    assert os.path.exists(f"C:/Users/Admin/v8proof_reads_a180/anticopy/A180_U2_s0/ext/WUA_RH_s{Dr.SEED('A180_U2_s0')}.npz")


def test_family_reader_tables_and_empty_pull(tmp_path):
    F = load(R2 + "/read_acfam_a181.py", "rfam181")
    assert F.LEVER_PAIRS == {"U2M77-C0R0": ("U2M77", "C0R0"), "U2D3-C0R0": ("U2D3", "C0R0")} and F.BASE0_PAIRS == {"FLOOR C0R0b-C0R0": ("C0R0b", "C0R0")}
    assert F.SEEDS_ALL == {"C0R0": (0,), "U2M77": (0,), "U2D3": (0,), "C0R0b": (0,)} and F.MODULE_SHA == "0a4408b1f6abbc9ca635568ae2a0ac258d3ade8a12b9957eaae7a66567c08c73" and F.B_BOOT == 2000
    out = tmp_path / "o"; pull = tmp_path / "p"; pull.mkdir()
    r = subprocess.run([PY, "-I", "-B", R2 + "/read_acfam_a181.py", "--pull", str(pull), "--out", str(out)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-500:]
    j = json.load(open(out / "READ_ACFAM.json"))
    assert set(j["bar3"]["ADD181"]["PASS_or_FAIL"]) == {"U2M77-C0R0", "U2D3-C0R0"} and all(v == "INCOMPLETE" for v in j["bar3"]["ADD181"]["PASS_or_FAIL"].values())
    n = A.decide(imags(), CSTAR, j, {M77: True, D3: True}, FLOORS, NEG3, OWN_ON)["names"]; assert n[M77].startswith("PENDING") and n[D3].startswith("PENDING")


def test_queue_dry_run_lists_two_runs(tmp_path):
    kit = tmp_path / "kit"; kit.mkdir(); shutil.copy(B2F + "/box2_a181_queue.py", kit / "box2_a181_queue.py")
    (kit / "A181_SHA.json").write_text(json.dumps({"ACX_U2M77_s0": "a" * 64, "ACX_U2D3_s0": "b" * 64}))          # synthetic table: the real checkpoints do not exist yet
    env = dict(os.environ, ACFAM_KIT=V + "/rhacc10k/kit", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([PY, "-I", "-B", str(kit / "box2_a181_queue.py"), "--dry", "--root", str(tmp_path / "root")], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    arms = re.findall(r"^RUN \d+ (\S+) ckpt (\S+)", r.stdout, flags=re.M)
    assert {a: c for a, c in arms} == {"AC_U2M77_s0": "ACX_U2M77_s0", "AC_U2D3_s0": "ACX_U2D3_s0"} and "2 runs listed" in r.stdout, r.stdout[-600:]


def test_sha_table_script_refuses_without_checkpoints():
    p = subprocess.run([PY, "-I", "-B", B2F + "/mk_a181_sha.py"], capture_output=True, text=True, timeout=120, env=dict(os.environ, A181_RUNS="C:/Users/Admin/v8proof_runs"))
    assert p.returncode == 2 and p.stdout.strip() in ("NO-TABLE", "MISMATCH U2M77_s0") , p.stdout
    src = open(B2F + "/mk_a181_sha.py", encoding="utf-8").read(); assert 'NAMES = ("U2M77_s0", "U2D3_s0")' in src and "A181_{" not in src.replace("%s/A181_%s", "")


def test_cmd_files_pass_byte_check():
    chk = load(B2F + "/check_cmd.py", "chk")
    q = open(B2F + "/a181_q.cmd", "rb").read(); lit = r"D:\tanitad\rhacc10k\kit\box2_a181_queue.py"
    assert chk.check(q, [lit]) is None
    assert chk.check(open(B2F + "/run_drive_a181.cmd", "rb").read(), [r"F:\TanitAD-scratch\v8proof\anticopy\b2fam\drive_a181.out"]) is None
    assert chk.check(open(NA + "/run_reads_a181.cmd", "rb").read(), [r"F:\TanitAD-scratch\v8proof\anticopy\read2\ac_reads_driver_a181.py", r"v8proof_reads_a181\driver_a181.out"]) is None
    assert chk.check(q.replace(b"\\tanitad", b"\tanitad"), [lit]) is not None and chk.check(q.replace(b"\r\n", b"\n"), [lit]) is not None


GIT_BASH = "C:/Program Files/Git/bin/bash.exe"
NEWFILES = [R2 + "/assemble_a181.py", R2 + "/ac_reads_driver_a181.py", R2 + "/read_acfam_a181.py", R2 + "/a181_cfg_export.py", V + "/anticopy/b2/read/wua_a181.py",
            B2F + "/box2_a181_queue.py", B2F + "/mk_a181_sha.py", B2F + "/drive_a181.sh", B2F + "/a181_q.cmd", B2F + "/run_drive_a181.cmd",
            NA + "/run_a181_reads.sh", NA + "/run_reads_a181.cmd", NA + "/watch_a181_reads.sh", NA + "/run_assemble_a181.sh", NA + "/test_assemble_a181.py", NA + "/HANDOFF_A181_READS.md"]


def test_shell_scripts_parse_and_python_compiles():
    for f in NEWFILES:
        if f.endswith(".sh"):
            r = subprocess.run([GIT_BASH, "-n", f], capture_output=True, text=True, timeout=60); assert r.returncode == 0, (f, r.stderr)
        if f.endswith(".py"): compile(open(f, encoding="utf-8").read(), f, "exec")


def test_launch_scripts_gate_and_markers():
    t = open(NA + "/run_a181_reads.sh", encoding="utf-8").read()
    assert "PULLED.txt" in t and "BANKED.txt" in t and "REFUSED" in t and "a181_reads.pids" in t and "0x08000200" in t and "run_reads_a181.cmd" in t and "run_drive_a181.cmd" in t and "exit 6" in t and "a180" not in t.lower()
    w = open(NA + "/watch_a181_reads.sh", encoding="utf-8").read()
    assert "A181READS_STOP" in w and "A181READS_DEAD" in w and "A181READS_ALLDONE" in w and "A181_READS_DONE.txt" in w and "ZZA181-DONE" in w and "a180" not in w.lower()
    a = open(NA + "/run_assemble_a181.sh", encoding="utf-8").read()
    assert "read_acfam_a181.py" in a and "assemble_a181.py" in a and "AC_C0R0b_s0" in a and "AC_C0R0_s0" in a and "AC_U2M77:AC_C0R0,AC_U2D3:AC_C0R0" in a and "verify_pull.py" in a and "a180" not in a.lower()
    d = open(B2F + "/drive_a181.sh", encoding="utf-8").read()
    assert 'RUNS="U2M77_s0 U2D3_s0"' in d and "BOX2_BUSY.txt" in d and "2 runs listed" in d and "ZZA181-DONE" in d and "chain_rhacc.sh a181_q" in d and "a180" not in d.lower() and "L1F" not in d


def test_banned_words_and_addresses_absent_in_every_new_file():
    banned = ["vo" + "id", "super" + "seded", "retr" + "acted", "for" + "merly", "corr" + "ection", "with" + "drawn", "no lon" + "ger", "closed " + "loop"]
    ip = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
    for f in NEWFILES:
        if not os.path.exists(f): continue
        t = open(f, encoding="utf-8", errors="replace").read().lower()
        for w in banned: assert w not in t, (f, w)
        assert not ip.search(t), f
        assert not re.search(r"hf_[a-z0-9]{20,}", t), f
