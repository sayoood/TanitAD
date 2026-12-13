"""synthetic-input tests of assemble_b2.py (ADD185 AM2, box-2 arms): a planted world of files (no real read) is written per test, assemble_b2.main() runs on it, and the names are read back from RESULT_A185B2.json.
Every per-arm name and every card-level name the assembler can reach is hit; a deliberately broken control reads INVALID. New for AM2: the five-run map and pseudo seeds, own-seed BOX-2 controls (a pod control is never one), the bar-4 floor rule
max(0.257, |box-2 floor pair|), STILL-SHORT against V2TB_s0, the machine check (three pairs, the do-not-pool sentence and its condition), and PLANTED MUTATIONS (wrong pair, wrong floor rule, pod control used as the box-2 control,
V2T used for V2TB) that must read DIFFERENTLY from the correct code."""
import hashlib, importlib.util, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("assemble_b2", os.path.join(HERE, "assemble_b2.py"))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
B = A.B
C = A.C
P = "ACTCONS-V2D-"
LON, LAT, TAC, STR = "LONGITUDINAL:along_mae_m", "LATERAL:cross_mae_m", "TACTICAL:ade_tac_m", "STRATEGIC:pos_30m_tick3"
CELLS = [LON, LAT, TAC, STR]
FLOOR_D = {LON: -0.0528, LAT: 0.01, TAC: -0.0395, STR: 0.0}
K_L1 = B.K_A4_L1
A3_KEYS = ["L1|k5|speed", "L1|k5|lead_gap", "L1|k10|lead_gap", "L2|k5|lead_gap", "L2|k15|lead_gap", "L2|k15|speed"]
W3 = 1.44987e-05
BETA_NORM = 1.0 / A.W_NORM
GOOD = (0.2, (0.1, 0.3))
SEEDS = {"V2DB_s0": 9042, "V2DBb_s0": 9043, "C0R0B_s0": 9047, "C0R0Bb_s0": 9048, "V2TB_s0": 9049}
C0B2 = (-0.95, (-1.05, -0.85))            # box-2 C0R0B_s0 (A4 L2 k5 slope, ci)
C0BB2 = (-0.75, (-0.85, -0.65))           # box-2 C0R0Bb_s0: floor pair |D| 0.20 < 0.257
V2TB = (-0.2, (-0.28, -0.12))             # box-2 V2TB_s0
POD_C0, POD_C0B, POD_V2T = (-0.966, (-1.1, -0.8)), (-0.709, (-0.85, -0.6)), (-0.189, (-0.26, -0.11))      # the banked pod values


def wj(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f)


def a3(worse_l2k5=False):
    d = {k: {"skill": 0.1, "ci": [1.0, 5.0], "oracle_r2": 0.5} for k in A3_KEYS}
    if worse_l2k5:
        d["L2|k5|lead_gap"] = {"skill": -0.3, "ci": [-9.0, -3.0], "oracle_r2": 0.5}
    return d


def imag(s, ci, s_l1, worse=False):
    return {"A3": a3(worse), "A4": {A.K2: {"slope": s, "ci": list(ci)}, K_L1: {"slope": s_l1, "ci": [s_l1 - 0.1, s_l1 + 0.1]}}, "controls": {"c9_zero_offset_maxabs": {"x": 0.0}}, "seed": 1}


class FakeW:
    def __init__(self, n):
        self.n = n

    def double(self):
        return self

    def norm(self):
        return self.n


def selfcheck(r, w, sha, bad=False):
    return {"declared_vs_built": "PASS", "live": {"pass": True, "terms": {"loss": 1.0, "act_cons": 0.1}, "missing_terms": [], "unexpected_terms": []},
            "levers": {"dagger_p": 0.0, "init_ckpt": {"sha256": B.RH_SHA, "n_mismatch_after_load": 0, "applied": True}, "w_act_cons": w, "act_cons_probe_sha256": sha, "act_cons_target": "vector"},
            "act_cons_probe": {"n_valid": 10, "grad_abs_sum_elsewhere": (1e-3 if bad else 0.0), "control_all_invalid_term": 0.0, "control_all_invalid_has_graph": False, "pass": True, "grad_norm_predictor_L2": 1.0,
                               "grad_norm_macro_L2": 1.0, "grad_norm_act_embed": 1.0, "target": "vector", "par": 0.05, "perp": 0.06, "term": 0.1},
            "act_cons": {"level": 2, "l2_k": 5, "target": "vector", "eps_m": 1e-6, "probe_form": "u_response_direction", "beta_norm": BETA_NORM}}


def train_log(path, par, perp0=0.06, n=12):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for i in range(n):
            f.write(json.dumps({"step": i, "act_cons": 0.1, "act_cons_n": 8, "act_cons_par": par, "act_cons_perp": perp0 * (1.0 - 0.06 * i)}) + "\n")


def argv_of(w, seed, out):
    return ["x", "--seed", seed, "--out", out, "--lr", "1e-4", "--w-act-cons", w, "--act-cons-target", "vector"]


def world(tmp, t=GOOD, b=GOOD, cs_t=0.2, cs_b=0.2, c0=C0B2, c0b=C0BB2, v2tb=V2TB, pod_v2t=POD_V2T, pod_c0=POD_C0, pod_c0b=POD_C0B, worse=(False, False), fam_t=None, fam_b=None, floor=None, break_run=None,
          c0b_ceiling=0.17027958614785915, fam_on=True, placeholder_w=False, own_slope=None, wstr_file=None, par_new=0.05, par_v2tb=0.10, par_pod_v2t=0.10, argvs=None, mach_fam=None, v2tb_imag=True):
    """write a world. t, b = (slope, ci) of V2DB_s0 / V2DBb_s0; c0 / c0b = BOX-2 controls C0R0B_s0 / C0R0Bb_s0; v2tb = box-2 V2TB_s0; pod_* = the banked POD arms of the machine check; fam_t / fam_b = {cell: D} of the cells separated worse
    (every other cell reads -0.001); floor = {cell: D} of the box-2 floor pair; par_new / par_v2tb / par_pod_v2t = the constant act_cons_par of the new arms' / V2TB_s0's / the pod V2T_s0's train logs; c0b_ceiling = c* of the POD C0R0b_s0."""
    base = str(tmp)
    out, reused, a179, a182, a184, runs, probe = (f"{base}/{n}" for n in ("out", "reused", "a179", "a182", "a184", "runs", "probe"))
    wj(f"{reused}/anticopy/A157_C0R0_s0/imag/RESULT_IMAG_s9019.json", imag(pod_c0[0], list(pod_c0[1]), -1.0))
    wj(f"{reused}/anticopy/A157_C0R0b_s0/imag/RESULT_IMAG_s9027.json", imag(pod_c0b[0], list(pod_c0b[1]), -0.578))
    wj(f"{reused}/RESULT_A157.json", {"floor": {"A4_L1_slope_abs_C0R0b_minus_C0R0_s0": abs(-0.578 - -1.0), "A4_L2_slope_abs_C0R0b_minus_C0R0_s0": abs(pod_c0b[0] - pod_c0[0])}})
    wj(f"{a179}/RESULT_A179.json", {"bar5": {"NEG3_s0_slope": -1.305, "C0R0_s0_slope": -0.966}, "reader_ceilings_c_star_lead_gap_L2_k5": {"A157_C0R0_s0": 0.169}})
    wj(f"{a179}/anticopy/A179_NEG3_s0/imag/RESULT_IMAG_s9030.json", imag(-1.305, [-1.4, -1.2], -1.2))
    r3 = imag(-0.5, [-0.6, -0.4], -0.5)
    wj(f"{out}/anticopy/r3/imag/RESULT_IMAG_s9008.json", r3)
    wj(f"{base}/ADD155.json", r3)
    for r, (s, ci), w_ in (("V2DB_s0", t, worse[0]), ("V2DBb_s0", b, worse[1])):
        wj(f"{out}/anticopy/A185B2_{r}/imag/RESULT_IMAG_s{SEEDS[r]}.json", imag(s, ci, 0.5, w_))
        wj(f"{out}/anticopy_r1/A185B2_{r}/R1_RESULT.json", {"pass": True})
    wj(f"{out}/anticopy/A185B2_C0R0B_s0/imag/RESULT_IMAG_s9047.json", imag(c0[0], list(c0[1]), -1.0))
    wj(f"{out}/anticopy/A185B2_C0R0Bb_s0/imag/RESULT_IMAG_s9048.json", imag(c0b[0], list(c0b[1]), -0.578))
    if v2tb_imag:
        wj(f"{out}/anticopy/A185B2_V2TB_s0/imag/RESULT_IMAG_s9049.json", imag(v2tb[0], list(v2tb[1]), 0.5))
    # POD comparators (banked, never re-read): ADD184's V2T_s0 and ADD182's U2D10_s0
    wj(f"{a184}/anticopy/A184_V2T_s0/imag/RESULT_IMAG_s9040.json", imag(pod_v2t[0], list(pod_v2t[1]), 0.5))
    wj(f"{a182}/anticopy/A182_U2D10_s0/imag/RESULT_IMAG_s9038.json", imag(0.314, [0.2, 0.4], 0.5))
    for lab, v in (("A185B2_V2DB_s0", cs_t), ("A185B2_V2DBb_s0", cs_b), ("A185B2_C0R0B_s0", 0.169), ("A185B2_C0R0Bb_s0", 0.17), ("A185B2_V2TB_s0", 0.17), ("A157_C0R0_s0", 0.169), ("A157_C0R0b_s0", c0b_ceiling)):
        if v is not None:
            wj(f"{out}/ceiling/{lab}/READER_CEILING_L2.json", {"lead_gap": {"reader_ceiling_slope": v}})
    # families
    if fam_on:
        pairs, bar3 = {}, {}
        for pair, fam in (("V2DB-C0R0B", fam_t or {}), ("V2DBb-C0R0Bb", fam_b or {})):
            pairs[pair] = {"cells": {k: {"D": fam.get(k, -0.001), "interval": [0, 0], "separated_worse": k in fam} for k in CELLS}}
            bar3[pair] = {"bar3": "FAIL" if fam else "PASS", "separated_worse_cells": sorted(fam)}
        for pair, fam in (mach_fam or {}).items():
            pairs[pair] = {"cells": {k: {"D": d, "interval": [0, 0], "separated_worse": False} for k, d in fam.items()}}
        fl = FLOOR_D if floor is None else floor
        wj(f"{out}/fam/read/acfam_b2/READ_ACFAM.json", {"bar3": {"ADD185": {"pairs": bar3}}, "pairs": pairs, "floor": {"cells": {k: {"D": d, "separated_worse": False} for k, d in fl.items()}}})
    # build
    pf = f"{probe}/PROBE180_U2_RH_s0.pt"
    os.makedirs(probe, exist_ok=True)
    open(pf, "wb").write(b"synthetic probe bytes")
    sha = hashlib.sha256(open(pf, "rb").read()).hexdigest()
    wj(f"{probe}/U2PROBE180_s0.json", {"norm_w_probe180_U2": 12.4, "probe_sha256": sha})
    wstr = "@@FILL_W_V@@" if placeholder_w else (wstr_file or "1.44987e-05")
    wj(f"{base}/PROBES_B2PORT.json", {"probes": {"V2DB_s0": sha, "V2DBb_s0": sha, "V2TB_s0": sha}, "w": {"V2DB_s0": wstr, "V2DBb_s0": wstr, "V2TB_s0": "4.8329e-06"}, "w_rule": "x3_of_add184", "w_parent_add184": "4.8329e-06", "w_factor": 3})
    for r in ("V2DB_s0", "V2DBb_s0"):
        d = f"{runs}/A185B2_{r}"
        wj(f"{d}/selfcheck.json", selfcheck(r, W3, sha, bad=(break_run == r)))
        wj(f"{d}/PASS.json", {"PASS": True, "run": r, "argv_sha256": "ab", "probe_sha256": sha})
        wj(f"{d}/RUN_RECORD.json", {"run": r, "argv_sha256": "ab"})
        train_log(f"{d}/train_log.jsonl", par_new)
    for r in ("C0R0B_s0", "C0R0Bb_s0", "V2TB_s0"):
        d = f"{runs}/A185B2_{r}"
        wj(f"{d}/PASS.json", {"PASS": True, "run": r, "argv_sha256": "cd"})
        wj(f"{d}/RUN_RECORD.json", {"run": r, "argv_sha256": "cd"})
    train_log(f"{runs}/A185B2_V2TB_s0/train_log.jsonl", par_v2tb, perp0=0.2)
    train_log(f"{runs}/A184_V2T_s0/train_log.jsonl", par_pod_v2t, perp0=0.2)
    if argvs:
        wj(f"{runs}/A185B2_V2DB_s0/argv.json", {"argv": argv_of("1.44987e-05" if argvs != "bad_w" else "9e-06", "0", "/o/V2DB")})
        wj(f"{runs}/A185B2_V2DBb_s0/argv.json", {"argv": argv_of("1.44987e-05", "100" if argvs != "bad_seed" else "7", "/o/V2DBb")})
        wj(f"{runs}/A185B2_V2TB_s0/argv.json", {"argv": argv_of("4.8329e-06", "0", "/o/V2TB")})
    if own_slope is not None:
        wj(f"{out}/beside/OWN_PROBE_READ_A185B2.json", {"arms": {"V2DB_s0|U2": {"own_probe_slope": own_slope, "ci": [own_slope - 0.1, own_slope + 0.1]}}})
    return base


def patch(monkeypatch, base):
    for k, v in (("OUT", f"{base}/out"), ("REUSED", f"{base}/reused"), ("A179", f"{base}/a179"), ("A182D", f"{base}/a182"), ("A184D", f"{base}/a184"), ("RUNS", f"{base}/runs"), ("PROBE_DIR", f"{base}/probe"),
                 ("PROBES_JSON", f"{base}/PROBES_B2PORT.json"), ("ADD155", f"{base}/ADD155.json"), ("PROBE_SHA_PREFIX", ""), ("ADAM_SAT_JSON", "")):
        monkeypatch.setattr(A, k, v)
    monkeypatch.setattr(A, "load_probe", lambda p: {"b": 0.0, "meta": {"base_sha256": B.RH_SHA, "probe_form": "u_response_direction"}, "w": FakeW(12.4)})


def run(tmp, monkeypatch, **kw):
    base = world(tmp, **kw)
    patch(monkeypatch, base)
    assert A.main() == 0
    return json.load(open(f"{base}/out/RESULT_A185B2.json", encoding="utf-8"))


def names(r):
    return r["names"]["V2DB_s0"], r["names"]["V2DBb_s0"], r["card_name"]


def verdict():
    return open(f"{A.OUT}/VERDICT_A185B2.md", encoding="utf-8").read()


def test_clean_world_reads_pass_and_carry(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch)
    assert names(r) == (P + "PASS", P + "PASS", P + "CARRY")
    assert r["controls"]["ALL_PASS_per_arm"] == {"V2DB_s0": True, "V2DBb_s0": True}
    assert r["controls"]["C0R0b_s0_ceiling"]["c_star_L2_k5"] == 0.17027958614785915 and r["controls"]["ceiling"]["pass"] is True
    assert r["bars"]["V2DB_s0"]["control"] == "C0R0B_s0" and r["bars"]["V2DBb_s0"]["control"] == "C0R0Bb_s0"            # each arm against its OWN-seed BOX-2 control
    assert r["bars"]["V2DB_s0"]["family_pair"] == "V2DB-C0R0B" and r["bars"]["V2DBb_s0"]["family_pair"] == "V2DBb-C0R0Bb"
    assert abs(r["bars"]["V2DBb_s0"]["bar4"]["diff_X_minus_control"] - (0.2 + 0.75)) < 1e-9 and abs(r["bars"]["V2DB_s0"]["bar4"]["diff_X_minus_control"] - (0.2 + 0.95)) < 1e-9
    assert r["bars"]["V2DB_s0"]["bar4"]["floor"] == 0.257 and r["bars"]["V2DBb_s0"]["bar4"]["floor"] == 0.257            # box-2 floor pair |D| 0.20 < 0.257: the card constant stands
    assert r["W_V"] == 1.44987e-05 and r["W_V_ADD184"] == 4.8329e-06
    assert abs(r["still_short_inputs"]["shift_v2db_over_v2tb"] - (0.2 + 0.2)) < 1e-12 and r["still_short_inputs"]["par_last_v2db"] == 0.05 and r["still_short_inputs"]["par_last_v2tb"] == 0.10
    assert abs(r["shift_over_own_control_beside"]["V2DB_s0"] - 1.15) < 1e-9 and abs(r["required_shift_for_s_over_cstar_0p5_beside"]["V2DB_s0"] - (0.1 + 0.95)) < 1e-9
    assert r["seed100_baseline_first"] is False
    assert set(r["V2DB_s0_minus_V2TB_and_ADD182_U2D10_beside"]) == {"V2DB_s0_minus_V2TB_s0", "V2DB_s0_minus_U2D10_s0"} and all(r["V2DB_s0_minus_V2TB_and_ADD182_U2D10_beside"].values())
    assert r["V2DB_s0_minus_V2TB_and_ADD182_U2D10_beside"]["V2DB_s0_minus_V2TB_s0"]["A4"][A.K2]["slope_diff"] == 0.2 + 0.2
    assert set(r["A3_L2_k15_lead_gap_beside"]) >= {"V2DB_s0", "V2DBb_s0", "C0R0B_s0", "C0R0Bb_s0", "V2TB_s0", "C0R0_s0", "V2T_s0", "U2D30_s0"} and r["A3_L2_k15_lead_gap_beside"]["V2TB_s0"]["skill"] == 0.1
    assert r["mechanism_train_log_prediction_beside"] == {"par_last_sixth_below_V2TB_s0": True, "perp_last_sixth_below_V2TB_s0": True}
    assert r["machine_check_beside"]["do_not_pool"] is False and r["box2_training_records_beside"] == {"C0R0B_s0": True, "C0R0Bb_s0": True, "V2TB_s0": True}
    assert r["machine_stamp"].startswith("box 2")


def test_pseudo_seed_map_is_the_amendments():
    assert [A.SEED("A185B2_" + r) for r in ("C0R0B_s0", "V2DB_s0", "C0R0Bb_s0", "V2DBb_s0", "V2TB_s0")] == [9047, 9042, 9048, 9043, 9049]
    assert A.BOX2 == ["C0R0B_s0", "V2DB_s0", "C0R0Bb_s0", "V2DBb_s0", "V2TB_s0"] and A.CTL == {"V2DB_s0": "C0R0B_s0", "V2DBb_s0": "C0R0Bb_s0"}
    assert A.PAIR == {"V2DB_s0": "V2DB-C0R0B", "V2DBb_s0": "V2DBb-C0R0Bb"} and A.SEED("A157_C0R0_s0") == 9019 and A.SEED("A184_V2T_s0") == 9040


def test_wrong_w_in_the_file_reads_invalid(tmp_path, monkeypatch):
    for i, w in enumerate(("4.8329e-06", "1.66717e-05", "9.6658e-06", "1.4499e-05")):                       # ADD184's own W, the scalar twin's, x2, a mis-rounded x3
        r = run(tmp_path / str(i), monkeypatch, wstr_file=w)
        assert names(r) == (P + "INVALID", P + "INVALID", P + "INVALID"), w
        assert r["controls"]["build"]["V2DB_s0"]["probes_json_W_equals_3x_parent_rounded"] is False
    r = run(tmp_path / "ph", monkeypatch, placeholder_w=True)
    assert names(r) == (P + "INVALID", P + "INVALID", P + "INVALID") and r["controls"]["build"]["V2DB_s0"]["probes_json_W_not_placeholder"] is False


def test_broken_control_reads_invalid(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch, break_run="V2DB_s0")                       # grad_abs_sum_elsewhere != 0 on one arm
    assert r["controls"]["run"]["V2DB_s0"]["grad_abs_sum_elsewhere_exactly_zero"] is False
    assert names(r) == (P + "INVALID", P + "PASS", P + "INVALID")
    r = run(tmp_path / "a", monkeypatch, break_run="V2DBb_s0")
    assert names(r) == (P + "PASS", P + "INVALID", P + "INVALID")


def test_reader_controls_on_the_pod_dumps_are_unchanged(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, c0b_ceiling=None)                    # the POD C0R0b_s0 ceiling (0.170 control) unread: the seed-100 arm is undecided
    assert r["names"]["V2DBb_s0"].startswith("PENDING") and r["card_name"].startswith("PENDING") and r["names"]["V2DB_s0"] == P + "PASS"
    base = world(tmp_path / "b")
    wj(f"{base}/out/ceiling/A157_C0R0_s0/READER_CEILING_L2.json", {"lead_gap": {"reader_ceiling_slope": 0.2}})          # the pod C0R0_s0 reads 0.2 instead of 0.169: both arms INVALID
    patch(monkeypatch, base)
    assert A.main() == 0
    r = json.load(open(f"{base}/out/RESULT_A185B2.json", encoding="utf-8"))
    assert r["controls"]["ceiling"]["pass"] is False and names(r) == (P + "INVALID", P + "INVALID", P + "INVALID")
    base = world(tmp_path / "c")                                                                                         # NEG3 (bar 5) is read against the POD C0R0_s0 and unchanged: a NEG3 that does not drop 0.257 below it is INVALID
    wj(f"{base}/a179/RESULT_A179.json", {"bar5": {"NEG3_s0_slope": -1.0, "C0R0_s0_slope": -0.966}, "reader_ceilings_c_star_lead_gap_L2_k5": {"A157_C0R0_s0": 0.169}})
    wj(f"{base}/a179/anticopy/A179_NEG3_s0/imag/RESULT_IMAG_s9030.json", imag(-1.0, [-1.1, -0.9], -1.0))
    patch(monkeypatch, base)
    assert A.main() == 0
    r = json.load(open(f"{base}/out/RESULT_A185B2.json", encoding="utf-8"))
    assert names(r) == (P + "INVALID", P + "INVALID", P + "INVALID")


def test_replicated_cost_needs_the_same_cell_at_both_seeds(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, fam_t={LON: 0.02}, fam_b={LON: 0.02})
    assert names(r) == (P + "FAIL-COST", P + "FAIL-COST", P + "FAIL-COST-REPL") and r["card_name_detail"]["replicated_costs"] == [LON]
    r = run(tmp_path / "b", monkeypatch, fam_t={LON: 0.02}, fam_b={TAC: 0.02})          # different cells at the two seeds: no replicated cost; D 0.02 vs floor |D| 0.0528 / 0.0395: inside
    assert names(r) == (P + "FAIL-COST", P + "FAIL-COST", P + "CARRY") and r["card_name_detail"]["replicated_costs"] == []


def test_single_seed_cost_outside_floor_and_unread_floor_cell(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, fam_t={LAT: 0.2})
    assert r["card_name"] == P + "FAIL-COST-FLOOR" and r["card_name_detail"]["single_costs_outside_floor"] == [LAT]
    r = run(tmp_path / "b", monkeypatch, fam_b={TAC: 0.001}, floor={LON: -0.0528, LAT: 0.01, STR: 0.0})        # the box-2 floor pair did not read TAC: outside the floor
    assert r["card_name"] == P + "FAIL-COST-FLOOR" and r["card_name_detail"]["single_costs_outside_floor"] == [TAC]
    r = run(tmp_path / "c", monkeypatch, fam_b={TAC: 0.001})
    assert r["card_name"] == P + "CARRY"


def test_fail_level_low_over_unreplicated(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, worse=(True, False))
    assert names(r) == (P + "FAIL-LEVEL", P + "PASS", P + "FAIL-LEVEL")
    r = run(tmp_path / "b", monkeypatch, t=(0.05, (0.01, 0.09)))                           # s / c* = 0.25 < 0.5; shift over V2TB_s0 = 0.25 > 0.10; bar 2 kept
    assert names(r) == (P + "FAIL-RESPONSE", P + "PASS", P + "LOW")
    r = run(tmp_path / "c", monkeypatch, t=(0.4, (0.3, 0.5)))                              # s / c* = 2.0
    assert names(r) == (P + "FAIL-RESPONSE-OVER", P + "PASS", P + "OVER")
    r = run(tmp_path / "d", monkeypatch, b=(0.05, (0.01, 0.09)))
    assert names(r) == (P + "PASS", P + "FAIL-RESPONSE", P + "UNREPLICATED")
    r = run(tmp_path / "e", monkeypatch, t=(-0.05, (-0.2, 0.1)))                           # ANY SIGN: s < 0 with shift over V2TB_s0 0.15 > 0.10 -> LOW; the arm carries the suffix
    assert names(r) == (P + "FAIL-RESPONSE-WRONG-SIGN", P + "PASS", P + "LOW")


def test_still_short_is_read_against_v2tb_on_box_2(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, t=(-0.11, (-0.17, -0.05)), v2tb=(-0.2, (-0.28, -0.12)))     # shift 0.09 <= 0.10 -> STILL-SHORT, before every other row
    assert r["card_name"] == P + "STILL-SHORT" and abs(r["still_short_inputs"]["shift_v2db_over_v2tb"] - 0.09) < 1e-12
    r = run(tmp_path / "b", monkeypatch, par_new=0.12, par_v2tb=0.10)                                 # shift fine, par NOT below V2TB_s0's
    assert r["card_name"] == P + "STILL-SHORT" and r["mechanism_train_log_prediction_beside"]["par_last_sixth_below_V2TB_s0"] is False
    r = run(tmp_path / "c", monkeypatch, par_new=0.10, par_v2tb=0.10)                                 # equal: not below
    assert r["card_name"] == P + "STILL-SHORT"
    r = run(tmp_path / "d", monkeypatch, v2tb_imag=False)                                             # V2TB_s0 imag absent: shift unread, the par clause alone does not fire -> PENDING, never CARRY
    assert r["card_name"].startswith("PENDING (STILL-SHORT") and r["names"]["V2DB_s0"] == P + "PASS"
    r = run(tmp_path / "e", monkeypatch, par_new=0.12, par_v2tb=0.10, par_pod_v2t=0.20)               # the POD V2T_s0 log (0.20) never decides: against V2TB_s0 (0.10) the par clause fires
    assert r["card_name"] == P + "STILL-SHORT"


def test_seed100_baseline_said_first(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch, b=(0.46, (0.4, 0.5)), cs_b=1.0)                      # V2DBb_s0 fails bar 1 only (ratio 0.46), its shift 1.21 >= V2DB_s0's 1.15
    assert names(r) == (P + "PASS", P + "FAIL-RESPONSE", P + "UNREPLICATED") and r["seed100_baseline_first"] is True
    v = verdict().splitlines()
    assert v[0].startswith("# ADD185 AM2 ACTCONS-V2D verdict") and v[2].startswith("**MACHINE CHECK") and v[3].startswith("**SEED-100 BASELINE") and "name does not change" in v[3]


def test_pending_without_families_or_ceiling(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, fam_on=False)
    assert r["card_name"].startswith("PENDING") and r["names"]["V2DB_s0"].startswith("PENDING")
    r = run(tmp_path / "b", monkeypatch, cs_t=None)
    assert r["names"]["V2DB_s0"].startswith("PENDING")


def test_beside_items(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch, own_slope=-0.2)
    assert r["co_movement_beside"] == "SUPPORTED"
    assert r["orthogonal_fall_beside"]["read"] is True and r["orthogonal_fall_beside"]["met"] is True
    assert r["c0r0b_s0_bar2_state_beside"]["worse_than_copy"] is False
    assert r["mechanism_prediction_beside"].startswith("NOT READ")
    sp = r["train_log_split_beside"]
    assert sp["V2DB_s0"]["act_cons_par"]["last_sixth"] == 0.05 and sp["V2TB_s0"]["act_cons_par"]["last_sixth"] == 0.10 and sp["V2T_s0"]["act_cons_perp"]["read"] is True
    assert sp["card_values_of_pod_V2T_s0_check"]["agree_2dp_or_2pct"] is False                     # the synthetic pod V2T log is not ADD184's real one (3.10 / 6.97)


def test_argv_controls_use_box2_v2tb(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, argvs="good")
    c = r["controls"]["argv_V2DB_vs_V2DBb_and_vs_V2TB"]
    assert c["pass"] is True and c["seed_pair"]["pass"] is True and c["vs_V2TB_s0"]["pass"] is True and names(r)[2] == P + "CARRY"
    r = run(tmp_path / "b", monkeypatch, argvs="bad_seed")
    assert r["controls"]["argv_V2DB_vs_V2DBb_and_vs_V2TB"]["seed_pair"]["pass"] is False and r["card_name"] == P + "INVALID"
    r = run(tmp_path / "c", monkeypatch, argvs="bad_w")                                         # W of V2DB_s0's argv is not 1.44987e-05
    assert r["controls"]["argv_V2DB_vs_V2DBb_and_vs_V2TB"]["vs_V2TB_s0"]["pass"] is False and r["card_name"] == P + "INVALID"
    r = run(tmp_path / "d", monkeypatch)                                                         # no argv files: undecided, the chain's render control is the record
    assert r["controls"]["argv_V2DB_vs_V2DBb_and_vs_V2TB"]["pass"] is None and names(r)[2] == P + "CARRY"


# ---------------------------------------------------------------- the bar-4 floor rule (AM2 section 3)
def test_bar4_floor_is_the_larger_of_the_card_constant_and_the_box2_floor_pair(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, c0b=(-0.55, (-0.65, -0.45)))                          # box-2 floor pair |D| = |-0.55 - -0.95| = 0.40 > 0.257
    f = r["bars"]["V2DB_s0"]["bar4"]["floor"]
    assert abs(f - 0.40) < 1e-9 and abs(r["bars"]["V2DBb_s0"]["bar4"]["floor"] - 0.40) < 1e-9 and abs(r["bar4_floor_rule"]["floor_used"] - 0.40) < 1e-9 and r["bar4_floor_rule"]["card_constant"] == 0.257
    r = run(tmp_path / "b", monkeypatch, t=(-0.62, (-0.7, -0.55)), c0=(-0.95, (-1.05, -0.85)), c0b=(-0.55, (-0.65, -0.45)))      # V2DB_s0 shift 0.33 > 0.257 but not > 0.40: bar 4 fails on the harder floor
    assert r["bars"]["V2DB_s0"]["bar4"]["pass"] is False
    r = run(tmp_path / "c", monkeypatch, t=(-0.62, (-0.7, -0.55)))                              # the same arm on the card constant (floor pair 0.20): shift 0.33 > 0.257, bar 4 passes
    assert r["bars"]["V2DB_s0"]["bar4"]["pass"] is True and r["bars"]["V2DB_s0"]["bar4"]["floor"] == 0.257
    r = run(tmp_path / "d", monkeypatch, c0=(-0.55, (-0.65, -0.45)), c0b=(-0.95, (-1.05, -0.85)))   # the sign of the floor pair does not matter: |D|
    assert abs(r["bars"]["V2DB_s0"]["bar4"]["floor"] - 0.40) < 1e-9


def test_bar4_floor_unread_pends_never_defaults(tmp_path, monkeypatch):
    base = world(tmp_path)
    os.remove(f"{base}/out/anticopy/A185B2_C0R0Bb_s0/imag/RESULT_IMAG_s9048.json")             # the box-2 floor pair cannot be read
    patch(monkeypatch, base)
    assert A.main() == 0
    r = json.load(open(f"{base}/out/RESULT_A185B2.json", encoding="utf-8"))
    assert r["bars"]["V2DB_s0"]["bar4"]["floor"] is None and r["bars"]["V2DB_s0"]["bar4"]["pass"] is None and r["bars"]["V2DBb_s0"]["bar4"]["pass"] is None
    assert r["card_name"].startswith("PENDING") or r["names"]["V2DB_s0"].startswith("PENDING")


# ---------------------------------------------------------------- the machine check (AM2 section 3), beside
def test_machine_check_condition_and_sentence(tmp_path, monkeypatch):
    # clean: all three differences are far inside the floor pair's 0.20
    r = run(tmp_path / "a", monkeypatch)
    m = r["machine_check_beside"]
    assert m["do_not_pool"] is False and abs(m["floor_abs"] - 0.20) < 1e-9 and set(m["pairs"]) == {"C0R0B_s0-C0R0_s0", "C0R0Bb_s0-C0R0b_s0", "V2TB_s0-V2T_s0"}
    assert "not met" in m["statement"] and abs(m["pairs"]["C0R0B_s0-C0R0_s0"]["d_A4_L2_k5"] - 0.016) < 1e-9
    assert verdict().splitlines()[2].startswith("**MACHINE CHECK")
    # a control pair differs by more than the floor pair: the sentence, said first
    r = run(tmp_path / "b", monkeypatch, c0=(-0.50, (-0.6, -0.4)), c0b=(-0.609, (-0.7, -0.5)))     # C0R0B_s0 - pod C0R0_s0 = +0.466 > floor pair |D| 0.109 (the pod arms and their controls stay as banked)
    m = r["machine_check_beside"]
    assert m["do_not_pool"] is True and "not to be pooled or compared" in m["statement"] and "ADD182's and ADD184's pod numbers stand only against their own pod controls" in m["statement"]
    assert names(r)[2] == P + "CARRY"                                                          # beside: it decides no name
    v = verdict().splitlines()
    assert v[2].startswith("**MACHINE CHECK") and "not to be pooled or compared" in v[2]
    # the second control pair alone
    r = run(tmp_path / "c", monkeypatch, c0=(-0.666, (-0.76, -0.57)), c0b=(-0.166, (-0.26, -0.07)))      # d1 = +0.300 < floor pair 0.500 < d2 = +0.543
    m = r["machine_check_beside"]
    assert m["do_not_pool"] is True and m["pairs"]["C0R0Bb_s0-C0R0b_s0"]["exceeds_floor"] is True and m["pairs"]["C0R0B_s0-C0R0_s0"]["exceeds_floor"] is False
    # the treated pair V2TB - V2T is beside with its own flag and is NOT part of the condition
    r = run(tmp_path / "e", monkeypatch, pod_v2t=(0.5, (0.4, 0.6)))
    m = r["machine_check_beside"]
    assert m["pairs"]["V2TB_s0-V2T_s0"]["exceeds_floor"] is True and m["v2t_pair_exceeds_floor_beside"] is True and m["do_not_pool"] is False


def test_machine_check_reads_a3_a4_and_the_four_families(tmp_path, monkeypatch):
    mf = {"MACH C0R0B-C0R0": {LON: 0.01, LAT: -0.01, TAC: 0.0, STR: 0.0}, "MACH C0R0Bb-C0R0b": {LON: 0.0}, "MACH V2TB-V2T": {LON: 0.02}}
    r = run(tmp_path, monkeypatch, mach_fam=mf)
    m = r["machine_check_beside"]
    assert set(m["families_beside"]) == set(m["pairs"]) and m["families_beside"]["C0R0B_s0-C0R0_s0"][LON]["D"] == 0.01 and m["families_beside"]["V2TB_s0-V2T_s0"][LON]["D"] == 0.02
    c = m["cells_A4_A3_beside"]["C0R0B_s0-C0R0_s0"]
    assert abs(c["A4"][A.K2]["slope_diff"] - 0.016) < 1e-9 and c["A3"]["L2|k5|lead_gap"]["skill_diff"] == 0.0
    r = run(tmp_path / "x", monkeypatch)                                                       # no MACH dumps read: the family part is None, A4 and A3 still read
    assert all(v is None for v in r["machine_check_beside"]["families_beside"].values()) and r["machine_check_beside"]["do_not_pool"] is False


def test_machine_check_unread_is_not_decided(tmp_path, monkeypatch):
    base = world(tmp_path)
    os.remove(f"{base}/reused/anticopy/A157_C0R0b_s0/imag/RESULT_IMAG_s9027.json")             # a pod comparator absent: that control pair is unread
    patch(monkeypatch, base)
    assert A.main() == 0
    r = json.load(open(f"{base}/out/RESULT_A185B2.json", encoding="utf-8"))
    m = r["machine_check_beside"]
    assert m["do_not_pool"] is None and "NOT DECIDED" in m["statement"] and m["pairs"]["C0R0Bb_s0-C0R0b_s0"]["d_A4_L2_k5"] is None


# ---------------------------------------------------------------- planted mutations: each must read DIFFERENTLY from the correct code
def _reads_floor_correctly(tmp, monkeypatch):
    r = run(tmp, monkeypatch, c0b=(-0.55, (-0.65, -0.45)), t=(-0.62, (-0.7, -0.55)))
    return bool(abs(r["bars"]["V2DB_s0"]["bar4"]["floor"] - 0.40) < 1e-9 and r["bars"]["V2DB_s0"]["bar4"]["pass"] is False)


def _reads_controls_correctly(tmp, monkeypatch):
    r = run(tmp, monkeypatch, c0=(-0.60, (-0.7, -0.5)), c0b=(-0.45, (-0.55, -0.35)))      # box-2 controls far from the banked pod controls (-0.966 / -0.709): a mix-up shows
    return bool(r["bars"]["V2DB_s0"]["control"] == "C0R0B_s0" and abs(r["bars"]["V2DB_s0"]["bar4"]["diff_X_minus_control"] - (0.2 + 0.60)) < 1e-9
                and r["bars"]["V2DBb_s0"]["control"] == "C0R0Bb_s0" and abs(r["bars"]["V2DBb_s0"]["bar4"]["diff_X_minus_control"] - (0.2 + 0.45)) < 1e-9)


def _reads_still_short_from_v2tb(tmp, monkeypatch):
    r = run(tmp, monkeypatch, t=(-0.11, (-0.17, -0.05)), v2tb=(-0.2, (-0.28, -0.12)), pod_v2t=(-0.80, (-0.9, -0.7)))          # against V2TB_s0 shift 0.09 (STILL-SHORT); against the pod V2T_s0 it would be 0.69
    return r["card_name"] == P + "STILL-SHORT"


def _reads_par_from_v2tb(tmp, monkeypatch):
    r = run(tmp, monkeypatch, par_new=0.12, par_v2tb=0.10, par_pod_v2t=0.30)                                                  # par not below V2TB_s0's (STILL-SHORT); it would be below the pod V2T_s0's
    return r["card_name"] == P + "STILL-SHORT"


def test_the_correct_code_passes_the_probes(tmp_path, monkeypatch):
    assert _reads_floor_correctly(tmp_path / "1", monkeypatch) and _reads_controls_correctly(tmp_path / "2", monkeypatch)
    assert _reads_still_short_from_v2tb(tmp_path / "3", monkeypatch) and _reads_par_from_v2tb(tmp_path / "4", monkeypatch)


def test_mutation_wrong_floor_rule_goes_red(tmp_path, monkeypatch):
    monkeypatch.setattr(A.C, "bar4_floor", lambda hi, lo: 0.257)                                    # the parent's constant alone: the floor pair is ignored
    assert _reads_floor_correctly(tmp_path, monkeypatch) is False


def test_mutation_floor_from_the_pod_pair_goes_red(tmp_path, monkeypatch):
    real = A.C.bar4_floor
    monkeypatch.setattr(A, "S_OF", A.S_OF)
    def pod_floor(hi, lo):                                                                          # a floor taken from the pod pair instead of the box-2 pair
        return real(-0.709, -0.966)
    monkeypatch.setattr(A.C, "bar4_floor", pod_floor)
    assert _reads_floor_correctly(tmp_path, monkeypatch) is False


def test_mutation_wrong_pair_goes_red(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "CTL", {"V2DB_s0": "C0R0Bb_s0", "V2DBb_s0": "C0R0B_s0"})                 # each arm against the OTHER seed's control
    assert _reads_controls_correctly(tmp_path, monkeypatch) is False


def test_mutation_pod_control_used_as_the_box2_control_goes_red(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "CTL", {"V2DB_s0": "C0R0_s0", "V2DBb_s0": "C0R0b_s0"})                   # the pod dumps of ADD157 as the controls
    assert _reads_controls_correctly(tmp_path, monkeypatch) is False


def test_mutation_v2t_used_for_v2tb_goes_red(tmp_path, monkeypatch):
    def shift_pod(imag):
        a, t = imag.get("V2DB_s0"), imag.get("V2T_s0")                                              # the POD V2T_s0 instead of the box-2 V2TB_s0
        return None if a is None or t is None else A.S_OF(a) - A.S_OF(t)
    monkeypatch.setattr(A, "shift_over_v2tb", shift_pod)
    assert _reads_still_short_from_v2tb(tmp_path, monkeypatch) is False


def test_mutation_pod_train_log_used_for_v2tb_goes_red(tmp_path, monkeypatch):
    real = A.train_split
    def split_pod(runs_dir):
        s = real(runs_dir)
        s["V2TB_s0"] = s["V2T_s0"]                                                                  # the pod V2T_s0 train log read as V2TB_s0's
        return s
    monkeypatch.setattr(A, "train_split", split_pod)
    assert _reads_par_from_v2tb(tmp_path, monkeypatch) is False


def test_mutation_machine_check_on_the_wrong_pairs_goes_red(tmp_path, monkeypatch):
    def reads(tmp):
        r = run(tmp, monkeypatch, c0=(-0.50, (-0.6, -0.4)), c0b=(-0.609, (-0.7, -0.5)))
        return r["machine_check_beside"]["do_not_pool"] is True
    assert reads(tmp_path / "a") is True
    monkeypatch.setattr(A.C, "CONTROL_PAIRS", ("V2TB_s0-V2T_s0",))                                   # only the treated pair counted as the control pair
    assert reads(tmp_path / "b") is False


def test_am3_pod_c0r0b_ceiling_must_reproduce(tmp_path, monkeypatch):
    """ADD185 AM3: a finite but different c* of the pod C0R0b_s0 (0.1712) fails the reader control, and the card reads INVALID"""
    r = run(tmp_path, monkeypatch, c0b_ceiling=0.1712)
    assert r["controls"]["C0R0b_s0_ceiling"]["pass"] is False and names(r)[2] == P + "INVALID"
