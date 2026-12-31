"""synthetic-input tests of assemble_a185.py: a planted world of files (no real read) is written per test, assemble_a185.main() runs on it, and the names are read back from RESULT_A185.json.
Every per-arm name (PASS, INVALID, FAIL-COST, FAIL-LEVEL, FAIL-RESPONSE, -WRONG-SIGN, -OVER) and every card-level name the assembler can reach is hit; a deliberately broken control reads INVALID."""
import hashlib, importlib.util, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("assemble_a185", os.path.join(HERE, "assemble_a185.py"))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
B = A.B
P = "ACTCONS-V2D-"
LON, LAT, TAC, STR = "LONGITUDINAL:along_mae_m", "LATERAL:cross_mae_m", "TACTICAL:ade_tac_m", "STRATEGIC:pos_30m_tick3"
CELLS = [LON, LAT, TAC, STR]
FLOOR_D = {LON: -0.0528, LAT: 0.01, TAC: -0.0395, STR: 0.0}
K_L1 = B.K_A4_L1
A3_KEYS = ["L1|k5|speed", "L1|k5|lead_gap", "L1|k10|lead_gap", "L2|k5|lead_gap", "L2|k15|lead_gap", "L2|k15|speed"]
W3 = 1.44987e-05
BETA_NORM = 1.0 / A.W_NORM
GOOD = (0.2, (0.1, 0.3))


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


def world(tmp, t=GOOD, b=GOOD, cs_t=0.2, cs_b=0.2, worse=(False, False), fam_t=None, fam_b=None, floor=None, break_run=None, c0b_ceiling=0.17, fam_on=True, placeholder_w=False, own_slope=None,
          wstr_file=None, v2t=(-0.189, (-0.26, -0.11)), v2tb=(-0.304, (-0.39, -0.22)), par_new=0.05, par_v2t=0.10, argvs=None):
    """write a world. t, b = (slope, ci) of V2D_s0 / V2Db_s0; v2t, v2tb = ADD184's V2T_s0 / V2Tb_s0 slopes; fam_t / fam_b = {cell: D} of the cells separated worse (every other cell reads -0.001); floor = {cell: D} of the floor pair;
    par_new / par_v2t = the constant act_cons_par of the new arms' / V2T_s0's train logs; argvs = None | "good" | "bad_seed" | "bad_w" (argv.json files of V2D, V2Db and ADD184's V2T_s0)"""
    base = str(tmp)
    out, reused, a179, a182, a184, runs, probe = (f"{base}/{n}" for n in ("out", "reused", "a179", "a182", "a184", "runs", "probe"))
    wj(f"{reused}/anticopy/A157_C0R0_s0/imag/RESULT_IMAG_s9019.json", imag(-0.966, [-1.1, -0.8], -1.0))          # floors 0.257 (L2) and 0.422 (L1), the card constants
    wj(f"{reused}/anticopy/A157_C0R0b_s0/imag/RESULT_IMAG_s9027.json", imag(-0.709, [-0.85, -0.6], -0.578))
    wj(f"{reused}/RESULT_A157.json", {"floor": {"A4_L1_slope_abs_C0R0b_minus_C0R0_s0": abs(-0.578 - -1.0), "A4_L2_slope_abs_C0R0b_minus_C0R0_s0": abs(-0.709 - -0.966)}})
    wj(f"{a179}/RESULT_A179.json", {"bar5": {"NEG3_s0_slope": -1.305, "C0R0_s0_slope": -0.966}, "reader_ceilings_c_star_lead_gap_L2_k5": {"A157_C0R0_s0": 0.169}})
    wj(f"{a179}/anticopy/A179_NEG3_s0/imag/RESULT_IMAG_s9030.json", imag(-1.305, [-1.4, -1.2], -1.2))
    r3 = imag(-0.5, [-0.6, -0.4], -0.5)
    wj(f"{out}/anticopy/r3/imag/RESULT_IMAG_s9008.json", r3)
    wj(f"{base}/ADD155.json", r3)
    for r, (s, ci), w_, sd in (("V2D_s0", t, worse[0], 9042), ("V2Db_s0", b, worse[1], 9043)):
        wj(f"{out}/anticopy/A185_{r}/imag/RESULT_IMAG_s{sd}.json", imag(s, ci, 0.5, w_))
        wj(f"{out}/anticopy_r1/A185_{r}/R1_RESULT.json", {"pass": True})
    # comparators: ADD184's arms (reads folder of ADD184) and ADD182's U2D10_s0, never re-read
    if v2t is not None:
        wj(f"{a184}/anticopy/A184_V2T_s0/imag/RESULT_IMAG_s9040.json", imag(v2t[0], list(v2t[1]), 0.5))
    wj(f"{a184}/anticopy/A184_V2Tb_s0/imag/RESULT_IMAG_s9041.json", imag(v2tb[0], list(v2tb[1]), 0.5))
    wj(f"{a182}/anticopy/A182_U2D10_s0/imag/RESULT_IMAG_s9038.json", imag(0.314, [0.2, 0.4], 0.5))
    for lab, v in (("A185_V2D_s0", cs_t), ("A185_V2Db_s0", cs_b), ("A157_C0R0_s0", 0.169), ("A157_C0R0b_s0", c0b_ceiling)):
        if v is not None:
            wj(f"{out}/ceiling/{lab}/READER_CEILING_L2.json", {"lead_gap": {"reader_ceiling_slope": v}})
    # families
    if fam_on:
        pairs, bar3 = {}, {}
        for pair, fam in (("V2D-C0R0", fam_t or {}), ("V2Db-C0R0b", fam_b or {})):
            pairs[pair] = {"cells": {k: {"D": fam.get(k, -0.001), "interval": [0, 0], "separated_worse": k in fam} for k in CELLS}}
            bar3[pair] = {"bar3": "FAIL" if fam else "PASS", "separated_worse_cells": sorted(fam)}
        fl = FLOOR_D if floor is None else floor
        wj(f"{out}/fam/read/acfam_a185/READ_ACFAM.json", {"bar3": {"ADD185": {"pairs": bar3}}, "pairs": pairs, "floor": {"cells": {k: {"D": d, "separated_worse": False} for k, d in fl.items()}}})
    # build
    pf = f"{probe}/PROBE180_U2_RH_s0.pt"
    os.makedirs(probe, exist_ok=True)
    open(pf, "wb").write(b"synthetic probe bytes")
    sha = hashlib.sha256(open(pf, "rb").read()).hexdigest()
    wj(f"{probe}/U2PROBE180_s0.json", {"norm_w_probe180_U2": 12.4, "probe_sha256": sha})
    wstr = "@@FILL_W_V@@" if placeholder_w else (wstr_file or "1.44987e-05")
    wj(f"{base}/PROBES_ADD185.json", {"probes": {"V2D_s0": sha, "V2Db_s0": sha}, "w": {"V2D_s0": wstr, "V2Db_s0": wstr}, "w_rule": "x3_of_add184", "w_parent_add184": "4.8329e-06", "w_factor": 3,
                                      "level": {"V2D_s0": 2, "V2Db_s0": 2}, "target": {"V2D_s0": "vector", "V2Db_s0": "vector"}})
    for r in ("V2D_s0", "V2Db_s0"):
        d = f"{runs}/A185_{r}"
        wj(f"{d}/selfcheck.json", selfcheck(r, W3, sha, bad=(break_run == r)))
        wj(f"{d}/PASS.json", {"PASS": True, "run": r, "argv_sha256": "ab", "probe_sha256": sha})
        wj(f"{d}/RUN_RECORD.json", {"run": r, "argv_sha256": "ab"})
        train_log(f"{d}/train_log.jsonl", par_new)
    train_log(f"{runs}/A184_V2T_s0/train_log.jsonl", par_v2t, perp0=0.2)
    train_log(f"{runs}/A184_V2Tb_s0/train_log.jsonl", par_v2t, perp0=0.2)
    if argvs:
        wj(f"{runs}/A185_V2D_s0/argv.json", {"argv": argv_of("1.44987e-05" if argvs != "bad_w" else "9e-06", "0", "/o/V2D")})
        wj(f"{runs}/A185_V2Db_s0/argv.json", {"argv": argv_of("1.44987e-05", "100" if argvs != "bad_seed" else "7", "/o/V2Db")})
        wj(f"{runs}/A184_V2T_s0/argv.json", {"argv": argv_of("4.8329e-06", "0", "/o/V2T")})
    if own_slope is not None:
        wj(f"{out}/beside/OWN_PROBE_READ_A185.json", {"arms": {"V2D_s0|U2": {"own_probe_slope": own_slope, "ci": [own_slope - 0.1, own_slope + 0.1]}}})
    return base


def patch(monkeypatch, base):
    for k, v in (("OUT", f"{base}/out"), ("REUSED", f"{base}/reused"), ("A179", f"{base}/a179"), ("A182D", f"{base}/a182"), ("A184D", f"{base}/a184"), ("RUNS", f"{base}/runs"), ("PROBE_DIR", f"{base}/probe"),
                 ("PROBES_JSON", f"{base}/PROBES_ADD185.json"), ("ADD155", f"{base}/ADD155.json"), ("PROBE_SHA_PREFIX", ""), ("ADAM_SAT_JSON", "")):
        monkeypatch.setattr(A, k, v)
    monkeypatch.setattr(A, "load_probe", lambda p: {"b": 0.0, "meta": {"base_sha256": B.RH_SHA, "probe_form": "u_response_direction"}, "w": FakeW(12.4)})


def run(tmp, monkeypatch, **kw):
    base = world(tmp, **kw)
    patch(monkeypatch, base)
    assert A.main() == 0
    return json.load(open(f"{base}/out/RESULT_A185.json", encoding="utf-8"))


def names(r):
    return r["names"]["V2D_s0"], r["names"]["V2Db_s0"], r["card_name"]


def test_clean_world_reads_pass_and_carry(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch)
    assert names(r) == (P + "PASS", P + "PASS", P + "CARRY")
    assert r["controls"]["ALL_PASS_per_arm"] == {"V2D_s0": True, "V2Db_s0": True}
    assert r["controls"]["C0R0b_s0_ceiling"]["c_star_L2_k5"] == 0.17
    assert r["bars"]["V2D_s0"]["control"] == "C0R0_s0" and r["bars"]["V2Db_s0"]["control"] == "C0R0b_s0"            # each arm against its OWN-seed control
    assert abs(r["bars"]["V2Db_s0"]["bar4"]["diff_X_minus_control"] - (0.2 + 0.709)) < 1e-9
    assert r["bars"]["V2D_s0"]["bar4"]["floor"] == 0.257 and r["W_V"] == 1.44987e-05 and r["W_V_ADD184"] == 4.8329e-06
    assert abs(r["still_short_inputs"]["shift_v2d_over_v2t"] - (0.2 + 0.189)) < 1e-12 and r["still_short_inputs"]["par_last_v2d"] == 0.05 and r["still_short_inputs"]["par_last_v2t"] == 0.10
    assert abs(r["shift_over_own_control_beside"]["V2D_s0"] - 1.166) < 1e-9 and abs(r["required_shift_for_s_over_cstar_0p5_beside"]["V2D_s0"] - (0.1 + 0.966)) < 1e-9
    assert r["seed100_baseline_first"] is False
    assert set(r["V2D_s0_minus_ADD184_and_ADD182_beside"]) == {"V2D_s0_minus_V2T_s0", "V2Db_s0_minus_V2Tb_s0", "V2D_s0_minus_U2D10_s0"} and all(r["V2D_s0_minus_ADD184_and_ADD182_beside"].values())
    assert r["V2D_s0_minus_ADD184_and_ADD182_beside"]["V2D_s0_minus_V2T_s0"]["A4"][A.K2]["slope_diff"] == 0.2 + 0.189
    assert set(r["A3_L2_k15_lead_gap_beside"]) >= {"V2D_s0", "V2Db_s0", "C0R0_s0", "V2T_s0", "U2D30_s0"} and r["A3_L2_k15_lead_gap_beside"]["V2T_s0"]["skill"] == 0.1
    assert r["mechanism_train_log_prediction_beside"] == {"par_last_sixth_below_V2T_s0": True, "perp_last_sixth_below_V2T_s0": True}


def test_wrong_w_in_the_file_reads_invalid(tmp_path, monkeypatch):
    for i, w in enumerate(("4.8329e-06", "1.66717e-05", "9.6658e-06", "1.4499e-05")):                       # ADD184's own W, the scalar twin's, x2, a mis-rounded x3
        r = run(tmp_path / str(i), monkeypatch, wstr_file=w)
        assert names(r) == (P + "INVALID", P + "INVALID", P + "INVALID"), w
        assert r["controls"]["build"]["V2D_s0"]["probes_json_W_equals_3x_parent_rounded"] is False
    r = run(tmp_path / "ph", monkeypatch, placeholder_w=True)
    assert names(r) == (P + "INVALID", P + "INVALID", P + "INVALID") and r["controls"]["build"]["V2D_s0"]["probes_json_W_not_placeholder"] is False


def test_broken_control_reads_invalid(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch, break_run="V2D_s0")                       # grad_abs_sum_elsewhere != 0 on one arm
    assert r["controls"]["run"]["V2D_s0"]["grad_abs_sum_elsewhere_exactly_zero"] is False
    assert names(r) == (P + "INVALID", P + "PASS", P + "INVALID")
    r = run(tmp_path / "a", monkeypatch, break_run="V2Db_s0")
    assert names(r) == (P + "PASS", P + "INVALID", P + "INVALID")


def test_unread_c0r0b_ceiling_leaves_the_control_undecided(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch, c0b_ceiling=None)
    assert r["names"]["V2Db_s0"].startswith("PENDING") and r["card_name"].startswith("PENDING") and r["names"]["V2D_s0"] == P + "PASS"


def test_replicated_cost_needs_the_same_cell_at_both_seeds(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, fam_t={LON: 0.02}, fam_b={LON: 0.02})
    assert names(r) == (P + "FAIL-COST", P + "FAIL-COST", P + "FAIL-COST-REPL") and r["card_name_detail"]["replicated_costs"] == [LON]
    r = run(tmp_path / "b", monkeypatch, fam_t={LON: 0.02}, fam_b={TAC: 0.02})          # different cells at the two seeds: no replicated cost; D 0.02 vs floor |D| 0.0528 / 0.0395: inside
    assert names(r) == (P + "FAIL-COST", P + "FAIL-COST", P + "CARRY") and r["card_name_detail"]["replicated_costs"] == []


def test_single_seed_cost_outside_floor_and_unread_floor_cell(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, fam_t={LAT: 0.2})
    assert r["card_name"] == P + "FAIL-COST-FLOOR" and r["card_name_detail"]["single_costs_outside_floor"] == [LAT]
    r = run(tmp_path / "b", monkeypatch, fam_b={TAC: 0.001}, floor={LON: -0.0528, LAT: 0.01, STR: 0.0})        # the floor pair did not read TAC: outside the floor
    assert r["card_name"] == P + "FAIL-COST-FLOOR" and r["card_name_detail"]["single_costs_outside_floor"] == [TAC]
    r = run(tmp_path / "c", monkeypatch, fam_b={TAC: 0.001})
    assert r["card_name"] == P + "CARRY"


def test_fail_level_low_over_unreplicated(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, worse=(True, False))
    assert names(r) == (P + "FAIL-LEVEL", P + "PASS", P + "FAIL-LEVEL")
    r = run(tmp_path / "b", monkeypatch, t=(0.05, (0.01, 0.09)))                           # s / c* = 0.25 < 0.5; shift over V2T_s0 = 0.239 > 0.10; bar 2 kept
    assert names(r) == (P + "FAIL-RESPONSE", P + "PASS", P + "LOW")
    r = run(tmp_path / "c", monkeypatch, t=(0.4, (0.3, 0.5)))                              # s / c* = 2.0
    assert names(r) == (P + "FAIL-RESPONSE-OVER", P + "PASS", P + "OVER")
    r = run(tmp_path / "d", monkeypatch, b=(0.05, (0.01, 0.09)))
    assert names(r) == (P + "PASS", P + "FAIL-RESPONSE", P + "UNREPLICATED")
    r = run(tmp_path / "e", monkeypatch, t=(-0.05, (-0.2, 0.1)))                           # ANY SIGN: s < 0 with shift over V2T_s0 0.139 > 0.10 -> LOW (no WRONG-SIGN card row); the arm carries the suffix
    assert names(r) == (P + "FAIL-RESPONSE-WRONG-SIGN", P + "PASS", P + "LOW")


def test_still_short_by_shift_or_by_par(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, t=(-0.09, (-0.15, -0.03)), v2t=(-0.189, (-0.26, -0.11)))     # shift 0.099 <= 0.10 -> STILL-SHORT, before every other row
    assert r["card_name"] == P + "STILL-SHORT" and abs(r["still_short_inputs"]["shift_v2d_over_v2t"] - 0.099) < 1e-12
    r = run(tmp_path / "b", monkeypatch, par_new=0.12, par_v2t=0.10)                                  # shift fine, par NOT below V2T_s0's
    assert r["card_name"] == P + "STILL-SHORT" and r["mechanism_train_log_prediction_beside"]["par_last_sixth_below_V2T_s0"] is False
    r = run(tmp_path / "c", monkeypatch, par_new=0.10, par_v2t=0.10)                                  # equal: not below
    assert r["card_name"] == P + "STILL-SHORT"
    r = run(tmp_path / "d", monkeypatch, v2t=None)                                                    # ADD184's V2T_s0 imag absent: shift unread, the par clause alone does not fire -> PENDING, never CARRY
    assert r["card_name"].startswith("PENDING (STILL-SHORT") and r["names"]["V2D_s0"] == P + "PASS"


def test_seed100_baseline_said_first(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch, b=(0.46, (0.4, 0.5)), cs_b=1.0)                      # V2Db_s0 fails bar 1 only (ratio 0.46), its shift 1.169 >= V2D_s0's 1.166
    assert names(r) == (P + "PASS", P + "FAIL-RESPONSE", P + "UNREPLICATED") and r["seed100_baseline_first"] is True
    v = open(f"{A.OUT}/VERDICT_A185.md", encoding="utf-8").read()
    assert v.splitlines()[2].startswith("**SEED-100 BASELINE") and "name does not change" in v.splitlines()[2]
    assert v.splitlines()[0].startswith("# ADD185 ACTCONS-V2D verdict")


def test_pending_without_families_or_ceiling(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, fam_on=False)
    assert r["card_name"].startswith("PENDING") and r["names"]["V2D_s0"].startswith("PENDING")
    r = run(tmp_path / "b", monkeypatch, cs_t=None)
    assert r["names"]["V2D_s0"].startswith("PENDING")


def test_beside_items(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch, own_slope=-0.2)
    assert r["co_movement_beside"] == "SUPPORTED"
    assert r["orthogonal_fall_beside"]["read"] is True and r["orthogonal_fall_beside"]["met"] is True
    assert r["c0r0b_s0_bar2_state_beside"]["worse_than_copy"] is False
    assert r["mechanism_prediction_beside"].startswith("NOT READ")
    sp = r["train_log_split_beside"]
    assert sp["V2D_s0"]["act_cons_par"]["last_sixth"] == 0.05 and sp["V2T_s0"]["act_cons_par"]["last_sixth"] == 0.10 and sp["V2Tb_s0"]["act_cons_perp"]["read"] is True
    assert sp["card_values_of_V2T_s0_check"]["agree_2dp_or_2pct"] is False                     # the synthetic V2T log is not ADD184's real one (3.10 / 6.97)


def test_argv_controls(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, argvs="good")
    c = r["controls"]["argv_V2D_vs_V2Db_and_vs_ADD184_V2T"]
    assert c["pass"] is True and c["seed_pair"]["pass"] is True and c["vs_ADD184_V2T_s0"]["pass"] is True and names(r)[2] == P + "CARRY"
    r = run(tmp_path / "b", monkeypatch, argvs="bad_seed")
    assert r["controls"]["argv_V2D_vs_V2Db_and_vs_ADD184_V2T"]["seed_pair"]["pass"] is False and r["card_name"] == P + "INVALID"
    r = run(tmp_path / "c", monkeypatch, argvs="bad_w")                                         # W of V2D_s0's argv is not 1.44987e-05
    assert r["controls"]["argv_V2D_vs_V2Db_and_vs_ADD184_V2T"]["vs_ADD184_V2T_s0"]["pass"] is False and r["card_name"] == P + "INVALID"
    r = run(tmp_path / "d", monkeypatch)                                                         # no argv files: undecided, the chain's render control is the record
    assert r["controls"]["argv_V2D_vs_V2Db_and_vs_ADD184_V2T"]["pass"] is None and names(r)[2] == P + "CARRY"
