"""synthetic-input tests of assemble_a184.py: a planted world of files (no real read) is written per test, assemble_a184.main() runs on it, and the names are read back from RESULT_A184.json.
Every per-arm name (PASS, INVALID, FAIL-COST, FAIL-LEVEL, FAIL-RESPONSE, -WRONG-SIGN, -OVER) and every card-level name the assembler can reach is hit; a deliberately broken control reads INVALID."""
import hashlib, importlib.util, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("assemble_a184", os.path.join(HERE, "assemble_a184.py"))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
B = A.B
P = "ACTCONS-V2-"
LON, LAT, TAC, STR = "LONGITUDINAL:along_mae_m", "LATERAL:cross_mae_m", "TACTICAL:ade_tac_m", "STRATEGIC:pos_30m_tick3"
CELLS = [LON, LAT, TAC, STR]
FLOOR_D = {LON: -0.0528, LAT: 0.01, TAC: -0.0395, STR: 0.0}
K_L1 = B.K_A4_L1
A3_KEYS = ["L1|k5|speed", "L1|k5|lead_gap", "L1|k10|lead_gap", "L2|k5|lead_gap", "L2|k15|lead_gap", "L2|k15|speed"]
MED = A.U2D30_W / 4.8329e-06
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


def world(tmp, t=GOOD, b=GOOD, cs_t=0.2, cs_b=0.2, worse=(False, False), fam_t=None, fam_b=None, floor=None, break_run=None, c0b_ceiling=0.17, fam_on=True, placeholder_w=False, own_slope=None):
    """write a world. t, b = (slope, ci) of V2T_s0 / V2Tb_s0; fam_t / fam_b = {cell: D} of the cells separated worse (every other cell reads -0.001); floor = {cell: D} of the floor pair (default: all four cells)"""
    base = str(tmp)
    out, reused, a179, a182, runs, probe = (f"{base}/{n}" for n in ("out", "reused", "a179", "a182", "runs", "probe"))
    wj(f"{reused}/anticopy/A157_C0R0_s0/imag/RESULT_IMAG_s9019.json", imag(-0.966, [-1.1, -0.8], -1.0))          # floors 0.257 (L2) and 0.422 (L1), the card constants
    wj(f"{reused}/anticopy/A157_C0R0b_s0/imag/RESULT_IMAG_s9027.json", imag(-0.709, [-0.85, -0.6], -0.578))
    wj(f"{reused}/RESULT_A157.json", {"floor": {"A4_L1_slope_abs_C0R0b_minus_C0R0_s0": abs(-0.578 - -1.0), "A4_L2_slope_abs_C0R0b_minus_C0R0_s0": abs(-0.709 - -0.966)}})
    wj(f"{a179}/RESULT_A179.json", {"bar5": {"NEG3_s0_slope": -1.305, "C0R0_s0_slope": -0.966}, "reader_ceilings_c_star_lead_gap_L2_k5": {"A157_C0R0_s0": 0.169}})
    wj(f"{a179}/anticopy/A179_NEG3_s0/imag/RESULT_IMAG_s9030.json", imag(-1.305, [-1.4, -1.2], -1.2))
    r3 = imag(-0.5, [-0.6, -0.4], -0.5)
    wj(f"{out}/anticopy/r3/imag/RESULT_IMAG_s9008.json", r3)
    wj(f"{base}/ADD155.json", r3)
    for r, (s, ci), w_, sd in (("V2T_s0", t, worse[0], 9040), ("V2Tb_s0", b, worse[1], 9041)):
        wj(f"{out}/anticopy/A184_{r}/imag/RESULT_IMAG_s{sd}.json", imag(s, ci, 0.5, w_))
        wj(f"{out}/anticopy_r1/A184_{r}/R1_RESULT.json", {"pass": True})
    for lab, v in (("A184_V2T_s0", cs_t), ("A184_V2Tb_s0", cs_b), ("A157_C0R0_s0", 0.169), ("A157_C0R0b_s0", c0b_ceiling)):
        if v is not None:
            wj(f"{out}/ceiling/{lab}/READER_CEILING_L2.json", {"lead_gap": {"reader_ceiling_slope": v}})
    # families
    if fam_on:
        pairs, bar3 = {}, {}
        for pair, fam in (("V2T-C0R0", fam_t or {}), ("V2Tb-C0R0b", fam_b or {})):
            pairs[pair] = {"cells": {k: {"D": fam.get(k, -0.001), "interval": [0, 0], "separated_worse": k in fam} for k in CELLS}}
            bar3[pair] = {"bar3": "FAIL" if fam else "PASS", "separated_worse_cells": sorted(fam)}
        fl = FLOOR_D if floor is None else floor
        wj(f"{out}/fam/read/acfam_a184/READ_ACFAM.json", {"bar3": {"ADD184": {"pairs": bar3}}, "pairs": pairs, "floor": {"cells": {k: {"D": d, "separated_worse": False} for k, d in fl.items()}}})
    # build
    pf = f"{probe}/PROBE180_U2_RH_s0.pt"
    os.makedirs(probe, exist_ok=True)
    open(pf, "wb").write(b"synthetic probe bytes")
    sha = hashlib.sha256(open(pf, "rb").read()).hexdigest()
    wj(f"{probe}/U2PROBE180_s0.json", {"norm_w_probe180_U2": 12.4, "probe_sha256": sha})
    rho = f"{base}/RHO_A184.json"
    wj(rho, {"median_rho": MED, "gate_pass": True})
    wstr = "@@FILL_W_V@@" if placeholder_w else f"{A.U2D30_W / MED:.6g}"
    wj(f"{base}/PROBES_ADD184.json", {"probes": {"V2T_s0": sha, "V2Tb_s0": sha}, "w": {"V2T_s0": wstr, "V2Tb_s0": wstr}, "w_rule": "rho", "rho_json_sha256": B.sha_file(rho),
                                      "level": {"V2T_s0": 2, "V2Tb_s0": 2}, "target": {"V2T_s0": "vector", "V2Tb_s0": "vector"}})
    w = float(f"{A.U2D30_W / MED:.6g}")
    for r in ("V2T_s0", "V2Tb_s0"):
        d = f"{runs}/A184_{r}"
        wj(f"{d}/selfcheck.json", selfcheck(r, w, sha, bad=(break_run == r)))
        wj(f"{d}/PASS.json", {"PASS": True, "run": r, "argv_sha256": "ab", "probe_sha256": sha})
        wj(f"{d}/RUN_RECORD.json", {"run": r, "argv_sha256": "ab"})
        os.makedirs(d, exist_ok=True)
        with open(f"{d}/train_log.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for i in range(12):
                f.write(json.dumps({"step": i, "act_cons": 0.1, "act_cons_n": 8, "act_cons_par": 0.05, "act_cons_perp": 0.06 * (1.0 - 0.06 * i)}) + "\n")
    if own_slope is not None:
        wj(f"{out}/beside/OWN_PROBE_READ_A184.json", {"arms": {"V2T_s0|U2": {"own_probe_slope": own_slope, "ci": [own_slope - 0.1, own_slope + 0.1]}}})
    return base


def run(tmp, monkeypatch, **kw):
    base = world(tmp, **kw)
    for k, v in (("OUT", f"{base}/out"), ("REUSED", f"{base}/reused"), ("A179", f"{base}/a179"), ("A182D", f"{base}/a182"), ("RUNS", f"{base}/runs"), ("PROBE_DIR", f"{base}/probe"),
                 ("PROBES_JSON", f"{base}/PROBES_ADD184.json"), ("RHO_JSON", f"{base}/RHO_A184.json"), ("ADD155", f"{base}/ADD155.json"), ("PROBE_SHA_PREFIX", ""), ("ADAM_SAT_JSON", "")):
        monkeypatch.setattr(A, k, v)
    monkeypatch.setattr(A, "load_probe", lambda p: {"b": 0.0, "meta": {"base_sha256": B.RH_SHA, "probe_form": "u_response_direction"}, "w": FakeW(12.4)})
    assert A.main() == 0
    return json.load(open(f"{base}/out/RESULT_A184.json", encoding="utf-8"))


def names(r):
    return r["names"]["V2T_s0"], r["names"]["V2Tb_s0"], r["card_name"]


def test_clean_world_reads_pass_and_carry(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch)
    assert names(r) == (P + "PASS", P + "PASS", P + "CARRY")
    assert r["controls"]["ALL_PASS_per_arm"] == {"V2T_s0": True, "V2Tb_s0": True}
    assert r["controls"]["C0R0b_s0_ceiling"]["c_star_L2_k5"] == 0.17
    assert r["bars"]["V2T_s0"]["control"] == "C0R0_s0" and r["bars"]["V2Tb_s0"]["control"] == "C0R0b_s0"            # each arm against its OWN-seed control
    assert abs(r["bars"]["V2Tb_s0"]["bar4"]["diff_X_minus_control"] - (0.2 + 0.709)) < 1e-9
    assert r["bars"]["V2T_s0"]["bar4"]["floor"] == 0.257 and r["W_V"] == 4.8329e-06


def test_broken_control_reads_invalid(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch, break_run="V2T_s0")                       # grad_abs_sum_elsewhere != 0 on one arm
    assert r["controls"]["run"]["V2T_s0"]["grad_abs_sum_elsewhere_exactly_zero"] is False
    assert names(r) == (P + "INVALID", P + "PASS", P + "INVALID")


def test_broken_control_other_arm_and_placeholder_w(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, break_run="V2Tb_s0")
    assert names(r) == (P + "PASS", P + "INVALID", P + "INVALID")
    r = run(tmp_path / "b", monkeypatch, placeholder_w=True)                 # an unfrozen W is a failed build control on both arms
    assert names(r) == (P + "INVALID", P + "INVALID", P + "INVALID") and r["controls"]["build"]["V2T_s0"]["probes_json_W_not_placeholder"] is False


def test_unread_c0r0b_ceiling_leaves_the_control_undecided(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch, c0b_ceiling=None)
    assert r["names"]["V2Tb_s0"].startswith("PENDING") and r["card_name"].startswith("PENDING") and r["names"]["V2T_s0"] == P + "PASS"


def test_replicated_cost_needs_the_same_cell_at_both_seeds(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, fam_t={LON: 0.02}, fam_b={LON: 0.02})
    assert names(r) == (P + "FAIL-COST", P + "FAIL-COST", P + "FAIL-COST-REPL") and r["card_name_detail"]["replicated_costs"] == [LON]
    r = run(tmp_path / "b", monkeypatch, fam_t={LON: 0.02}, fam_b={TAC: 0.02})          # different cells at the two seeds: no replicated cost; D 0.02 vs floor |D| 0.0528 / 0.0395: inside
    assert names(r) == (P + "FAIL-COST", P + "FAIL-COST", P + "CARRY") and r["card_name_detail"]["replicated_costs"] == []


def test_single_seed_cost_outside_floor_and_unread_floor_cell(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, fam_t={LAT: 0.2})                                # |D| 0.2 > floor 0.01
    assert r["card_name"] == P + "FAIL-COST-FLOOR" and r["card_name_detail"]["single_costs_outside_floor"] == [LAT]
    r = run(tmp_path / "b", monkeypatch, fam_b={TAC: 0.001}, floor={LON: -0.0528, LAT: 0.01, STR: 0.0})        # the floor pair did not read TAC: outside the floor
    assert r["card_name"] == P + "FAIL-COST-FLOOR" and r["card_name_detail"]["single_costs_outside_floor"] == [TAC]
    r = run(tmp_path / "c", monkeypatch, fam_b={TAC: 0.001})                                                    # same cost, floor cell read and |D| inside it
    assert r["card_name"] == P + "CARRY"


def test_fail_level_and_response_names(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, worse=(True, False))
    assert names(r) == (P + "FAIL-LEVEL", P + "PASS", P + "FAIL-LEVEL")
    r = run(tmp_path / "b", monkeypatch, t=(0.05, (0.01, 0.09)))                           # s / c* = 0.25 < 0.5, lower bound > 0, bar 2 kept
    assert names(r) == (P + "FAIL-RESPONSE", P + "PASS", P + "FAIL-RESPONSE-LOW")
    r = run(tmp_path / "c", monkeypatch, t=(0.4, (0.3, 0.5)))                              # s / c* = 2.0
    assert names(r) == (P + "FAIL-RESPONSE-OVER", P + "PASS", P + "OVER")
    r = run(tmp_path / "d", monkeypatch, b=(0.05, (0.01, 0.09)))
    assert names(r) == (P + "PASS", P + "FAIL-RESPONSE", P + "UNREPLICATED")


def test_slope_with_lower_bound_at_or_below_zero_fails_bar_1_not_unclassified(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, t=(0.02, (-0.1, 0.14)))                           # s >= 0, lower bound <= 0: FAIL-RESPONSE, no suffix
    assert names(r) == (P + "FAIL-RESPONSE", P + "PASS", P + "FAIL-RESPONSE") and r["bars"]["V2T_s0"]["bar1"]["pass"] is False
    r = run(tmp_path / "b", monkeypatch, t=(-0.05, (-0.2, 0.1)))                           # s < 0 on V2T_s0: the card's WRONG-SIGN row; the arm carries the suffix
    assert names(r) == (P + "FAIL-RESPONSE-WRONG-SIGN", P + "PASS", P + "WRONG-SIGN")
    r = run(tmp_path / "c", monkeypatch, t=(0.02, (-0.1, 0.14)), b=(-0.05, (-0.2, 0.1)))   # both fail on the bound; s < 0 on V2Tb adds the suffix at card level
    assert names(r) == (P + "FAIL-RESPONSE", P + "FAIL-RESPONSE-WRONG-SIGN", P + "FAIL-RESPONSE-WRONG-SIGN")
    assert "UNCLASSIFIED" not in r["card_name"]


def test_pending_without_families_or_ceiling(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, fam_on=False)                                     # no READ_ACFAM: never read as 'no replicated cost'
    assert r["card_name"].startswith("PENDING") and r["names"]["V2T_s0"].startswith("PENDING")
    r = run(tmp_path / "b", monkeypatch, cs_t=None)
    assert r["names"]["V2T_s0"].startswith("PENDING")


def test_beside_items(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch, own_slope=-0.2)
    assert r["co_movement_beside"] == "SUPPORTED"                                          # ratio 1.0 in band, own u-probe -0.2 above -0.517
    assert r["orthogonal_fall_beside"]["read"] is True and r["orthogonal_fall_beside"]["met"] is True
    assert r["c0r0b_s0_bar2_state_beside"]["worse_than_copy"] is False
    assert r["mechanism_prediction_beside"].startswith("NOT READ")


def test_argv_diff_beyond_seed_and_out_reads_invalid(tmp_path, monkeypatch):
    def hook(base):
        for r, sd in (("V2T_s0", "0"), ("V2Tb_s0", "100")):
            p = f"{base}/runs/A184_{r}/RUN_RECORD.json"
            d = json.load(open(p))
            d["argv"] = ["x", "--seed", sd, "--out", "/o/" + r, "--w-act-cons", "4.8329e-06" if r == "V2T_s0" else "9e-06"]
            wj(p, d)
    good = run(tmp_path / "a", monkeypatch)
    assert good["controls"]["argv_V2T_vs_V2Tb"]["pass"] is None
    base = world(tmp_path / "b")
    hook(base)
    for k, v in (("OUT", f"{base}/out"), ("REUSED", f"{base}/reused"), ("A179", f"{base}/a179"), ("A182D", f"{base}/a182"), ("RUNS", f"{base}/runs"), ("PROBE_DIR", f"{base}/probe"),
                 ("PROBES_JSON", f"{base}/PROBES_ADD184.json"), ("RHO_JSON", f"{base}/RHO_A184.json"), ("ADD155", f"{base}/ADD155.json"), ("PROBE_SHA_PREFIX", ""), ("ADAM_SAT_JSON", "")):
        monkeypatch.setattr(A, k, v)
    monkeypatch.setattr(A, "load_probe", lambda p: {"b": 0.0, "meta": {"base_sha256": B.RH_SHA, "probe_form": "u_response_direction"}, "w": FakeW(12.4)})
    assert A.main() == 0
    r = json.load(open(f"{base}/out/RESULT_A184.json", encoding="utf-8"))
    assert r["controls"]["argv_V2T_vs_V2Tb"]["pass"] is False and r["card_name"] == P + "INVALID"
