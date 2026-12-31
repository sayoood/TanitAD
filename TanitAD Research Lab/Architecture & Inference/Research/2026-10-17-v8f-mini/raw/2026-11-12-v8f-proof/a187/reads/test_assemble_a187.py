"""synthetic-input tests of assemble_a187.py (ADD187): a planted world of files (no real read) is written per test, assemble_a187.main() runs on it, and the names are read back from RESULT_A187.json.
Hit: the three-arm map and pseudo seeds, own-seed controls (a pod control is never one), the floor rule max(0.26270, largest control-pair |difference|), the seven card names on the real file path, the committed lever resolved from ADD186's x9 outcome,
the control verdicts (ADD186's arms from RESULT_A186.json, the new arms recomputed), the argv audit (seed and out only), the tree / cache binding, the headway gate, the beside items, and PLANTED FAULTS (swapped controls, a wrong W, a third argv difference,
another tree sha, a failed parent control, a failed reader control) that must read differently from the correct code."""
import hashlib, importlib.util, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("assemble_a187", os.path.join(HERE, "assemble_a187.py"))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
B = A.B
C = A.C
P = C.PREFIX
ARMS = list(C.ARMS)
LON, LAT, TAC, STR = "LONGITUDINAL:along_mae_m", "LATERAL:cross_mae_m", "TACTICAL:ade_tac_m", "STRATEGIC:pos_30m_tick3"
CELLS = [LON, LAT, TAC, STR]
FLOOR_ABS = {LON: 0.0528, LAT: 0.01, TAC: 0.0395, STR: 0.24}
A3_KEYS = ["L1|k5|speed", "L1|k5|lead_gap", "L1|k10|lead_gap", "L2|k5|lead_gap", "L2|k15|lead_gap", "L2|k15|speed"]
BETA_NORM = 1.0 / A.W_NORM
SEEDS = {"V2F_s0": 9052, "V2Fb_s0": 9053, "V2Fc_s0": 9054, "C0R0Bc_s0": 9055}
W = "2.51125e-05"
C0 = (-0.9785989758090675, (-1.08, -0.88))            # ADD185's C0R0B_s0 (A4 L2 k5 slope, ci)
C0B = (-1.241294703945577, (-1.34, -1.14))            # ADD185's C0R0Bb_s0: floor pair |D| 0.26269572813650954
C0C = (-1.10, (-1.2, -1.0))                           # C0R0Bc_s0 of this card
V2DB = (0.04937208485189093, (-0.002, 0.099))         # ADD185's V2DB_s0
GOOD = (0.2, (0.1, 0.3))                              # an arm at s / c* 1.18 (c* 0.169)
POD_C0, POD_C0B = (-0.966, (-1.1, -0.8)), (-0.709, (-0.85, -0.6))
PAIRS = {"V2F_s0": "V2F-C0R0B", "V2Fb_s0": "V2Fb-C0R0Bb", "V2Fc_s0": "V2Fc-C0R0Bc"}
CTLP = ["CTL C0R0Bb-C0R0B", "CTL C0R0Bc-C0R0B", "CTL C0R0Bc-C0R0Bb"]


def wj(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f)


def a3(worse_l2k5=False, worse_speed=False):
    d = {k: {"skill": 0.1, "ci": [1.0, 5.0], "oracle_r2": 0.5} for k in A3_KEYS}
    if worse_l2k5:
        d["L2|k5|lead_gap"] = {"skill": -0.3, "ci": [-9.0, -3.0], "oracle_r2": 0.5}
    if worse_speed:
        d["L1|k5|speed"] = {"skill": -0.3, "ci": [-9.0, -3.0], "oracle_r2": 0.5}
    return d


def imag(s, ci, s_l1, worse=False, worse_speed=False):
    return {"A3": a3(worse, worse_speed), "A4": {A.K2: {"slope": s, "ci": list(ci)}, B.K_A4_L1: {"slope": s_l1, "ci": [s_l1 - 0.1, s_l1 + 0.1]}}, "controls": {"c9_zero_offset_maxabs": {"x": 0.0}}, "seed": 0}


class FakeW:
    def __init__(self, n):
        self.n = n

    def double(self):
        return self

    def norm(self):
        return self.n


def selfcheck(w, sha, bad=False):
    return {"declared_vs_built": "PASS", "live": {"pass": True, "terms": {"loss": 1.0, "act_cons": 0.1}, "missing_terms": [], "unexpected_terms": []},
            "levers": {"dagger_p": 0.0, "init_ckpt": {"sha256": B.RH_SHA, "n_mismatch_after_load": 0, "applied": True}, "w_act_cons": w, "act_cons_probe_sha256": sha, "act_cons_target": "vector"},
            "act_cons_probe": {"n_valid": 10, "grad_abs_sum_elsewhere": (1e-3 if bad else 0.0), "control_all_invalid_term": 0.0, "control_all_invalid_has_graph": False, "pass": True, "grad_norm_predictor_L2": 1.0,
                               "grad_norm_macro_L2": 1.0, "grad_norm_act_embed": 1.0, "target": "vector", "par": 0.05, "perp": 0.06, "term": 0.1},
            "act_cons": {"level": 2, "l2_k": 5, "target": "vector", "eps_m": 1e-6, "probe_form": "u_response_direction", "beta_norm": BETA_NORM}}


def control_selfcheck(bad=False, lever=False):
    lv = {"dagger_p": 0.0, "init_ckpt": {"sha256": B.RH_SHA, "n_mismatch_after_load": 0, "applied": True}}
    if lever:
        lv["w_act_cons"] = 2.51125e-05          # a control that carries the lever is not a control
    return {"declared_vs_built": "FAIL" if bad else "PASS", "live": {"pass": True}, "levers": lv}


def train_log(path, n=12):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for i in range(n):
            f.write(json.dumps({"step": i, "act_cons": 0.1, "act_cons_n": 8, "act_cons_par": 0.05, "act_cons_perp": 0.06}) + "\n")


def argv_of(w, seed, out):
    return ["x", "--seed", seed, "--out", out, "--lr", "1e-4", "--w-act-cons", w, "--act-cons-target", "vector"]


def r186_file(card="ACTCONS-V2EF-THIRD-SEED", cand="F", x9=((True, []), (True, [])), allpass=(True, True)):
    return {"card_name": card, "card_name_detail": {"candidate_dose": cand, "row": 3},
            "bars": {a: {"bar2": {"pass": p, "failing_cells": fc}} for a, (p, fc) in zip(("V2E_s0", "V2Eb_s0"), x9)},
            "controls": {"ALL_PASS_per_arm": {"V2E_s0": True, "V2Eb_s0": True, "V2F_s0": allpass[0], "V2Fb_s0": allpass[1]}}}


def world(tmp, arms=None, ctl=None, cs=None, worse=None, worse_speed=None, fam=None, fam_complete=None, ctl_fam=None, floor_abs=None, fam_on=True, hw=True, argvs="ok", built_w=None, break_run=None,
          r186=True, r186_obj=None, c0b_ceiling=0.17027958614785915, bad_tree=False, bad_ctl_record=False, ctl_lever=False, r1_pass=True, probes_w=W, pooled=True, v2db=V2DB, pod_ceiling=0.169):
    """write a world. arms = {run: (slope, ci)} of V2F_s0 / V2Fb_s0 / V2Fc_s0 (default GOOD); ctl = {control: (slope, ci)}; cs = {run: c*}; worse = {run: True} bar 2 failures;
    fam = {run: {cell: D}} cells separated worse in the arm's pair; fam_complete = {run: bool}; ctl_fam = {control pair: {cell: D}}; hw = True / False / None (ALL_PASS true / false / file absent)."""
    base = str(tmp)
    out, a186, a185, reused, a179, runs, probe = (f"{base}/{n}" for n in ("out", "a186", "a185", "reused", "a179", "runs", "probe"))
    arms = dict({a: GOOD for a in ARMS}, **(arms or {}))
    ctl = dict({"C0R0B_s0": C0, "C0R0Bb_s0": C0B, "C0R0Bc_s0": C0C}, **(ctl or {}))
    cs = dict({a: 0.169 for a in ARMS}, **(cs or {}))
    worse, worse_speed, fam = worse or {}, worse_speed or {}, fam or {}
    wj(f"{reused}/anticopy/A157_C0R0_s0/imag/RESULT_IMAG_s9019.json", imag(POD_C0[0], list(POD_C0[1]), -1.0))
    wj(f"{reused}/anticopy/A157_C0R0b_s0/imag/RESULT_IMAG_s9027.json", imag(POD_C0B[0], list(POD_C0B[1]), -0.578))
    wj(f"{reused}/RESULT_A157.json", {"floor": {"A4_L1_slope_abs_C0R0b_minus_C0R0_s0": abs(-0.578 - -1.0), "A4_L2_slope_abs_C0R0b_minus_C0R0_s0": abs(POD_C0B[0] - POD_C0[0])}})
    wj(f"{a179}/RESULT_A179.json", {"bar5": {"NEG3_s0_slope": -1.305, "C0R0_s0_slope": -0.966}, "reader_ceilings_c_star_lead_gap_L2_k5": {"A157_C0R0_s0": 0.169}})
    wj(f"{a179}/anticopy/A179_NEG3_s0/imag/RESULT_IMAG_s9030.json", imag(-1.305, [-1.4, -1.2], -1.2))
    r3 = imag(-0.5, [-0.6, -0.4], -0.5)
    wj(f"{a186}/anticopy/r3/imag/RESULT_IMAG_s9008.json", r3)
    wj(f"{base}/ADD155.json", r3)
    for r in ARMS:
        d = {"V2F_s0": a186, "V2Fb_s0": a186, "V2Fc_s0": out}[r]
        lab = A.LABEL[r]
        s, ci = arms[r]
        wj(f"{d}/anticopy/{lab}/imag/RESULT_IMAG_s{SEEDS[r]}.json", imag(s, ci, 0.5, worse.get(r, False), worse_speed.get(r, False)))
        if cs[r] is not None:
            wj(f"{d}/ceiling/{lab}/READER_CEILING_L2.json", {"lead_gap": {"reader_ceiling_slope": cs[r]}})
    for r, (s, ci) in ctl.items():
        d = out if r == "C0R0Bc_s0" else a185
        lab = A.LABEL[r]
        sd = {"C0R0B_s0": 9047, "C0R0Bb_s0": 9048, "C0R0Bc_s0": 9055}[r]
        wj(f"{d}/anticopy/{lab}/imag/RESULT_IMAG_s{sd}.json", imag(s, list(ci), -1.0))
        wj(f"{d}/ceiling/{lab}/READER_CEILING_L2.json", {"lead_gap": {"reader_ceiling_slope": 0.1694}})
    wj(f"{a185}/anticopy/A185B2_V2DB_s0/imag/RESULT_IMAG_s9042.json", imag(v2db[0], list(v2db[1]), 0.5))
    for lab, v in (("A157_C0R0_s0", pod_ceiling), ("A157_C0R0b_s0", c0b_ceiling)):
        if v is not None:
            wj(f"{a186}/ceiling/{lab}/READER_CEILING_L2.json", {"lead_gap": {"reader_ceiling_slope": v}})
    for r in ("V2Fc_s0", "C0R0Bc_s0"):
        wj(f"{out}/anticopy_r1/{A.LABEL[r]}/R1_RESULT.json", {"pass": r1_pass})
    if r186:
        wj(f"{a186}/RESULT_A186.json", r186_obj or r186_file())
    if fam_on:
        pairs, bar3 = {}, {}
        for r in ARMS:
            f = fam.get(r, {})
            comp = (fam_complete or {}).get(r, True)
            pairs[PAIRS[r]] = {"cells": {k: {"D": f.get(k, -0.001), "interval": [0, 0], "separated_worse": k in f} for k in CELLS}}
            bar3[PAIRS[r]] = {"bar3": "FAIL" if f else ("PASS" if comp else "INCOMPLETE"), "separated_worse_cells": sorted(f), "complete": comp, "family_status": {x: "READ" if comp else "NOT-READ" for x in ("LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC")}}
        for nm in CTLP:
            f = (ctl_fam or {}).get(nm, {})
            pairs[nm] = {"cells": {k: {"D": f.get(k, 0.0), "interval": [-1, 1], "separated_worse": False} for k in CELLS}}
        fl = FLOOR_ABS if floor_abs is None else floor_abs
        pool = {"status": "READ", "n_cells": len(CELLS), "n_separated_worse": 0, "family_status": {"STRATEGIC": "READ"}, "cells": {k: {"D": 0.01, "interval": [-0.1, 0.1], "per_seed": [0.1, -0.05, 0.0], "separated_worse": False, "module_verdict": "OPEN"} for k in CELLS}} if pooled else None
        doc = {"bar3": {"ADD187": {"pairs": bar3}}, "pairs": pairs, "floor": {"cells": {k: {"D": d, "max_abs_D": abs(d), "separated_worse": False} for k, d in fl.items()}, "control_pairs_read": CTLP, "complete": True}}
        if pool is not None:
            doc["pooled"] = pool
        wj(f"{out}/fam/read/acfam_a187/READ_ACFAM.json", doc)
    if hw is not None:
        ctlb = {"h1_identity": {"PASS": True}, "h4_alignment": {"PASS": hw}, "h6_same_windows": {"PASS": True}, "ALL_PASS": bool(hw)}
        wj(f"{out}/fam/read/hw3_a187/RESULT_HEADWAY.json", {"controls": ctlb, "pairs": {"AC_V2FX_minus_AC_CTRB": {"seeds_read": [0, 1, 2], "cells": {"U": {"D": -0.0009, "A_lo": -0.005, "A_hi": 0.002, "verdict": "OPEN"}, "C": {"D": 0.0, "verdict": "OPEN"}}}}})
    pf = f"{probe}/PROBE180_U2_RH_s0.pt"
    os.makedirs(probe, exist_ok=True)
    open(pf, "wb").write(b"synthetic probe bytes")
    sha = hashlib.sha256(open(pf, "rb").read()).hexdigest()
    wj(f"{probe}/U2PROBE180_s0.json", {"norm_w_probe180_U2": 12.4, "probe_sha256": sha})
    wj(f"{base}/PROBES_A187.json", {"probes": {"V2Fc_s0": sha}, "w": {"V2Fc_s0": probes_w}, "w_rule": A.W_RULE_NAME, "w_parent_add184": "4.8329e-06", "w_factor": {"E": 9, "F": 5.196152422706632}})
    tree = {"tree_manifest_sha256": "t1", "tree_key_shas": {"a": "1"}, "cache_manifest_sha256": "c1"}
    for lab, r in (("A186_V2F_s0", "V2F_s0"), ("A185B2_C0R0B_s0", "C0R0B_s0")):
        wj(f"{runs}/{lab}/PASS.json", dict(tree, PASS=True, run=r, argv_sha256="ab", probe_sha256=sha))
    d = f"{runs}/A187_V2Fc_s0"
    wj(f"{d}/selfcheck.json", selfcheck((built_w if built_w is not None else float(W)), sha, bad=(break_run == "V2Fc_s0")))
    wj(f"{d}/PASS.json", dict(tree, **({"tree_manifest_sha256": "other"} if bad_tree else {}), PASS=True, run="V2Fc_s0", argv_sha256="ab", probe_sha256=sha))
    wj(f"{d}/RUN_RECORD.json", {"run": "V2Fc_s0", "argv_sha256": "ab"})
    train_log(f"{d}/train_log.jsonl")
    d = f"{runs}/A187_C0R0Bc_s0"
    wj(f"{d}/selfcheck.json", control_selfcheck(bad=bad_ctl_record, lever=ctl_lever))
    wj(f"{d}/PASS.json", dict(tree, PASS=True, run="C0R0Bc_s0", argv_sha256="cd"))
    wj(f"{d}/RUN_RECORD.json", {"run": "C0R0Bc_s0", "argv_sha256": "cd"})
    if argvs is not None:
        for lab, w, sd in (("A186_V2F_s0", W, "0"), ("A186_V2Fb_s0", W, "100"), ("A187_V2Fc_s0", W, "200")):
            sd = {"bad_seed": "7"}.get(argvs, sd) if lab == "A187_V2Fc_s0" else sd
            wv = "9e-06" if (argvs == "bad_w" and lab == "A187_V2Fc_s0") else w
            av = argv_of(wv, sd, "/o/" + lab)
            if argvs == "third_diff" and lab == "A187_V2Fc_s0":
                av[av.index("--lr") + 1] = "2e-4"
            wj(f"{runs}/{lab}/argv.json", {"argv": av})
        for lab, sd in (("A185B2_C0R0B_s0", "0"), ("A185B2_C0R0Bb_s0", "100"), ("A187_C0R0Bc_s0", "200")):
            wj(f"{runs}/{lab}/argv.json", {"argv": ["x", "--seed", sd, "--out", "/o/" + lab, "--lr", "1e-4"]})
    return base


def patch(monkeypatch, base):
    for k, v in (("OUT", f"{base}/out"), ("A186", f"{base}/a186"), ("A185", f"{base}/a185"), ("REUSED", f"{base}/reused"), ("A179", f"{base}/a179"), ("RUNS", f"{base}/runs"), ("PROBE_DIR", f"{base}/probe"),
                 ("PROBES_JSON", f"{base}/PROBES_A187.json"), ("ADD155", f"{base}/ADD155.json"), ("PROBE_SHA_PREFIX", "")):
        monkeypatch.setattr(A, k, v)
    monkeypatch.setattr(A, "load_probe", lambda p: {"b": 0.0, "meta": {"base_sha256": B.RH_SHA, "probe_form": "u_response_direction"}, "w": FakeW(12.4)})


def run(tmp, monkeypatch, **kw):
    base = world(tmp, **kw)
    patch(monkeypatch, base)
    assert A.main() == 0
    return json.load(open(f"{base}/out/RESULT_A187.json", encoding="utf-8"))


def verdict():
    return open(f"{A.OUT}/VERDICT_A187.md", encoding="utf-8").read()


# ---------------------------------------------------------------- the clean world and the maps
def test_clean_world_reads_carry_on_three_seeds(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch, argvs="ok")
    assert r["card_name"] == P + "CARRY" and r["card_name_detail"]["row"] == 4 and r["card_name_detail"]["tallies"]["carry_seeds"] == [0, 100, 200]
    assert r["controls"]["ALL_PASS_per_arm"] == {a: True for a in ARMS}
    for a in ARMS:
        assert r["bars"][a]["control"] == A.CTL[a] and r["bars"][a]["family_pair"] == PAIRS[a] and r["bars"][a]["finetune_seed"] == C.FINETUNE_SEED[a]
        assert r["bars"][a]["bar4"]["floor"] == 0.26270
    assert r["bars"]["V2Fc_s0"]["control"] == "C0R0Bc_s0" and r["bars"]["V2Fb_s0"]["control"] == "C0R0Bb_s0" and r["bars"]["V2F_s0"]["control"] == "C0R0B_s0"
    assert abs(r["bars"]["V2Fc_s0"]["bar4"]["diff_X_minus_control"] - (0.2 + 1.10)) < 1e-9 and abs(r["bars"]["V2F_s0"]["bar4"]["diff_X_minus_control"] - (0.2 + 0.9785989758090675)) < 1e-9
    assert r["controls"]["reuse"]["pass"] is True and r["W"] == 2.51125e-05 and r["W_V_ADD184"] == 4.8329e-06
    assert r["headway_beside"]["status"] == "read" and "AC_V2FX_minus_AC_CTRB" in r["headway_beside"]["pairs"] and r["headway_beside"]["pairs"]["AC_V2FX_minus_AC_CTRB"]["seeds_read"] == [0, 1, 2]
    assert set(r["A3_L2_k15_skill_beside"]) == set(ARMS) and set(r["A3_L2_k15_skill_beside"]["V2Fc_s0"]) == {"control", "lead_gap", "speed"}
    assert r["A3_L2_k15_skill_beside"]["V2Fc_s0"]["lead_gap"]["skill_minus_control"] == 0.0
    assert r["machine_stamp"].startswith("box 2")
    v = verdict().splitlines()
    assert v[0].startswith("# ADD187 V2F3 verdict") and "PENDING until the RH_s1 / RH_s2 note reads" in verdict() and "STRATEGIC" in verdict()


def test_pseudo_seed_map_and_pairs():
    assert A.SEED("A187_V2Fc_s0") == 9054 and A.SEED("A187_C0R0Bc_s0") == 9055 and A.SEED("A186_V2F_s0") == 9052 and A.SEED("A186_V2Fb_s0") == 9053 and A.SEED("A185B2_C0R0B_s0") == 9047 and A.SEED("A185B2_C0R0Bb_s0") == 9048
    assert A.CTL == {"V2F_s0": "C0R0B_s0", "V2Fb_s0": "C0R0Bb_s0", "V2Fc_s0": "C0R0Bc_s0"} and A.PAIR == PAIRS
    assert A.imag_path("V2F_s0").replace("\\", "/").endswith("v8proof_reads_a186/anticopy/A186_V2F_s0/imag/RESULT_IMAG_s9052.json")
    assert A.imag_path("C0R0Bc_s0").replace("\\", "/").endswith("v8proof_reads_a187/anticopy/A187_C0R0Bc_s0/imag/RESULT_IMAG_s9055.json")
    assert A.imag_path("C0R0Bb_s0").replace("\\", "/").endswith("v8proof_reads_a185b2/anticopy/A185B2_C0R0Bb_s0/imag/RESULT_IMAG_s9048.json")
    assert A.ceiling_path("C0R0_s0").replace("\\", "/").endswith("v8proof_reads_a186/ceiling/A157_C0R0_s0/READER_CEILING_L2.json")          # the pod ceilings are the parents' finished files


def test_parents_are_read_never_written(tmp_path, monkeypatch):
    base = world(tmp_path, argvs="ok")
    patch(monkeypatch, base)
    snap = lambda: {os.path.join(d, f): os.path.getmtime(os.path.join(d, f)) for n in ("a186", "a185", "reused", "a179", "runs") for d, _, fs in os.walk(f"{base}/{n}") for f in fs}      # noqa: E731
    before = snap()
    assert A.main() == 0
    assert before == snap()


# ---------------------------------------------------------------- the card names on the real file path
def test_cost_repl_from_two_pairs_beats_everything(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch, fam={"V2F_s0": {STR: 0.7}, "V2Fc_s0": {STR: 0.5}}, worse={"V2F_s0": True, "V2Fb_s0": True})
    assert r["card_name"] == P + "COST-REPL" and r["card_name_detail"]["cost"]["replicated_cells"] == [STR]
    r = run(tmp_path / "b", monkeypatch, fam={"V2F_s0": {STR: 0.7}, "V2Fc_s0": {LON: 0.5}})                        # different cells: a single-seed cost each, listed beside, no replicated cost
    assert r["card_name"] == P + "CARRY"
    assert [x["cell"] for x in r["single_seed_costs_beside"]["V2F_s0"]] == [STR] and [x["cell"] for x in r["single_seed_costs_beside"]["V2Fc_s0"]] == [LON] and r["single_seed_costs_beside"]["V2Fb_s0"] == []
    assert r["single_seed_costs_beside"]["V2F_s0"][0]["floor_max_abs_D"] == 0.24 and "single-seed costs per arm" in verdict() and "PENDING until the RH_s1" in verdict()


def test_level_over_low_mixed(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, worse={"V2F_s0": True, "V2Fc_s0": True}, worse_speed={"V2F_s0": True})
    assert r["card_name"] == P + "LEVEL" and r["card_name_detail"]["tallies"]["bar2_fail_seeds"] == [0, 200] and r["card_name_detail"]["next_lever_resolved"].startswith(C.TWO_REG)
    r = run(tmp_path / "b", monkeypatch, worse={"V2Fb_s0": True, "V2Fc_s0": True})
    assert r["card_name"] == P + "LEVEL" and r["card_name_detail"]["next_lever_resolved"].startswith(C.REPLACE_LEVER)
    over = (0.9, (0.8, 1.0))                                                                                      # s / c* 5.3
    r = run(tmp_path / "c", monkeypatch, arms={"V2F_s0": over, "V2Fb_s0": over})
    assert r["card_name"] == P + "OVER" and r["card_name_detail"]["tallies"]["over_seeds"] == [0, 100]
    low = (0.02, (0.01, 0.03))                                                                                    # s / c* 0.12
    r = run(tmp_path / "d", monkeypatch, arms={"V2Fb_s0": low, "V2Fc_s0": low})
    assert r["card_name"] == P + "LOW" and r["card_name_detail"]["next_lever_resolved"].startswith(C.SPLIT)          # ADD186's x9 kept bar 2 on both seeds
    r = run(tmp_path / "e", monkeypatch, arms={"V2Fb_s0": low, "V2Fc_s0": low}, r186_obj=r186_file(x9=((False, ["L2|k5|lead_gap"]), (True, []))))
    assert r["card_name"] == P + "LOW" and r["card_name_detail"]["next_lever_resolved"].startswith(C.REPLACE_LEVER) and "at x9" in r["card_name_detail"]["next_lever_resolved"]
    r = run(tmp_path / "f", monkeypatch, arms={"V2Fb_s0": over, "V2Fc_s0": low})
    assert r["card_name"] == P + "MIXED"
    r = run(tmp_path / "g", monkeypatch, arms={a: (-0.5, (-0.6, -0.4)) for a in ARMS})                          # no response, lower bound below zero on every seed: bar 1 fails, no carry
    assert r["card_name"] in (P + "LOW", P + "MIXED") and r["bars"]["V2F_s0"]["flags_beside"]["wrong_sign"] is True


def test_x9_lever_is_not_resolved_without_adds186_result(tmp_path, monkeypatch):
    low = (0.02, (0.01, 0.03))
    r = run(tmp_path, monkeypatch, arms={"V2Fb_s0": low, "V2Fc_s0": low}, r186=False)
    assert r["card_name"].startswith("PENDING") and "row 1" in r["card_name"]                                     # ADD186's own controls are unread: PENDING, never a name


# ---------------------------------------------------------------- pending states
def test_unread_family_pair_or_missing_dump_is_pending_not_a_name(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, fam_complete={"V2Fc_s0": False, "V2Fb_s0": False})
    assert r["card_name"].startswith("PENDING (row 2")
    r = run(tmp_path / "b", monkeypatch, fam_on=False)
    assert r["card_name"].startswith("PENDING") and r["family_cells_beside"] == {a: None for a in ARMS}
    base = world(tmp_path / "c")
    os.remove(f"{base}/out/anticopy/A187_V2Fc_s0/imag/RESULT_IMAG_s9054.json")
    patch(monkeypatch, base)
    assert A.main() == 0
    r = json.load(open(f"{base}/out/RESULT_A187.json", encoding="utf-8"))
    assert r["card_name"].startswith("PENDING") and r["bars"]["V2Fc_s0"]["bar2"]["pass"] is None


# ---------------------------------------------------------------- the floor and the reader controls
def test_floor_is_the_largest_of_three_control_pairs(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch)
    assert r["bar4_floor_rule"]["floor_used"] == 0.26270 and r["bars"]["V2F_s0"]["bar4"]["floor"] == 0.26270
    r = run(tmp_path / "b", monkeypatch, ctl={"C0R0Bc_s0": (-0.4, (-0.5, -0.3))})                                  # the third control sets a larger pair: |-0.4 - -1.2413| = 0.84
    assert abs(r["bar4_floor_rule"]["floor_used"] - abs(-0.4 - C0B[0])) < 1e-12
    r = run(tmp_path / "c", monkeypatch, arms={"V2Fc_s0": (-0.3, (-0.2, -0.1))}, ctl={"C0R0Bc_s0": (-0.5, (-0.6, -0.4))})         # shift +0.2 against a floor of 0.7427 (|-0.5 - -1.2413|): bar 4 fails
    assert r["bars"]["V2Fc_s0"]["bar4"]["pass"] is False


def test_floor_pair_and_v2db_slope_reproduce_or_the_pair_is_invalid(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, ctl={"C0R0Bb_s0": (-1.2413, (-1.34, -1.14))})
    assert r["controls"]["reuse"]["floor_pair"]["pass"] is False and r["card_name"] == P + "INVALID"
    r = run(tmp_path / "b", monkeypatch, v2db=(0.0494, (-0.002, 0.099)))
    assert r["controls"]["reuse"]["ADD185_V2DB_s0_slope"]["pass"] is False and r["card_name"] == P + "INVALID"
    r = run(tmp_path / "c", monkeypatch, pod_ceiling=0.1693)                                                       # the pod control's c* moves: ADD179's 0.169 is not reproduced
    assert r["card_name"] == P + "INVALID"
    r = run(tmp_path / "d", monkeypatch, c0b_ceiling=0.1703)
    assert r["card_name"] == P + "INVALID"


def test_swapped_control_files_move_the_shifts(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch, ctl={"C0R0B_s0": C0B, "C0R0Bb_s0": C0})                                          # ADD185's two controls swapped
    assert r["bars"]["V2F_s0"]["bar4"]["diff_X_minus_control"] != 0.2 + 0.9785989758090675 and abs(r["bars"]["V2F_s0"]["bar4"]["diff_X_minus_control"] - (0.2 + 1.241294703945577)) < 1e-9


def test_failed_parent_control_or_failed_reader_control_reads_invalid(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, r186_obj=r186_file(allpass=(False, True)))
    assert r["card_name"] == P + "INVALID" and r["card_name_detail"]["row"] == 1
    r = run(tmp_path / "b", monkeypatch, r1_pass=False)
    assert r["card_name"] == P + "INVALID" and r["controls"]["reader"]["r1_copylast_exact_zero_per_run"] == {"V2Fc_s0": False, "C0R0Bc_s0": False}
    r = run(tmp_path / "c", monkeypatch, bad_ctl_record=True)
    assert r["card_name"] == P + "INVALID" and r["controls"]["run"]["C0R0Bc_s0"]["PASS"] is False
    r = run(tmp_path / "c2", monkeypatch, ctl_lever=True)
    assert r["card_name"] == P + "INVALID" and r["controls"]["run"]["C0R0Bc_s0"]["no_act_cons_lever_is_zero_or_absent"] is False
    r = run(tmp_path / "d", monkeypatch, break_run="V2Fc_s0")
    assert r["card_name"] == P + "INVALID" and r["controls"]["run"]["V2Fc_s0"]["grad_abs_sum_elsewhere_exactly_zero"] is False
    r = run(tmp_path / "e", monkeypatch, bad_tree=True)
    assert r["card_name"] == P + "INVALID" and r["controls"]["run"]["V2Fc_s0"]["PASS_binds_tree_and_cache_equal_to_ADD186_V2F_s0"] is False


def test_wrong_w_reads_invalid(tmp_path, monkeypatch):
    for i, w in enumerate(("4.8329e-06", "1.44987e-05", "2.51126e-05", "4.34961e-05")):                            # ADD184's W, ADD185's W, a mis-rounded F, the x9 W
        r = run(tmp_path / str(i), monkeypatch, probes_w=w)
        assert r["card_name"] == P + "INVALID" and r["controls"]["build_V2Fc_s0"]["PASS"] is False, w
    r = run(tmp_path / "built", monkeypatch, built_w=4.34961e-05)                                                  # the trainer built the x9 W
    assert r["card_name"] == P + "INVALID" and r["controls"]["run"]["V2Fc_s0"]["w_act_cons_equals_card_table"] is False
    r = run(tmp_path / "ph", monkeypatch, probes_w="@@FILL_W_V@@")
    assert r["card_name"] == P + "INVALID"


def test_argv_audit_seed_and_out_only(tmp_path, monkeypatch):
    r = run(tmp_path / "ok", monkeypatch, argvs="ok")
    assert r["controls"]["argv"]["pass"] is True and r["card_name"] == P + "CARRY"
    for i, kind in enumerate(("bad_seed", "bad_w", "third_diff")):
        r = run(tmp_path / str(i), monkeypatch, argvs=kind)
        assert r["controls"]["argv"]["pass"] is False and r["card_name"] == P + "INVALID", kind
    r = run(tmp_path / "absent", monkeypatch, argvs=None)                                                                    # no argv files: the chain's render control is the record, the pair is PENDING
    assert r["controls"]["argv"]["pass"] is None and r["card_name"].startswith("PENDING")


# ---------------------------------------------------------------- beside
def test_beside_items_are_carried_and_decide_no_name(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, argvs="ok", ctl_fam={"CTL C0R0Bb-C0R0B": {STR: 0.24}, "CTL C0R0Bc-C0R0B": {STR: -0.1}})
    assert r["pooled_family_cells_beside"]["status"] == "READ" and r["pooled_family_cells_beside"]["cells"][STR]["per_seed"] == [0.1, -0.05, 0.0]
    gp = r["control_pairs_goal_position_beside"]
    assert set(gp) == set(CTLP) and gp["CTL C0R0Bb-C0R0B"][STR]["D"] == 0.24 and gp["CTL C0R0Bc-C0R0B"][STR]["D"] == -0.1
    base = r["card_name"]
    r2 = run(tmp_path / "b", monkeypatch, argvs="ok", hw=False, pooled=False)                                      # a failed headway control, no pooled block: still the same name
    assert r2["card_name"] == base and r2["headway_beside"]["status"].startswith("NOT READ (control failed: h4_alignment)") and r2["pooled_family_cells_beside"]["status"].startswith("NOT READ")
    r3 = run(tmp_path / "c", monkeypatch, argvs="ok", hw=None)
    assert r3["headway_beside"]["status"].startswith("not read") and r3["card_name"] == base
    assert "NOT READ" in open(f"{A.OUT}/VERDICT_A187.md", encoding="utf-8").read() or "not read" in open(f"{A.OUT}/VERDICT_A187.md", encoding="utf-8").read()


def test_headway_gate_reads_only_when_controls_pass():
    h = A.headway_status
    assert h(None)["status"].startswith("not read")
    assert h({"controls": {"ALL_PASS": True}, "pairs": {}})["status"] == "read"
    for bad in ({"pairs": {}}, {"controls": {}, "pairs": {}}, {"controls": {"ALL_PASS": "yes"}}, {"controls": {"ALL_PASS": False, "h2": {"PASS": False}}}, {"controls": []}):
        assert h(bad)["status"].startswith("NOT READ") and h(bad)["pairs"] is None, bad
    assert "h2" in h({"controls": {"ALL_PASS": False, "h2": {"PASS": False}}})["status"]


def test_every_separated_worse_cell_is_listed_in_the_verdict(tmp_path, monkeypatch):
    run(tmp_path, monkeypatch, fam={"V2F_s0": {STR: 0.7063, LON: 0.3}, "V2Fb_s0": {TAC: 0.2}}, argvs="ok")
    v = verdict()
    for cell in (STR, LON, TAC):
        assert cell in v
    assert "V2F-C0R0B" in v and "2 of 4 cells separated worse" in v and "STRATEGIC" in v
    assert v.count("floor |D|") >= 3


def test_a_carry_is_marked_pending_and_a_fail_is_reported_as_written(tmp_path, monkeypatch):
    run(tmp_path, monkeypatch, argvs="ok")
    assert "single-base and one of two doses looked at" in verdict()
    r = run(tmp_path / "x", monkeypatch, argvs="ok", fam={"V2F_s0": {STR: 0.7}, "V2Fb_s0": {STR: 0.4}})
    assert r["card_name"] == P + "COST-REPL" and "COST-REPL" in open(f"{A.OUT}/VERDICT_A187.md", encoding="utf-8").read() and "PENDING until" not in open(f"{A.OUT}/VERDICT_A187.md", encoding="utf-8").read().split("\n\n")[1]
