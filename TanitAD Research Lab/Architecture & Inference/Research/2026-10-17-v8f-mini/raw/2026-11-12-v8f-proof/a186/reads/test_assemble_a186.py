"""synthetic-input tests of assemble_a186.py (ADD186): a planted world of files (no real read) is written per test, assemble_a186.main() runs on it, and the names are read back from RESULT_A186.json.
Hit: the four-run map and pseudo seeds, own-seed ADD185 controls (a pod control is never one), the floor rule max(0.257, |floor pair|) with the floor pair reproducing 0.26269572813650954 and ADD185's V2DB_s0 slope 0.04937208485189093 (two reader
controls), the per-dose names, the nine card names, the headway gate (read ONLY when controls.ALL_PASS is true), and PLANTED FAULTS (swapped doses, swapped seeds, wrong control, a pod control, a wrong W, a broken control run, a failed headway control)
that must read differently from the correct code."""
import hashlib, importlib.util, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("assemble_a186", os.path.join(HERE, "assemble_a186.py"))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
B = A.B
C = A.C
P = C.PREFIX
LON, LAT, TAC, STR = "LONGITUDINAL:along_mae_m", "LATERAL:cross_mae_m", "TACTICAL:ade_tac_m", "STRATEGIC:pos_30m_tick3"
CELLS = [LON, LAT, TAC, STR]
FLOOR_D = {LON: -0.0528, LAT: 0.01, TAC: -0.0395, STR: 0.0}
K_L1 = B.K_A4_L1
A3_KEYS = ["L1|k5|speed", "L1|k5|lead_gap", "L1|k10|lead_gap", "L2|k5|lead_gap", "L2|k15|lead_gap", "L2|k15|speed"]
BETA_NORM = 1.0 / A.W_NORM
SEEDS = {"V2E_s0": 9050, "V2Eb_s0": 9051, "V2F_s0": 9052, "V2Fb_s0": 9053}
WSTR = {"V2E_s0": "4.34961e-05", "V2Eb_s0": "4.34961e-05", "V2F_s0": "2.51125e-05", "V2Fb_s0": "2.51125e-05"}
C0 = (-0.9785989758090675, (-1.08, -0.88))            # ADD185's C0R0B_s0 (A4 L2 k5 slope, ci)
C0B = (-1.241294703945577, (-1.34, -1.14))            # ADD185's C0R0Bb_s0: floor pair |D| 0.26269572813650954
V2DB = (0.04937208485189093, (-0.002, 0.099))         # ADD185's V2DB_s0
GOOD = (0.2, (0.1, 0.3))                              # an arm at s / c* 1.18 (c* 0.169)
POD_C0, POD_C0B = (-0.966, (-1.1, -0.8)), (-0.709, (-0.85, -0.6))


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
    return {"A3": a3(worse, worse_speed), "A4": {A.K2: {"slope": s, "ci": list(ci)}, K_L1: {"slope": s_l1, "ci": [s_l1 - 0.1, s_l1 + 0.1]}}, "controls": {"c9_zero_offset_maxabs": {"x": 0.0}}, "seed": 1}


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


def train_log(path, par, n=12):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for i in range(n):
            f.write(json.dumps({"step": i, "act_cons": 0.1, "act_cons_n": 8, "act_cons_par": par, "act_cons_perp": 0.06 * (1.0 - 0.06 * i)}) + "\n")


def argv_of(w, seed, out):
    return ["x", "--seed", seed, "--out", out, "--lr", "1e-4", "--w-act-cons", w, "--act-cons-target", "vector"]


ARMS = ("V2E_s0", "V2Eb_s0", "V2F_s0", "V2Fb_s0")
PAIRS = {"V2E_s0": "V2E-C0R0B", "V2Eb_s0": "V2Eb-C0R0Bb", "V2F_s0": "V2F-C0R0B", "V2Fb_s0": "V2Fb-C0R0Bb"}


def world(tmp, arms=None, cs=None, c0=C0, c0b=C0B, v2db=V2DB, pod_c0=POD_C0, pod_c0b=POD_C0B, worse=None, worse_speed=None, fam=None, floor=None, break_run=None, c0b_ceiling=0.17027958614785915,
          fam_on=True, wstr_file=None, placeholder_w=False, hw=True, argvs=None, built_w=None):
    """write a world. arms = {run: (slope, ci)} of the four new runs (default GOOD); cs = {run: c*}; c0 / c0b / v2db = ADD185's reused controls; pod_* = the banked POD arms (reader controls only); worse / worse_speed = {run: True} bar 2 failures;
    fam = {run: {cell: D}} cells separated worse (other cells -0.001); floor = {cell: D}; hw = True / False / None (ALL_PASS true / false / file absent)."""
    base = str(tmp)
    out, a185, reused, a179, runs, probe = (f"{base}/{n}" for n in ("out", "a185", "reused", "a179", "runs", "probe"))
    arms = dict({a: GOOD for a in ARMS}, **(arms or {}))
    cs = dict({a: 0.169 for a in ARMS}, **(cs or {}))
    worse, worse_speed, fam = worse or {}, worse_speed or {}, fam or {}
    wj(f"{reused}/anticopy/A157_C0R0_s0/imag/RESULT_IMAG_s9019.json", imag(pod_c0[0], list(pod_c0[1]), -1.0))
    wj(f"{reused}/anticopy/A157_C0R0b_s0/imag/RESULT_IMAG_s9027.json", imag(pod_c0b[0], list(pod_c0b[1]), -0.578))
    wj(f"{reused}/RESULT_A157.json", {"floor": {"A4_L1_slope_abs_C0R0b_minus_C0R0_s0": abs(-0.578 - -1.0), "A4_L2_slope_abs_C0R0b_minus_C0R0_s0": abs(pod_c0b[0] - pod_c0[0])}})
    wj(f"{a179}/RESULT_A179.json", {"bar5": {"NEG3_s0_slope": -1.305, "C0R0_s0_slope": -0.966}, "reader_ceilings_c_star_lead_gap_L2_k5": {"A157_C0R0_s0": 0.169}})
    wj(f"{a179}/anticopy/A179_NEG3_s0/imag/RESULT_IMAG_s9030.json", imag(-1.305, [-1.4, -1.2], -1.2))
    r3 = imag(-0.5, [-0.6, -0.4], -0.5)
    wj(f"{out}/anticopy/r3/imag/RESULT_IMAG_s9008.json", r3)
    wj(f"{base}/ADD155.json", r3)
    for r in ARMS:
        s, ci = arms[r]
        wj(f"{out}/anticopy/A186_{r}/imag/RESULT_IMAG_s{SEEDS[r]}.json", imag(s, ci, 0.5, worse.get(r, False), worse_speed.get(r, False)))
        wj(f"{out}/anticopy_r1/A186_{r}/R1_RESULT.json", {"pass": True})
        if cs[r] is not None:
            wj(f"{out}/ceiling/A186_{r}/READER_CEILING_L2.json", {"lead_gap": {"reader_ceiling_slope": cs[r]}})
    wj(f"{a185}/anticopy/A185B2_C0R0B_s0/imag/RESULT_IMAG_s9047.json", imag(c0[0], list(c0[1]), -1.0))
    wj(f"{a185}/anticopy/A185B2_C0R0Bb_s0/imag/RESULT_IMAG_s9048.json", imag(c0b[0], list(c0b[1]), -0.578))
    wj(f"{a185}/anticopy/A185B2_V2DB_s0/imag/RESULT_IMAG_s9042.json", imag(v2db[0], list(v2db[1]), 0.5))
    for lab, v in (("A185B2_C0R0B_s0", 0.1694), ("A185B2_C0R0Bb_s0", 0.1688)):
        wj(f"{a185}/ceiling/{lab}/READER_CEILING_L2.json", {"lead_gap": {"reader_ceiling_slope": v}})
    for lab, v in (("A157_C0R0_s0", 0.169), ("A157_C0R0b_s0", c0b_ceiling)):
        if v is not None:
            wj(f"{out}/ceiling/{lab}/READER_CEILING_L2.json", {"lead_gap": {"reader_ceiling_slope": v}})
    if fam_on:
        pairs, bar3 = {}, {}
        for r in ARMS:
            f = fam.get(r, {})
            pairs[PAIRS[r]] = {"cells": {k: {"D": f.get(k, -0.001), "interval": [0, 0], "separated_worse": k in f} for k in CELLS}}
            bar3[PAIRS[r]] = {"bar3": "FAIL" if f else "PASS", "separated_worse_cells": sorted(f)}
        fl = FLOOR_D if floor is None else floor
        wj(f"{out}/fam/read/acfam_a186/READ_ACFAM.json", {"bar3": {"ADD186": {"pairs": bar3}}, "pairs": pairs, "floor": {"cells": {k: {"D": d, "separated_worse": False} for k, d in fl.items()}}})
    if hw is not None:
        ctl = {"h1_identity": {"PASS": True}, "h4_alignment": {"PASS": hw}, "h6_same_windows": {"PASS": True}, "ALL_PASS": bool(hw)}
        wj(f"{out}/fam/read/hw2_a186/RESULT_HEADWAY.json", {"controls": ctl, "pairs": {"AC_V2EX_minus_AC_CTRB": {"seeds_read": [0, 1], "cells": {"U": {"D": -0.0009, "A_lo": -0.005, "A_hi": 0.002, "verdict": "OPEN"}, "C": {"D": 0.0, "verdict": "OPEN"}}}}})
    pf = f"{probe}/PROBE180_U2_RH_s0.pt"
    os.makedirs(probe, exist_ok=True)
    open(pf, "wb").write(b"synthetic probe bytes")
    sha = hashlib.sha256(open(pf, "rb").read()).hexdigest()
    wj(f"{probe}/U2PROBE180_s0.json", {"norm_w_probe180_U2": 12.4, "probe_sha256": sha})
    ws = {r: ("@@FILL_W_V@@" if placeholder_w else (wstr_file or WSTR[r])) for r in ARMS}
    wj(f"{base}/PROBES_A186.json", {"probes": {r: sha for r in ARMS}, "w": ws, "w_rule": A.W_RULE_NAME, "w_parent_add184": "4.8329e-06", "w_factor": {"E": 9, "F": 5.196152422706632}})
    for r in ARMS:
        d = f"{runs}/A186_{r}"
        wj(f"{d}/selfcheck.json", selfcheck((built_w or {}).get(r, float(WSTR[r])), sha, bad=(break_run == r)))
        wj(f"{d}/PASS.json", {"PASS": True, "run": r, "argv_sha256": "ab", "probe_sha256": sha})
        wj(f"{d}/RUN_RECORD.json", {"run": r, "argv_sha256": "ab"})
        train_log(f"{d}/train_log.jsonl", 0.05)
    train_log(f"{runs}/A185B2_V2DB_s0/train_log.jsonl", 1.796)
    if argvs:
        wj(f"{runs}/A185B2_V2DB_s0/argv.json", {"argv": argv_of("1.44987e-05", "0", "/o/V2DB")})
        for r, sd in (("V2E_s0", "0"), ("V2Eb_s0", "100"), ("V2F_s0", "0"), ("V2Fb_s0", "100")):
            sd = {"bad_seed": "7"}.get(argvs, sd) if r == "V2Eb_s0" else sd
            w = "9e-06" if (argvs == "bad_w" and r == "V2F_s0") else WSTR[r]
            wj(f"{runs}/A186_{r}/argv.json", {"argv": argv_of(w, sd, "/o/" + r)})
    return base


def patch(monkeypatch, base):
    for k, v in (("OUT", f"{base}/out"), ("A185", f"{base}/a185"), ("REUSED", f"{base}/reused"), ("A179", f"{base}/a179"), ("RUNS", f"{base}/runs"), ("PROBE_DIR", f"{base}/probe"),
                 ("PROBES_JSON", f"{base}/PROBES_A186.json"), ("ADD155", f"{base}/ADD155.json"), ("PROBE_SHA_PREFIX", ""), ("ADAM_SAT_JSON", "")):
        monkeypatch.setattr(A, k, v)
    monkeypatch.setattr(A, "load_probe", lambda p: {"b": 0.0, "meta": {"base_sha256": B.RH_SHA, "probe_form": "u_response_direction"}, "w": FakeW(12.4)})


def run(tmp, monkeypatch, **kw):
    base = world(tmp, **kw)
    patch(monkeypatch, base)
    assert A.main() == 0
    return json.load(open(f"{base}/out/RESULT_A186.json", encoding="utf-8"))


def dn(r):
    return r["doses"]["E"]["name"], r["doses"]["F"]["name"], r["card_name"]


def verdict():
    return open(f"{A.OUT}/VERDICT_A186.md", encoding="utf-8").read()


# ---------------------------------------------------------------- the clean world and the maps
def test_clean_world_reads_carry_on_both_doses_lower_dose_is_the_candidate(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch)
    assert dn(r) == ("ACTCONS-V2E-CARRY", "ACTCONS-V2F-CARRY", P + "CARRY") and r["card_name_detail"]["candidate_dose"] == "F" and r["card_name_detail"]["row"] == 2
    assert r["names"] == {a: "ACTCONS-V2%s-PASS" % A.DOSE_OF[a] for a in ARMS}
    assert r["controls"]["ALL_PASS_per_arm"] == {a: True for a in ARMS}
    for a in ARMS:
        assert r["bars"][a]["control"] == A.CTL[a] and r["bars"][a]["family_pair"] == PAIRS[a]
        assert r["bars"][a]["bar4"]["floor"] == 0.26269572813650954
    assert r["bars"]["V2Eb_s0"]["control"] == "C0R0Bb_s0" and r["bars"]["V2F_s0"]["control"] == "C0R0B_s0"
    assert abs(r["bars"]["V2E_s0"]["bar4"]["diff_X_minus_control"] - (0.2 + 0.9785989758090675)) < 1e-9
    assert r["controls"]["reuse"]["pass"] is True and r["bar4_floor_rule"]["floor_pair_abs"] == 0.26269572813650954
    assert r["W"] == {"E": 4.34961e-05, "F": 2.51125e-05} and r["W_V_ADD184"] == 4.8329e-06
    assert r["headway_beside"]["status"] == "read" and "AC_V2EX_minus_AC_CTRB" in r["headway_beside"]["pairs"]
    assert r["train_log_split_beside"]["par_last_sixth_below_V2DB_s0_beside"] == {a: True for a in ARMS}
    assert set(r["A3_L2_k15_lead_gap_beside"]) >= set(ARMS) | {"C0R0B_s0", "C0R0Bb_s0", "V2DB_s0"}
    assert "STILL-SHORT" not in json.dumps(r["card_name_detail"]) and r["machine_stamp"].startswith("box 2")
    v = verdict().splitlines()
    assert v[0].startswith("# ADD186 ACTCONS-V2EF verdict") and "headway" in verdict() and "read" in verdict()


def test_pseudo_seed_map_and_pairs():
    assert [A.SEED("A186_" + r) for r in ARMS] == [9050, 9051, 9052, 9053] and A.SEED("A185B2_C0R0B_s0") == 9047 and A.SEED("A185B2_C0R0Bb_s0") == 9048 and A.SEED("A185B2_V2DB_s0") == 9042
    assert A.CTL == {"V2E_s0": "C0R0B_s0", "V2Eb_s0": "C0R0Bb_s0", "V2F_s0": "C0R0B_s0", "V2Fb_s0": "C0R0Bb_s0"} and A.PAIR == PAIRS
    assert A.DOSE_OF == {"V2E_s0": "E", "V2Eb_s0": "E", "V2F_s0": "F", "V2Fb_s0": "F"} and A.W_CARD == {"E": "4.34961e-05", "F": "2.51125e-05"}


def test_the_controls_are_read_from_adds185_files_never_written(tmp_path, monkeypatch):
    base = world(tmp_path)
    patch(monkeypatch, base)
    before = {os.path.join(d, f): os.path.getmtime(os.path.join(d, f)) for d, _, fs in os.walk(f"{base}/a185") for f in fs}
    assert A.main() == 0
    after = {os.path.join(d, f): os.path.getmtime(os.path.join(d, f)) for d, _, fs in os.walk(f"{base}/a185") for f in fs}
    assert before == after and not any("A186" in p for p in after)


# ---------------------------------------------------------------- the two reader controls of this card
def test_floor_pair_and_v2db_slope_reproduce_or_the_card_is_invalid(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, c0b=(-1.2413, (-1.34, -1.14)))                       # the floor pair moves: not 0.26269572813650954
    assert r["controls"]["reuse"]["floor_pair"]["pass"] is False and dn(r)[2] == P + "INVALID"
    r = run(tmp_path / "b", monkeypatch, v2db=(0.0494, (-0.002, 0.099)))                      # ADD185's V2DB_s0 slope read differently
    assert r["controls"]["reuse"]["ADD185_V2DB_s0_slope"]["pass"] is False and dn(r)[2] == P + "INVALID"
    r = run(tmp_path / "c", monkeypatch, c0=(-0.9785989758090675 + 1e-10, (-1.08, -0.88)))     # inside 1e-9 on the floor pair
    assert r["controls"]["reuse"]["floor_pair"]["pass"] is True


def test_swapped_control_files_are_caught_by_the_reproduction(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch, c0=C0B, c0b=C0)                                             # the two ADD185 controls swapped: the pair difference is the same, the V2DB-slope and the arms' shifts are not
    assert r["controls"]["reuse"]["floor_pair"]["pass"] is True                                 # |D| is symmetric: the floor pair alone cannot see a swap
    assert abs(r["bars"]["V2E_s0"]["bar4"]["diff_X_minus_control"] - (0.2 + 1.241294703945577)) < 1e-9          # the arm reads the other control: the shift moved (planted fault is visible)
    assert r["bars"]["V2E_s0"]["bar4"]["diff_X_minus_control"] != 0.2 + 0.9785989758090675


# ---------------------------------------------------------------- W, broken controls
def test_wrong_w_in_the_file_reads_invalid(tmp_path, monkeypatch):
    for i, w in enumerate(("4.8329e-06", "1.44987e-05", "2.51126e-05", "4.3496e-05")):               # ADD184's W, ADD185's W, a mis-rounded F, a mis-rounded E
        r = run(tmp_path / str(i), monkeypatch, wstr_file=w)
        assert dn(r)[2] == P + "INVALID" and r["controls"]["ALL_PASS_per_arm"] == {a: False for a in ARMS}, w
    r = run(tmp_path / "ph", monkeypatch, placeholder_w=True)
    assert dn(r)[2] == P + "INVALID" and r["controls"]["build"]["V2E_s0"]["probes_json_W_not_placeholder"] is False


def test_swapped_doses_in_the_w_file_read_invalid(tmp_path, monkeypatch):
    base = world(tmp_path)
    pj = json.load(open(f"{base}/PROBES_A186.json"))
    pj["w"] = {"V2E_s0": "2.51125e-05", "V2Eb_s0": "2.51125e-05", "V2F_s0": "4.34961e-05", "V2Fb_s0": "4.34961e-05"}
    wj(f"{base}/PROBES_A186.json", pj)
    patch(monkeypatch, base)
    assert A.main() == 0
    r = json.load(open(f"{base}/out/RESULT_A186.json", encoding="utf-8"))
    assert dn(r)[2] == P + "INVALID" and r["controls"]["build"]["V2E_s0"]["probes_json_W_equals_dose_card_literal"] is False


def test_trained_with_the_other_doses_w_reads_invalid(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch, built_w={"V2F_s0": 4.34961e-05, "V2Fb_s0": 4.34961e-05})        # the selfcheck says the F arms trained at the E dose
    assert r["controls"]["run"]["V2F_s0"]["w_act_cons_equals_dose_factor_x_W_V"] is False and r["doses"]["F"]["name"] == "ACTCONS-V2F-INVALID" and dn(r)[2] == P + "INVALID"
    r = run(tmp_path / "b", monkeypatch, built_w={"V2Fb_s0": 2.5e-05})                              # the twins carry unequal W
    assert r["controls"]["W_equal_per_dose"]["F"] is False and dn(r)[2] == P + "INVALID"


def test_broken_control_run_reads_invalid_for_its_dose(tmp_path, monkeypatch):
    r = run(tmp_path, monkeypatch, break_run="V2F_s0")                                             # grad_abs_sum_elsewhere != 0 on one arm
    assert r["controls"]["run"]["V2F_s0"]["grad_abs_sum_elsewhere_exactly_zero"] is False
    assert r["doses"]["F"]["name"] == "ACTCONS-V2F-INVALID" and r["doses"]["E"]["name"] == "ACTCONS-V2E-CARRY" and r["card_name"] == P + "INVALID"       # row 1 before row 2


def test_reader_controls_on_the_pod_dumps_stay(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, c0b_ceiling=None)                                         # the POD C0R0b_s0 ceiling unread: the seed-100 arms are undecided
    assert r["names"]["V2Eb_s0"].startswith("PENDING") and r["card_name"].startswith("PENDING") and r["names"]["V2E_s0"] == "ACTCONS-V2E-PASS"
    r = run(tmp_path / "b", monkeypatch, c0b_ceiling=0.1712)
    assert r["controls"]["C0R0b_s0_ceiling"]["pass"] is False and dn(r)[2] == P + "INVALID"
    base = world(tmp_path / "c")
    wj(f"{base}/out/ceiling/A157_C0R0_s0/READER_CEILING_L2.json", {"lead_gap": {"reader_ceiling_slope": 0.2}})          # the pod C0R0_s0 reads 0.2 instead of 0.169
    patch(monkeypatch, base)
    assert A.main() == 0
    r = json.load(open(f"{base}/out/RESULT_A186.json", encoding="utf-8"))
    assert r["controls"]["ceiling"]["pass"] is False and dn(r)[2] == P + "INVALID"
    base = world(tmp_path / "d")                                                                   # NEG3 must drop below C0R0_s0 by more than 0.257
    wj(f"{base}/a179/RESULT_A179.json", {"bar5": {"NEG3_s0_slope": -1.0, "C0R0_s0_slope": -0.966}, "reader_ceilings_c_star_lead_gap_L2_k5": {"A157_C0R0_s0": 0.169}})
    wj(f"{base}/a179/anticopy/A179_NEG3_s0/imag/RESULT_IMAG_s9030.json", imag(-1.0, [-1.1, -0.9], -1.0))
    patch(monkeypatch, base)
    assert A.main() == 0
    assert dn(json.load(open(f"{base}/out/RESULT_A186.json", encoding="utf-8")))[2] == P + "INVALID"


# ---------------------------------------------------------------- the card rows through the real assembler
def test_low_low_reads_row_8_and_bracketed_row_5_over_row_6(tmp_path, monkeypatch):
    low = (0.05, (0.01, 0.09))                              # s / c* 0.30
    r = run(tmp_path / "a", monkeypatch, arms={"V2E_s0": low, "V2F_s0": low})
    assert dn(r) == ("ACTCONS-V2E-LOW", "ACTCONS-V2F-LOW", P + "LOW") and r["card_name_detail"]["row"] == 8
    over = (0.4, (0.3, 0.5))                                # s / c* 2.37
    r = run(tmp_path / "b", monkeypatch, arms={"V2E_s0": over, "V2F_s0": low})
    assert dn(r) == ("ACTCONS-V2E-OVER", "ACTCONS-V2F-LOW", P + "BRACKETED") and r["card_name_detail"]["next_lever"].startswith("dose at the geometric mean, 3.30499e-05")
    r = run(tmp_path / "c", monkeypatch, arms={"V2E_s0": low, "V2F_s0": over})
    assert dn(r)[2] == P + "OVER" and r["card_name_detail"]["next_lever"].startswith("dose at the geometric mean of x3 and x3 sqrt(3), 1.90814e-05")
    r = run(tmp_path / "d", monkeypatch, arms={"V2E_s0": over, "V2F_s0": over})
    assert dn(r)[2] == P + "OVER"


def test_level_row_reads_the_failing_cell(tmp_path, monkeypatch):
    low = (0.05, (0.01, 0.09))
    r = run(tmp_path / "a", monkeypatch, worse={"V2E_s0": True}, arms={"V2F_s0": low})              # lead_gap L2 k5 worse than copy at dose E; F reads LOW
    assert dn(r)[2] == P + "LEVEL" and r["card_name_detail"]["row"] == 7 and r["card_name_detail"]["failing_cell_is_speed"] is False
    assert r["card_name_detail"]["next_lever_resolved"].startswith("the vector target on the R1 rollout recipe (--wm-rollout-k 10 7 3) at dose E")
    r = run(tmp_path / "b", monkeypatch, worse_speed={"V2F_s0": True}, arms={"V2E_s0": low, "V2F_s0": low})
    assert dn(r)[2] == P + "LEVEL" and r["card_name_detail"]["failing_cell_is_speed"] is True and r["card_name_detail"]["next_lever_resolved"].startswith("two-regressor target")


def test_third_seed_cost_and_unreplicated_rows(tmp_path, monkeypatch):
    low = (0.05, (0.01, 0.09))
    r = run(tmp_path / "a", monkeypatch, arms={"V2Eb_s0": low})                                    # E: seed 0 passes, seed 100 short
    assert dn(r) == ("ACTCONS-V2E-UNREPLICATED", "ACTCONS-V2F-CARRY", P + "CARRY")                 # the CARRY of F comes first (row 2)
    r = run(tmp_path / "b", monkeypatch, arms={"V2Eb_s0": low, "V2Fb_s0": low})
    assert dn(r)[2] == P + "THIRD-SEED" and r["card_name_detail"]["candidate_dose"] == "F"
    r = run(tmp_path / "c", monkeypatch, fam={"V2E_s0": {LON: 0.02}, "V2Eb_s0": {LON: 0.02}})
    assert r["doses"]["E"]["name"] == "ACTCONS-V2E-FAIL-COST-REPL" and dn(r)[2] == P + "CARRY"        # F carries
    r = run(tmp_path / "d", monkeypatch, fam={"V2E_s0": {LON: 0.02}, "V2Eb_s0": {LON: 0.02}}, arms={"V2F_s0": (0.05, (0.01, 0.09))})
    assert dn(r)[2] == P + "COST-REPL" and r["card_name_detail"]["candidate_dose"] == "E"


def test_pending_without_families_or_ceiling(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, fam_on=False)
    assert r["card_name"].startswith("PENDING") and r["doses"]["E"]["pending"] and r["doses"]["F"]["pending"]
    r = run(tmp_path / "b", monkeypatch, cs={"V2E_s0": None})
    assert r["names"]["V2E_s0"].startswith("PENDING") and r["card_name"].startswith("PENDING")


# ---------------------------------------------------------------- headway gate
def test_headway_prints_read_only_when_all_controls_pass(tmp_path, monkeypatch, capsys):
    r = run(tmp_path / "a", monkeypatch, hw=False)
    st = r["headway_beside"]["status"]
    assert st == "NOT READ (control failed: h4_alignment)" and r["headway_beside"]["pairs"] is None and st != "read"
    assert "NOT READ (control failed: h4_alignment)" in verdict() and "headway: NOT READ (control failed: h4_alignment)" in capsys.readouterr().out
    r = run(tmp_path / "b", monkeypatch, hw=None)
    assert r["headway_beside"]["status"].startswith("not read")
    assert A.headway_status({"controls": {"h1": {"PASS": True}}, "pairs": {"x": {}}})["status"] == "NOT READ (control failed: ALL_PASS is not true)"      # a controls block without ALL_PASS never reads
    assert A.headway_status({"controls": {"ALL_PASS": False, "h2": {"PASS": False}}})["status"] == "NOT READ (control failed: h2)"
    assert A.headway_status({"pairs": {"x": {}}})["status"] == "NOT READ (control failed: no controls block)"
    assert A.headway_status({"controls": {"ALL_PASS": True}, "pairs": {}})["status"] == "read"
    assert A.headway_status({"controls": {"ALL_PASS": "yes"}})["status"].startswith("NOT READ")        # only the boolean True reads
    r = run(tmp_path / "c", monkeypatch, hw=False)
    assert dn(r)[2] == P + "CARRY"                                                                  # beside: it decides no name


# ---------------------------------------------------------------- argv controls
def test_argv_controls(tmp_path, monkeypatch):
    r = run(tmp_path / "a", monkeypatch, argvs="good")
    c = r["controls"]["argv"]
    assert c["pass"] is True and c["seed_pair_E"]["pass"] and c["seed_pair_F"]["pass"] and c["dose_step"]["pass"] and dn(r)[2] == P + "CARRY"
    r = run(tmp_path / "b", monkeypatch, argvs="bad_seed")
    assert r["controls"]["argv"]["seed_pair_E"]["pass"] is False and dn(r)[2] == P + "INVALID"
    r = run(tmp_path / "c", monkeypatch, argvs="bad_w")
    assert r["controls"]["argv"]["dose_step"]["pass"] is False and dn(r)[2] == P + "INVALID"
    r = run(tmp_path / "d", monkeypatch)
    assert r["controls"]["argv"]["pass"] is None and dn(r)[2] == P + "CARRY"


# ---------------------------------------------------------------- the bar 4 floor rule
def test_bar4_floor_is_the_larger_of_the_constant_and_the_floor_pair():
    assert C.bar4_floor(-1.241294703945577, -0.9785989758090675) == 0.26269572813650954
    assert C.bar4_floor(-0.75, -0.95) == 0.257 and abs(C.bar4_floor(-0.55, -0.95) - 0.40) < 1e-12 and C.bar4_floor(-0.95, None) is None


def test_bar4_floor_unread_pends_never_defaults(tmp_path, monkeypatch):
    base = world(tmp_path)
    os.remove(f"{base}/a185/anticopy/A185B2_C0R0Bb_s0/imag/RESULT_IMAG_s9048.json")
    patch(monkeypatch, base)
    assert A.main() == 0
    r = json.load(open(f"{base}/out/RESULT_A186.json", encoding="utf-8"))
    assert r["bars"]["V2E_s0"]["bar4"]["floor"] is None and r["bars"]["V2E_s0"]["bar4"]["pass"] is None and r["controls"]["reuse"]["pass"] is None
    assert r["card_name"].startswith("PENDING") or r["names"]["V2E_s0"].startswith("PENDING")


# ---------------------------------------------------------------- planted mutations: each must read DIFFERENTLY from the correct code
def _controls_read_correctly(tmp, monkeypatch):
    r = run(tmp, monkeypatch, c0=(-0.60, (-0.7, -0.5)), c0b=(-0.34, (-0.44, -0.24)), v2db=V2DB)      # controls far from the pod controls (-0.966 / -0.709): a mix-up shows
    return bool(r["bars"]["V2E_s0"]["control"] == "C0R0B_s0" and abs(r["bars"]["V2E_s0"]["bar4"]["diff_X_minus_control"] - (0.2 + 0.60)) < 1e-9
                and r["bars"]["V2Eb_s0"]["control"] == "C0R0Bb_s0" and abs(r["bars"]["V2Eb_s0"]["bar4"]["diff_X_minus_control"] - (0.2 + 0.34)) < 1e-9
                and r["bars"]["V2F_s0"]["control"] == "C0R0B_s0" and r["bars"]["V2Fb_s0"]["control"] == "C0R0Bb_s0")


def test_the_correct_code_passes_the_probe(tmp_path, monkeypatch):
    assert _controls_read_correctly(tmp_path, monkeypatch)


def test_mutation_swapped_seeds_goes_red(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "CTL", {"V2E_s0": "C0R0Bb_s0", "V2Eb_s0": "C0R0B_s0", "V2F_s0": "C0R0Bb_s0", "V2Fb_s0": "C0R0B_s0"})
    assert _controls_read_correctly(tmp_path, monkeypatch) is False


def test_mutation_wrong_control_one_arm_goes_red(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "CTL", dict(A.CTL, V2F_s0="C0R0Bb_s0"))
    assert _controls_read_correctly(tmp_path, monkeypatch) is False


def test_mutation_pod_control_as_the_control_goes_red(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "CTL", {"V2E_s0": "C0R0_s0", "V2Eb_s0": "C0R0b_s0", "V2F_s0": "C0R0_s0", "V2Fb_s0": "C0R0b_s0"})
    assert _controls_read_correctly(tmp_path, monkeypatch) is False


def test_mutation_swapped_doses_goes_red(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "DOSE_OF", {"V2E_s0": "F", "V2Eb_s0": "F", "V2F_s0": "E", "V2Fb_s0": "E"})
    monkeypatch.setattr(C, "ARMS", {"E": ("V2F_s0", "V2Fb_s0"), "F": ("V2E_s0", "V2Eb_s0")})
    r = run(tmp_path, monkeypatch)
    assert r["controls"]["ALL_PASS_per_arm"] != {a: True for a in ARMS}                          # the W of each dose does not match its arms: the build and run controls fail
    assert dn(r)[2] == P + "INVALID"


def test_mutation_wrong_floor_rule_goes_red(tmp_path, monkeypatch):
    def reads(tmp):
        r = run(tmp, monkeypatch, c0=(-0.95, (-1.05, -0.85)), c0b=(-0.55, (-0.65, -0.45)), v2db=V2DB)
        return r["bars"]["V2E_s0"]["bar4"]["floor"]
    monkeypatch.setattr(C, "bar4_floor", lambda hi, lo: 0.257)
    assert reads(tmp_path) == 0.257                                                                  # the constant alone ignores a 0.40 floor pair: it reads differently from the correct code (0.40)
    monkeypatch.undo()
    assert abs(run(tmp_path / "x", monkeypatch, c0=(-0.95, (-1.05, -0.85)), c0b=(-0.55, (-0.65, -0.45)))["bars"]["V2E_s0"]["bar4"]["floor"] - 0.40) < 1e-9


def test_the_assembler_never_names_still_short():
    assert "still_short" not in open(os.path.join(HERE, "assemble_a186.py")).read().lower() and "def still_short" not in open(os.path.join(HERE, "card_a186.py")).read()
