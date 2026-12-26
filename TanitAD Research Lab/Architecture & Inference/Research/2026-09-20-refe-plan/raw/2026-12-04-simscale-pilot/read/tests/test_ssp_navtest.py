"""SSPOOL navtest stage: CPU tests on the tiny REAL REFe + a fake planner (dry/dry_fixture.py), 20 tokens.  No GPU, no navtest, no network.

DELIBERATE-REGRESSION arms (each must turn its control RED): a swapped scorer (identity), a perturbed proposal (CTRL-DET), a wrong-step scorer set (CTRL-SCORER-SET), a broken L2 pick (CTRL-COMP, both device rules),
a table/CSV disagreement (CTRL-T c), a T-decomposition that does not close, a NULL-CV gate that opens navtest.
"""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
READ = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(READ))
sys.path.insert(0, str(READ / "dry"))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import dry_fixture as FX  # noqa: E402
import oof_fixture as OF  # noqa: E402
import ssp_nav_arms as ARMS  # noqa: E402
import ssp_nav_common as NC  # noqa: E402
import ssp_navtest_read as RD  # noqa: E402
import ssp_oof_paired as P  # noqa: E402
import ssp_read_common as RC  # noqa: E402
import ssp_regret as RG  # noqa: E402

P5C = str(RC.P5C_DIR)
LABELS4 = ("ss_s0", "ss_s1", "l2p_s0", "l2p_s1")


def _z(p):
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def scorer_args(w, gate):
    a = []
    for lb, s in gate["scorers"].items():
        a += ["--scorer", f"{lb}={s['ckpt']}::{s['arm']}"]
    return a


def make_world(root, **kw):
    cfg = FX.build(root, **kw)
    run, l2 = Path(cfg["pod_run"]), root / "l2"
    gate_p = root / "gate.json"
    rc = ARMS.main(["gate", *FX.gate_args(run, l2), "--out", str(gate_p)])
    w = {"root": root, "cfg": cfg, "run": run, "l2": l2, "data": root / "data", "gate_rc": rc, "gate_p": gate_p, "gate": json.load(open(gate_p))}
    if rc == 0:
        out = root / "seam_c1pass"
        assert FX.main(["seam", "--fx", str(root / "fx"), "--out", str(out), *scorer_args(w, w["gate"]), "--scorer-precision", "fp32"]) == 0
        w["out"] = out
    return w


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(tmp_path_factory.mktemp("ssnav_world"))


def arms_argv(w, tag, dump=None, new_props=None, gate=None, extra=()):
    return ["arms", "--banked-seam", str(w["data"] / "seams/stage2_p5c_c1.npz"), "--banked-props", str(w["data"] / "seams/stage2_p5c_c1.proposals.npz"), "--new-seam", str(w["out"] / "seam.npz"),
            "--new-props", str(new_props or (w["out"] / "seam.proposals.npz")), "--dump", str(dump or (w["out"] / "l2_dump.npz")), "--gate", str(gate or w["gate_p"]),
            "--seams-dir", str(w["root"] / f"seams_{tag}"), "--out-dir", str(w["root"] / f"out_{tag}"), "--report-src", str(w["data"] / "seams/stage2_p5c_c1.report.json"), "--expect-n", "20", *extra]


# ------------------------------------------------------------------------------------------------ the gate and the comparator rule
def test_gate_default_world(world):
    g = world["gate"]
    assert world["gate_rc"] == 0 and g["verdict"] == "ELIGIBLE" and g["s0"]["step"] == 500
    assert g["comp_is_l2p"] and g["comp0"] == "l2p_s0" and g["comp1"] == "l2p_s1" and g["s1_trained"]
    assert set(g["scorers"]) == set(LABELS4) and g["scorers"]["l2p_s0"]["step"] == 250 and g["scorers"]["ss_s0"]["ckpt"].endswith("step00500.pt")
    assert g["d_dev_form"] == "pool" and g["level2_read"]["valid"] is False           # Level 2 is NULL-CV: no valid navtest read => the POOL form, and the L2 scorers are NOT in the pass
    assert "l2_s0" not in g["scorers"] and g["red_ss"]["pass"] and g["red_l2p"]["pass"]


def test_gate_null_cv_never_opens_navtest(tmp_path, monkeypatch):
    cfg = FX.build(tmp_path, null_cv=True)
    run, l2 = Path(cfg["pod_run"]), tmp_path / "l2"

    def boom(*a, **k):
        raise AssertionError("the NULL-CV path touched navtest data")
    for target, name in ((np, "load"), (NC, "sha256_file"), (NC, "load_tables"), (NC, "ctrl_det"), (NC, "identity_control"), (ARMS, "build_arm_files"), (ARMS, "cmd_arms")):
        monkeypatch.setattr(target, name, boom)
    rc = ARMS.main(["gate", *FX.gate_args(run, l2), "--out", str(tmp_path / "gate.json")])
    assert rc == ARMS.RC_NULL_CV
    g = json.load(open(tmp_path / "gate.json"))
    assert g["verdict"] == "NULL-CV" and g["scorers"] == {}
    monkeypatch.undo()
    assert ARMS.main(["arms", "--banked-seam", "x", "--banked-props", "x", "--new-seam", "x", "--new-props", "x", "--dump", "x", "--gate", str(tmp_path / "gate.json"), "--seams-dir", "x",
                      "--out-dir", "x", "--report-src", "x"]) == 2      # arms refuses on a NULL-CV gate before reading anything
    cfgj = dict(cfg)
    cfgj["tbl"] = [str(tmp_path / "nope0.jsonl"), str(tmp_path / "nope1.jsonl")]                          # the reader needs no table, seam or pick under NULL-CV
    json.dump(cfgj, open(tmp_path / "c.json", "w"))
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "gate.json").write_bytes((tmp_path / "gate.json").read_bytes())
    assert RD.main(["--p5c-dir", P5C, "--out-dir", str(tmp_path / "o"), "--config", str(tmp_path / "c.json")]) == 0
    out = json.load(open(tmp_path / "o" / "read_SS.json"))
    assert out["outcome"] == "NULL-CV" and "NOT read" in out["note"] and "rule" in out["next"]
    assert (tmp_path / "o" / "VERDICT_SS.txt").read_text().startswith("SS-NAVTEST-READ outcome=NULL-CV")


def test_gate_comparator_is_c1_when_l2p_is_null_cv(tmp_path):
    w = make_world(tmp_path, comp_c1=True)
    g = w["gate"]
    assert g["comp_is_l2p"] is False and g["comp0"] == "c1" and g["comp1"] == "c1" and set(g["scorers"]) == {"ss_s0", "ss_s1"}
    assert g["d_dev_form"].startswith("not needed") and g["f_terms"]["D_dev"] is False


def test_gate_r7_not_trained_s1(tmp_path):
    w = make_world(tmp_path, no_s1=True)
    g = w["gate"]
    assert g["s1_trained"] is False and set(g["scorers"]) == {"ss_s0", "l2p_s0"} and g["comp0"] == "l2p_s0"


def test_gate_inconsistent_s1_without_l2p_s1_is_refused(tmp_path, capsys):
    cfg = FX.build(tmp_path)
    run, l2 = Path(cfg["pod_run"]), tmp_path / "l2"
    (run / "cv_select_l2p_s1_s1.json").write_text("NOT TRAINED (R7)")                                    # SS_s1 trained, comparator L2p, L2p_s1 absent (Q3)
    assert ARMS.main(["gate", *FX.gate_args(run, l2), "--out", str(tmp_path / "g.json")]) == ARMS.RC_INCONSISTENT
    assert not (tmp_path / "g.json").exists()


def test_d_dev_takes_the_navtest_form_only_with_a_valid_level2_read(tmp_path):
    cfg = FX.build(tmp_path)
    run, l2 = Path(cfg["pod_run"]), tmp_path / "l2"
    for k in ("s0", "s1"):
        json.dump({"chosen_step": 500 if k == "s0" else 250, "eligible_steps": [500 if k == "s0" else 250]}, open(l2 / f"cv_select_{k}.json", "w"))
    json.dump({"outcome": "NULL", "run_stamp": "VALID"}, open(l2 / "read_L2.json", "w"))
    args = FX.gate_args(run, l2)
    for k, rd in (("l2_s0", "s0"), ("l2_s1", "s1")):
        args += ["--arm", f"{k},{tmp_path / 'l2run'},{rd},{l2 / ('cv_select_' + rd + '.json')}"]
    assert ARMS.main(["gate", *args, "--out", str(tmp_path / "g.json")]) == 0
    g = json.load(open(tmp_path / "g.json"))
    assert g["d_dev_form"] == "navtest" and {"l2_s0", "l2_s1"} <= set(g["scorers"])
    assert ARMS.l2_read_state(str(l2 / "read_L2.json"))["valid"] is True
    json.dump({"outcome": "NULL-CV", "run_stamp": "VALID (no navtest read)"}, open(l2 / "read_L2.json", "w"))
    assert ARMS.l2_read_state(str(l2 / "read_L2.json"))["valid"] is False                              # the real file today: NULL-CV, stamped VALID, but no navtest read
    json.dump({"outcome": "INVALID", "run_stamp": "INVALID (x)"}, open(l2 / "read_L2.json", "w"))
    assert ARMS.l2_read_state(str(l2 / "read_L2.json"))["valid"] is False
    assert ARMS.l2_read_state(str(l2 / "absent.json"))["valid"] is False


# ------------------------------------------------------------------------------------------------ seam pass + arms stage
def test_identity_and_ctrl_det_pass_and_scorers_change_picks(world):
    bp, d = _z(world["data"] / "seams/stage2_p5c_c1.proposals.npz"), _z(world["out"] / "l2_dump.npz")
    ic = NC.identity_control(bp["pick"], bp["logits"], d["logits_id"])
    assert ic["pass"] is True and ic["n_pick_mismatch"] == 0 and ic["n"] == 20
    det = NC.ctrl_det(_z(world["data"] / "seams/stage2_p5c_c1.npz"), bp, _z(world["out"] / "seam.npz"), _z(world["out"] / "seam.proposals.npz"), d)
    assert det["pass"] is True, {k: v for k, v in det["per_check"].items() if not v["equal"]}
    for lb in LABELS4:
        assert int(d["k_" + lb].shape[0]) == 20 and (d["k_" + lb] != d["k_ship"]).any()


def ensure_ok(w):
    if not (w["root"] / "out_ok/picks.npz").exists():
        assert ARMS.main(arms_argv(w, "ok")) == 0


def test_arms_stage_builds_arm_seams_for_every_stepped_arm(world):
    w = world
    ensure_ok(w)
    banked = _z(w["data"] / "seams/stage2_p5c_c1.proposals.npz")
    pk = _z(w["root"] / "out_ok/picks.npz")
    ar = np.arange(20)
    for lb in LABELS4:
        seam = _z(w["root"] / f"seams_ok/stage2_{lb}.npz")
        prop = _z(w["root"] / f"seams_ok/stage2_{lb}.proposals.npz")
        assert np.array_equal(seam["poses"], banked["proposals"][ar, pk["k_" + lb]])
        assert np.array_equal(prop["pick"], pk["k_" + lb]) and np.array_equal(prop["pick20"][:, FX.NAV_IDX], seam["poses"])
    j = json.load(open(w["root"] / "out_ok/ctrl_det.json"))
    assert j["stage"] == "PASS" and j["CTRL-SCORER-SET"]["pass"] and j["CTRL-COMP"]["status"] == "NOT-APPLICABLE" and j["CTRL-COMP"]["applicable"] is False
    assert set(pk) >= {"token", "k_c1_banked", "k_id", "k_ss_s0", "k_ss_s1", "k_l2p_s0", "k_l2p_s1"}


def test_step0_arm_is_aliased_to_the_banked_c1_pick(tmp_path):
    w = make_world(tmp_path, comp_c1=True)
    assert ARMS.main(arms_argv(w, "al")) == 0
    pk = _z(tmp_path / "out_al/picks.npz")
    assert "k_l2p_s0" not in pk and set(p for p in pk if p.startswith("k_")) >= {"k_ss_s0", "k_ss_s1"}
    j = json.load(open(tmp_path / "out_al/ctrl_det.json"))
    assert set(j["picks"]) == {"ss_s0", "ss_s1"} and not (tmp_path / "seams_al/stage2_l2p_s0.npz").exists()


def test_pick_is_float32_argmax_of_agg32_not_float64():
    L = np.zeros((1, 64, 6), np.float64)
    L[0, :, 0] = L[0, :, 1] = 8.0
    L[0, 0, 2] = 0.5
    L[0, 1, 2] = 0.5 + 1e-9
    assert NC.D.agg32(L).dtype == np.float32 and int(NC.picks_from_logits(L)[0]) == int(NC.D.select(L)[0]) != 1


# ------------------------------------------------------------------------------------------------ DELIBERATE REGRESSION arms
def test_regression_swapped_scorer_turns_the_identity_control_red(world, tmp_path):
    w = world
    d = _z(w["out"] / "l2_dump.npz")
    d["logits_id"] = d["logits_ss_s0"].copy()
    np.savez(tmp_path / "swapped.npz", **d)
    assert ARMS.main(arms_argv(w, "swap", dump=tmp_path / "swapped.npz")) == ARMS.RC_DET_FAIL
    j = json.load(open(w["root"] / "out_swap/ctrl_det.json"))
    assert j["CTRL-IDENTITY"]["pass"] is False and j["stage"] == "FAIL" and not (w["root"] / "seams_swap").exists()


def test_regression_perturbed_proposal_turns_ctrl_det_red(world, tmp_path):
    w = world
    p = _z(w["out"] / "seam.proposals.npz")
    p["proposals"] = p["proposals"].copy()
    p["proposals"][3, 7, 2, 0] = np.nextafter(p["proposals"][3, 7, 2, 0], np.float32(9))
    np.savez(tmp_path / "pert.npz", **p)
    assert ARMS.main(arms_argv(w, "pert", new_props=tmp_path / "pert.npz")) == ARMS.RC_DET_FAIL
    j = json.load(open(w["root"] / "out_pert/ctrl_det.json"))
    assert j["CTRL-DET"]["pass"] is False and j["CTRL-DET"]["per_check"]["proposals_8pose"]["equal"] is False


def test_regression_wrong_step_or_missing_scorer_turns_scorer_set_red(world, tmp_path):
    w = world
    g = json.loads(json.dumps(w["gate"]))
    g["scorers"]["ss_s0"]["step"] = 250                      # the gate says step 250, the dump was produced from step 500
    json.dump(g, open(tmp_path / "g_step.json", "w"))
    assert ARMS.main(arms_argv(w, "wstep", gate=tmp_path / "g_step.json")) == ARMS.RC_DET_FAIL
    assert json.load(open(w["root"] / "out_wstep/ctrl_det.json"))["CTRL-SCORER-SET"]["pass"] is False
    g2 = json.loads(json.dumps(w["gate"]))
    del g2["scorers"]["l2p_s1"]                              # the dump holds a scorer the gate did not ask for
    json.dump(g2, open(tmp_path / "g_set.json", "w"))
    assert ARMS.main(arms_argv(w, "wset", gate=tmp_path / "g_set.json")) == ARMS.RC_DET_FAIL


def test_ctrl_comp_same_device_exact_and_cross_device_agreement():
    gate = {"d_dev_form": "navtest", "arms": {"l2_s0": {"trained": True}, "l2_s1": {"trained": True}}}
    rng = np.random.default_rng(0)
    k0, k1 = rng.integers(0, 64, 1000), rng.integers(0, 64, 1000)
    picks = {"k_c1_banked": rng.integers(0, 64, 1000), "k_l2_s0": k0.copy(), "k_l2_s1": k1.copy()}
    l2 = {"k_s0": k0.copy(), "k_s1": k1.copy()}
    assert ARMS.ctrl_comp(gate, l2, picks, True)["pass"] is True
    bad = {"k_s0": k0.copy(), "k_s1": k1.copy()}
    bad["k_s1"][5] = (bad["k_s1"][5] + 1) % 64                                              # ONE token differs
    assert ARMS.ctrl_comp(gate, bad, picks, True)["pass"] is False                         # same device: exactness => RED
    assert ARMS.ctrl_comp(gate, bad, picks, False)["pass"] is True                         # other device: >= 99 % agreement (Q5)
    worse = {"k_s0": (k0 + 1) % 64, "k_s1": k1.copy()}
    assert ARMS.ctrl_comp(gate, worse, picks, False)["pass"] is False                      # < 99 % => RED even cross-device
    assert ARMS.ctrl_comp({"d_dev_form": "pool", "arms": {}}, None, picks, True)["status"] == "NOT-APPLICABLE"
    assert ARMS.ctrl_comp(gate, None, picks, True)["pass"] is None                          # navtest form without the banked picks: PENDING, never a pass


# ------------------------------------------------------------------------------------------------ clause T (REGRET-L2 navtest mode)
def _tab(n=300, seed=1):
    g = np.random.default_rng(seed)
    nc = g.choice([0.0, 0.5, 1.0], size=(n, 64), p=[.2, .1, .7]); dac = g.choice([0.0, 1.0], size=(n, 64), p=[.2, .8]); ttc = g.choice([0.0, 1.0], size=(n, 64), p=[.3, .7])
    c = g.choice([0.0, 1.0], size=(n, 64), p=[.1, .9]); ddc = g.choice([0.0, 0.5, 1.0], size=(n, 64)); ep = g.random((n, 64))
    lab = {"nc": nc, "dac": dac, "ep": ep, "ttc": ttc, "c": c, "ddc": ddc, "pdms": nc * dac * (5 * ep + 5 * ttc + 2 * c) / 12.0}
    log = np.array([f"log{i % 30:02d}" for i in range(n)])
    return lab, log, g


def test_T_terms_sum_to_delta_exactly_and_a_pick_against_itself_is_zero():
    lab, log, g = _tab()
    a, b = g.integers(0, 64, 300), g.integers(0, 64, 300)
    t = RG.t_clause(lab, a, b, log)
    pd = lab["pdms"]
    delta = (pd[np.arange(300), b] - pd[np.arange(300), a]) * 100
    s = sum(t["D_by_term"][k]["point"] for k in RG.ORDER)
    assert abs(s - delta.mean()) < 1e-9 and t["max_abs_residual"] <= 1e-9 and abs(t["Delta0"]["point"] - delta.mean()) < 1e-9
    z = RG.t_clause(lab, a, a, log)
    assert z["T_fires"] is False and all(v["point"] == 0.0 and v["lo"] == 0.0 and v["hi"] == 0.0 for v in z["D_by_term"].values()) and z["Delta0"]["point"] == 0.0


def test_T_fires_when_the_whole_gain_is_ttc_and_not_when_it_is_not():
    lab, log, g = _tab(600, 2)
    n = 600
    ar = np.arange(n)
    pd = lab["pdms"]
    # comp = a pick that is TTC-violating on every token where a TTC-safe, otherwise-equal proposal exists; ss = that safe proposal.  Build it directly.
    lab2 = {k: v.copy() for k, v in lab.items()}
    lab2["nc"][:] = 1.0; lab2["dac"][:] = 1.0; lab2["ddc"][:] = 1.0; lab2["c"][:] = 1.0; lab2["ep"][:] = 0.5
    lab2["ttc"][:] = 1.0
    lab2["ttc"][:, 0] = 0.0                                                                  # proposal 0 violates TTC; proposal 1 is identical but safe
    lab2["pdms"] = lab2["nc"] * lab2["dac"] * (5 * lab2["ep"] + 5 * lab2["ttc"] + 2 * lab2["c"]) / 12.0
    comp, ss = np.zeros(n, np.int64), np.ones(n, np.int64)
    t = RG.t_clause(lab2, comp, ss, log)
    assert t["T_fires"] is True and t["D_ttc"]["lo"] > 0 and abs(t["Delta0_minus_D_ttc"]["point"]) < 1e-9
    # a gain that is NOT TTC: ss is better on EP, same TTC
    lab3 = {k: v.copy() for k, v in lab2.items()}
    lab3["ttc"][:] = 1.0
    lab3["ep"][:, 1] = 0.9
    lab3["pdms"] = lab3["nc"] * lab3["dac"] * (5 * lab3["ep"] + 5 * lab3["ttc"] + 2 * lab3["c"]) / 12.0
    t3 = RG.t_clause(lab3, comp, ss, log)
    assert t3["T_fires"] is False and t3["Delta0_minus_D_ttc"]["lo"] > 0 and abs(t3["D_ttc"]["point"]) < 1e-12


def test_T_does_not_fire_when_a_separated_gain_remains_after_the_ttc_part_is_removed():
    lab, log, g = _tab(600, 3)
    n = 600
    lab2 = {k: np.ones_like(v) for k, v in lab.items()}
    lab2["ep"][:] = 0.5
    even = np.arange(n) % 2 == 0
    lab2["ttc"][even, 0] = 0.0                                                               # half of the tokens: the gain is TTC
    lab2["ep"][~even, 1] = 0.9                                                               # the other half: the gain is EP
    lab2["pdms"] = lab2["nc"] * lab2["dac"] * (5 * lab2["ep"] + 5 * lab2["ttc"] + 2 * lab2["c"]) / 12.0
    t = RG.t_clause(lab2, np.zeros(n, np.int64), np.ones(n, np.int64), log)
    assert t["D_ttc"]["point"] > 0 and t["Delta0_minus_D_ttc"]["lo"] > 0 and t["T_fires"] is False


def test_regression_a_decomposition_that_does_not_close_is_refused(monkeypatch):
    lab, log, g = _tab()
    a, b = g.integers(0, 64, 300), g.integers(0, 64, 300)
    orig = RG.decompose

    def bad(lab_, pick):
        d = orig(lab_, pick)
        d["cause"] = np.where(d["cause"] == RG.ORDER.index("ttc"), -1, d["cause"])        # a bug that drops the TTC charge: the six terms no longer sum to Delta0
        return d
    monkeypatch.setattr(RG, "decompose", bad)
    with pytest.raises(ValueError):
        RG.t_clause(lab, a, b, log)


def test_decompose_is_verbatim_regret_l2_when_the_original_is_readable():
    p = Path("E:/Projects/TanitAD-artifacts/regretl2/regret_l2.py")
    if not p.is_file():
        pytest.skip("regret_l2.py not readable")
    import importlib.util
    spec = importlib.util.spec_from_file_location("regret_l2_orig", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    lab, log, g = _tab()
    pick = g.integers(0, 64, 300)
    a, b = m.decompose(lab, pick), RG.decompose(lab, pick)
    assert all(np.array_equal(a[k], b[k]) for k in a) and m.ORDER == RG.ORDER and m.TOL == RG.TOL


# ------------------------------------------------------------------------------------------------ pure bars / F / D / outcome / next
def ci(p, lo, hi):
    return {"point": p, "lo": lo, "hi": hi}


def deltas(pd, subs=None):
    d = {m: ci(0.0, -0.1, 0.1) for m in RD.SUBS}
    d["pdms"] = pd
    d.update(subs or {})
    return d


def test_f_terms_c1_vs_l2p_and_missing_terms():
    lev = {"ss_s0": {"pdms": 80.0}, "ss_s1": {"pdms": 79.9}, "l2p_s0": {"pdms": 79.0}, "l2p_s1": {"pdms": 78.7}}
    g_c1 = {"s1_trained": True, "comp_is_l2p": False, "f_terms": {"F_L2p": False}}
    assert RD.f_terms(g_c1, lev, None, None)["F"] == pytest.approx(0.1)
    g = {"s1_trained": True, "comp_is_l2p": True, "f_terms": {"F_L2p": True}}
    f = RD.f_terms(g, lev, {"value": 0.0}, {"value": 0.25})
    assert f["F"] == pytest.approx(0.3) and f["terms"] == {"F_SS": pytest.approx(0.1), "F_L2": 0.0, "F_L2p": pytest.approx(0.3), "D_dev": 0.25}        # F_L2p = |79.0-78.7| is the max
    assert RD.f_terms(g, lev, {"value": 0.0}, {"value": 0.9})["F"] == pytest.approx(0.9)
    m = RD.f_terms(g, lev, None, None)
    assert m["F"] is None and any("F_L2" in x for x in m["missing"]) and any("D_dev" in x for x in m["missing"])      # a missing term is PENDING, never guessed
    g2 = {"s1_trained": False, "comp_is_l2p": False, "f_terms": {"F_L2p": False}}
    assert RD.f_terms(g2, lev, None, None)["F"] is None


def test_bars_and_pending_when_F_or_s1_unavailable():
    d0 = deltas(ci(0.30, 0.05, 0.55))
    assert RD.bars_from_deltas(d0, deltas(ci(0.2, 0.0, 0.4)), 0.05)["P2_threshold"] == pytest.approx(0.2316)
    b = RD.bars_from_deltas(d0, deltas(ci(0.2, 0.0, 0.4)), 0.20)
    assert b["P2_threshold"] == pytest.approx(0.40) and b["P2"] is False and b["P1"] is True
    b = RD.bars_from_deltas(d0, None, None)
    assert b["P2"] is None and b["R"] is None
    assert RD.outcome_of(b, null_cv=False, invalid=False, t_fires=False, d_ok=True, families_ok=True, ctrl_t_pass=True, pending=False)[0].startswith("PENDING")
    assert RD.bars_from_deltas(deltas(ci(0.5, 0.1, 0.9), {"ddc": ci(-1, -2, -0.5)}), deltas(ci(0.3, 0.1, 0.5)), 0.1)["G"] is True     # DDC is reported, not judged
    assert RD.bars_from_deltas(deltas(ci(0.5, 0.1, 0.9)), deltas(ci(0.3, 0.1, 0.5), {"ep": ci(-0.4, -0.7, -0.1)}), 0.1)["R"] is False


def _oc(d0, d1, F, **kw):
    b = RD.bars_from_deltas(d0, d1, F)
    k = dict(null_cv=False, invalid=False, t_fires=False, d_ok=True, families_ok=True, ctrl_t_pass=True, pending=False)
    k.update(kw)
    return RD.outcome_of(b, **k)[0]


def test_outcomes_in_the_cards_precedence_order():
    good0, good1 = deltas(ci(0.6, 0.2, 1.0)), deltas(ci(0.5, 0.1, 0.9))
    assert _oc(good0, good1, 0.1) == "ADOPT"
    assert _oc(good0, good1, 0.1, invalid=True, null_cv=True) == "INVALID"
    assert _oc(good0, good1, 0.1, null_cv=True) == "NULL-CV"
    assert _oc(deltas(ci(-0.6, -1.0, -0.2)), good1, 0.1) == "ADVERSE"
    assert _oc(deltas(ci(0.6, 0.2, 1.0), {"nc": ci(-0.5, -0.9, -0.1)}), good1, 0.1) == "ADVERSE"
    assert _oc(deltas(ci(0.1, -0.2, 0.4)), good1, 0.1) == "NULL"
    assert _oc(deltas(ci(0.15, 0.02, 0.3)), good1, 0.1) == "SEPARATED-SMALL"
    assert _oc(good0, deltas(ci(-0.1, -0.3, 0.1)), 0.1) == "SEPARATED-SMALL"
    assert _oc(good0, good1, 0.1, t_fires=True) == "NOT SEPARABLE FROM THE TTC SHIM"               # 6 beats 7
    assert _oc(good0, good1, 0.1, t_fires=True, ctrl_t_pass=None) == "NOT SEPARABLE FROM THE TTC SHIM"
    assert _oc(deltas(ci(0.15, 0.02, 0.3)), good1, 0.1, t_fires=True) == "SEPARATED-SMALL"          # 5 beats 6
    assert _oc(good0, good1, 0.1, t_fires=None).startswith("PENDING")                               # T not computed: ADOPT withheld
    for k in ({"ctrl_t_pass": None}, {"families_ok": None}, {"pending": True}, {"d_ok": None}):
        assert _oc(good0, good1, 0.1, **k).startswith("PENDING")
    assert _oc(good0, good1, 0.1, d_ok=False) == "NOT ADOPTED (bar D)"
    assert _oc(good0, good1, 0.1, families_ok=False) == "NOT ADOPTED (families)"


def test_bar_d():
    assert RD.bar_d(None, False)["ok"] is True
    assert RD.bar_d(None, True)["ok"] is None
    good = {m: ci(0.0, -0.1, 0.1) for m in RD.SUBS}
    good["pdms"] = ci(0.4, 0.1, 0.7)
    assert RD.bar_d(good, True)["ok"] is True
    assert RD.bar_d({**good, "pdms": ci(0.1, -0.1, 0.3)}, True)["ok"] is False                       # not separated better than C1
    assert RD.bar_d({**good, "ep": ci(-0.5, -0.9, -0.1)}, True)["ok"] is False and RD.bar_d({**good, "ep": ci(-0.5, -0.9, -0.1)}, True)["separated_worse"] == ["ep"]


def test_next_arm_rules_first_match_decides():
    cv = {"per_step": {"0": {"oof_pdms": 70.0}, "250": {"oof_pdms": 70.1}, "500": {"oof_pdms": 70.2}, "1000": {"oof_pdms": 70.3}, "2000": {"oof_pdms": 70.5}}, "eligible_steps": []}
    pair = {"t_pool_form": {"D_ttc": ci(-0.5, -0.9, -0.1)}, "regret_l2": {"a": {"ep_share": 0.5}}}
    assert RD.next_arm_on_fail("NULL-CV", cv_ss_s0=cv, pair_s0=pair)["rule"] == 1 and RD.next_arm_on_fail("NULL-CV", cv_ss_s0=cv, pair_s0=pair)["arm"] == "SS-SCHEDULE"
    cv2 = {**cv, "per_step": {**cv["per_step"], "2000": {"oof_pdms": 70.2}, "500": {"oof_pdms": 70.4}}}
    assert RD.next_arm_on_fail("NULL-CV", cv_ss_s0=cv2, pair_s0=pair)["arm"] == "SS_ttcmask"                          # rule 2
    pair2 = {"t_pool_form": {"D_ttc": ci(0.0, -0.1, 0.1)}, "regret_l2": {"a": {"ep_share": 0.5}}}
    assert RD.next_arm_on_fail("NULL", cv_ss_s0={**cv2, "eligible_steps": [500]}, pair_s0=pair2)["arm"] == "DATA-L2"      # rule 3: CV-eligible, navtest NULL
    assert RD.next_arm_on_fail("NULL-CV", cv_ss_s0=cv2, pair_s0=pair2)["arm"].startswith("EP-HEAD-L2")               # rule 4, EP >= 25 %
    pair3 = {"t_pool_form": {"D_ttc": ci(0.0, -0.1, 0.1)}, "regret_l2": {"a": {"ep_share": 0.1}}}
    assert "new-information" in RD.next_arm_on_fail("NULL-CV", cv_ss_s0=cv2, pair_s0=pair3)["arm"]
    assert RD.next_arm_on_fail("NULL-CV", cv_ss_s0=cv2, pair_s0=None)["arm"] is None


def test_f_l2_interpretation_when_level2_is_null_cv(tmp_path):
    l2 = tmp_path / "l2"
    l2.mkdir()
    for k in ("s0", "s1"):
        json.dump({"chosen_step": 0, "eligible_steps": []}, open(l2 / f"cv_select_{k}.json", "w"))
    cfg = {"l2_read": str(l2 / "nope.json"), "l2_cv": {"s0": str(l2 / "cv_select_s0.json"), "s1": str(l2 / "cv_select_s1.json")}}
    f = RD.f_l2_value(cfg, {"valid": False})
    assert f["value"] == 0.0 and f["source"].startswith("INTERPRETATION")
    json.dump({"chosen_step": 250, "eligible_steps": [250]}, open(l2 / "cv_select_s1.json", "w"))
    assert RD.f_l2_value(cfg, {"valid": False}) is None                                               # not both step 0 and no valid read: unavailable => P2 PENDING
    json.dump({"outcome": "NULL", "run_stamp": "VALID", "F_abs_pdms_s0_minus_s1": {"point": -0.2}}, open(l2 / "r.json", "w"))
    assert RD.f_l2_value({**cfg, "l2_read": str(l2 / "r.json")}, {"valid": True})["value"] == pytest.approx(0.2)


# ------------------------------------------------------------------------------------------------ reader end to end on the fixture (REHEARSAL)
def _read(w, tag, mutate_csv=False, with_pair=True):
    out = w["root"] / f"read_{tag}"
    out.mkdir(exist_ok=True)
    src = w["root"] / "out_ok"
    for f in ("ctrl_det.json", "picks.npz"):
        (out / f).write_bytes((src / f).read_bytes())
    (out / "gate.json").write_bytes(w["gate_p"].read_bytes())
    cfg = dict(w["cfg"])
    pk = _z(src / "picks.npz")
    for lb in LABELS4:
        FX.write_csv(w["data"] / f"score/refe_stage2_{lb}/refe_stage2_{lb}.csv", [str(t) for t in pk["token"]], cfg["tbl"], pk["k_" + lb])
    if mutate_csv:
        p = w["data"] / "score/refe_stage2_ss_s0/refe_stage2_ss_s0.csv"
        lines = p.read_text().splitlines()
        f = lines[3].split(",")
        f[-1] = repr(float(f[-1]) + 0.01)
        lines[3] = ",".join(f)
        p.write_text("\n".join(lines) + "\n")
    if with_pair:                                                                                      # the real P1 tool on a synthetic judge pool: D_dev's POOL form + section 9 inputs
        idx = OF.make_pool(w["root"] / "judge")
        pool = RC.C.Pool(idx)
        ss, l2p, l2 = OF.write_oof(w["root"] / "o_ss", pool, 1, arms=("s0",)), OF.write_oof(w["root"] / "o_l2p", pool, 2, arms=("s0",)), OF.write_oof(w["root"] / "o_l2", pool, 3, arms=("s0",))
        cs, cl, c2 = OF.write_cv(w["root"] / "c_ss.json", pool, 500), OF.write_cv(w["root"] / "c_l2p.json", pool, 250), OF.write_cv(w["root"] / "c_l2.json", pool, 0)
        P.run(idx, [("s0", ss, "s0", cs, l2p, "s0", cl)], w["root"] / "pair_out", d_dev=(l2p, "s0", cl, l2, "s0", c2))
        cfg["oof_paired"] = str(w["root"] / "pair_out/oof_paired.json")
    json.dump(cfg, open(out / "cfg.json", "w"))
    assert RD.main(["--p5c-dir", P5C, "--out-dir", str(out), "--config", str(out / "cfg.json")]) == 0
    return json.load(open(out / "read_SS.json")), out


def test_reader_end_to_end_on_the_fixture_is_a_rehearsal_and_never_adopts(world):
    ensure_ok(world)
    r, out = _read(world, "e2e")
    assert r["run_stamp"].startswith("REHEARSAL") and r["n_tokens"] == 20 and r["n_logs"] == 4
    assert not r["outcome"].startswith("ADOPT")
    C = r["controls"]
    assert C["CTRL-DET"]["status"] == "PASS" and C["CTRL-IDENTITY"]["status"] == "PASS" and C["CTRL-SCORER-SET"]["status"] == "PASS" and C["CTRL-T-c"]["status"] == "PASS"
    assert C["CTRL-T-b"]["status"] == "PENDING" and C["CTRL-COMP"]["status"] == "NOT-APPLICABLE" and C["CTRL-REPRO"]["status"] == "PENDING"
    assert C["CTRL-CV-ss_s0"]["status"] == "PASS" and C["CTRL-RED-ss"]["status"] == "PASS" and C["CTRL-RED-l2p"]["status"] == "PASS" and C["CTRL-STEP0-l2p_s1"]["status"] == "PASS"
    assert r["families"]["families"]["longitudinal"]["status"] == "PENDING" and r["families"]["ok"] is None and r["families"]["comparator"] == "L2ps0"
    assert r["D_dev_form"] == "pool" and r["D_dev"]["source"].startswith("POOL form") and r["F_L2_source"]["source"].startswith("INTERPRETATION")
    assert set(r["F"]["terms"]) == {"F_SS", "F_L2", "F_L2p", "D_dev"} and r["F"]["missing"] == [] and r["bars"]["P2_threshold"] is not None
    assert r["comparator"] == {"comp0": "l2p_s0", "comp1": "l2p_s1", "name": "L2ps0"} and r["bar_D"]["deployed"] == "C1" and r["bar_D"]["applies"] is True
    assert r["tier"].startswith("T1") and r["variance"]["inference"].startswith("zero by CTRL-DET") and r["variance"]["device_and_nondeterminism"].startswith("D_dev, pool")
    assert r["T"]["T_fires"] in (True, False) and r["pool_descriptive"]["t_pool_form"]["D_ttc"]
    # the numbers equal an independent recomputation from the tables (comparator = L2p_s0)
    pk = _z(out / "picks.npz")
    T = RD.load_tables(world["cfg"]["tbl"])
    tok = [str(t) for t in pk["token"]]
    d = np.array([(T[t]["tr"]["pdms"][pk["k_ss_s0"][i]] - T[t]["tr"]["pdms"][pk["k_l2p_s0"][i]]) * 100 for i, t in enumerate(tok)])
    assert r["D0_ss_s0_minus_comp0"]["pdms"]["point"] == pytest.approx(float(d.mean()))
    d1 = np.array([(T[t]["tr"]["pdms"][pk["k_ss_s1"][i]] - T[t]["tr"]["pdms"][pk["k_l2p_s1"][i]]) * 100 for i, t in enumerate(tok)])
    assert r["D1_ss_s1_minus_comp1"]["pdms"]["point"] == pytest.approx(float(d1.mean()))
    ff = abs(float(np.mean([T[t]["tr"]["pdms"][pk["k_ss_s0"][i]] for i, t in enumerate(tok)])) - float(np.mean([T[t]["tr"]["pdms"][pk["k_ss_s1"][i]] for i, t in enumerate(tok)]))) * 100
    assert r["F"]["terms"]["F_SS"] == pytest.approx(ff)
    assert (out / "VERDICT_SS.txt").read_text().startswith("SS-NAVTEST-READ REHEARSAL")


def test_regression_table_vs_harness_disagreement_turns_ctrl_t_red_and_the_stage_invalid(world):
    r, _ = _read(world, "badcsv", mutate_csv=True)
    assert r["controls"]["CTRL-T-c"]["status"] == "FAIL" and r["outcome"] == "INVALID"


def test_reader_without_pool_form_inputs_is_pending_never_guessed(world):
    r, _ = _read(world, "nopair", with_pair=False)
    assert r["D_dev"] is None and r["F"]["F"] is None and r["bars"]["P2"] is None
    assert r["outcome"].startswith("PENDING") or r["outcome"] in ("NULL", "ADVERSE", "INVALID")


def test_reader_never_reads_a_gate_that_is_absent(tmp_path):
    (tmp_path / "o").mkdir()
    assert RD.main(["--p5c-dir", P5C, "--out-dir", str(tmp_path / "o")]) == 2
    assert json.load(open(tmp_path / "o/read_SS.json"))["status"] == "NOT RUN"


# ------------------------------------------------------------------------------------------------ the launcher
def test_launcher_clears_caches_keeps_c1_pick_in_the_seam_row_and_records_meta(world):
    d = _z(world["out"] / "l2_dump.npz")
    meta = json.loads(str(d["meta"]))
    assert meta["caches_cleared_before_first_forward"] >= 0 and meta["scorer_precision"] == "fp32" and set(meta["scorers"]) == set(LABELS4)
    assert meta["scorers"]["ss_s0"]["step"] == 500 and meta["scorers"]["ss_s1"]["step"] == 250 and len(meta["scorers"]["ss_s0"]["ckpt_sha256"]) == 64
    bp = _z(world["data"] / "seams/stage2_p5c_c1.proposals.npz")
    assert np.array_equal(d["k_ship"], bp["pick"]) and meta["id_pick_match"] == 20


def test_launcher_refuses_a_reserved_scorer_label_and_a_wrong_step_file(world):
    import ssp_select as SEL
    with pytest.raises(SystemExit):
        SEL.parse_scorer("id=x/step00500.pt::s0")
    with pytest.raises(SystemExit):
        SEL.step_of("model_final.pt")
    sc = Path(world["gate"]["scorers"]["ss_s0"]["ckpt"])
    with pytest.raises(SystemExit):
        NC.load_full_scorer(FX.tiny_c1(), sc, "s0", 250)
    with pytest.raises(SystemExit):
        NC.load_full_scorer(FX.tiny_c1(), sc, "s1", 500)
