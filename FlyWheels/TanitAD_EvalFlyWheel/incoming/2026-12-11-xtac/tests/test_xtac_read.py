"""xtac_read: the committed decision rules (both outcomes of each), the C6 control and its mutation arms (a wrong decision function must go RED), the REAL estimator
(``navsim_bars8.pair_record`` + ``navsim_ci``) on synthetic score frames, and the artifact-level controls over real tiny rolls.  Run the WHOLE file."""
import json
import os

import numpy as np
import pandas as pd
import pytest

import conftest as CF
import _tiny as TN
import tac_probe as TP
import xtac_read as XR


def rec(delta, lo, hi):
    return {"delta_x100": delta, "interval": {"status": "OK", "lo": lo, "hi": hi, "n_clusters": 30}}


def two(a, b=None):
    return {"s0": a, "s1": a if b is None else b}


# ---- X-TACO: both committed outcomes + WEAK -----------------------------------------------------------------------------------------------
def test_taco_headroom_needs_all_three_clauses_at_both_seeds():
    assert XR.decide_taco(two(rec(1.5, 0.6, 2.4)), 0.2)["verdict"] == "HEADROOM"
    assert XR.decide_taco(two(rec(1.5, 0.3, 2.4)), 0.2)["verdict"] == "WEAK"                 # CI-lo 0.3 < 2 * F_inf 0.4
    assert XR.decide_taco(two(rec(1.5, 0.6, 2.4), rec(1.5, 0.3, 2.4)), 0.2)["verdict"] == "WEAK"
    assert XR.decide_taco(two(rec(0.8, 0.6, 1.0)), 0.2)["verdict"] == "WEAK"                 # delta in [0.5, 1.0)


def test_taco_noheadroom_at_either_seed():
    assert XR.decide_taco(two(rec(0.3, 0.1, 0.5)), 0.2)["verdict"] == "NO-HEADROOM"           # delta < 0.5
    assert XR.decide_taco(two(rec(2.0, -0.1, 4.0)), 0.2)["verdict"] == "NO-HEADROOM"          # CI includes 0
    assert XR.decide_taco(two(rec(1.5, 0.6, 2.4), rec(2.0, -0.1, 4.0)), 0.2)["verdict"] == "NO-HEADROOM"
    assert XR.decide_taco(two(rec(-3.0, -4.0, -2.0)), 0.2)["verdict"] == "NO-HEADROOM"


# ---- X-TACK ---------------------------------------------------------------------------------------------------------------------------------
def test_tack_rows():
    assert XR.decide_tack(two(rec(1.2, 0.4, 2.0)))["verdict"] == "LOAD-BEARING"
    assert XR.decide_tack(two(rec(0.0, 0.0, 0.0)))["verdict"] == "DECORATIVE"
    assert XR.decide_tack(two(rec(1.2, 0.4, 2.0), rec(0.4, -0.1, 0.9)))["verdict"] == "DECORATIVE"   # includes 0 at either seed
    assert XR.decide_tack(two(rec(-1.2, -2.0, -0.4)))["verdict"] == "ADVERSE"
    assert XR.decide_tack(two(rec(1.2, 0.4, 2.0), rec(-1.2, -2.0, -0.4)))["verdict"] == "INCONCLUSIVE"


def test_unavailable_interval_refuses_a_verdict():
    bad = {"delta_x100": 1.0, "interval": {"status": "UNAVAILABLE", "reason": "<8 clusters"}}
    with pytest.raises(ValueError):
        XR.decide_tack(two(bad))
    with pytest.raises(ValueError):
        XR.decide_taco(two(bad), 0.1)


def test_l8_consequence_table():
    assert "MANDATORY" in XR.l8_consequence("NO-HEADROOM", "DECORATIVE", "NEITHER")
    assert "L8-A is the priority" in XR.l8_consequence("HEADROOM", "DECORATIVE", XR.headroom_path({"verdict": "HEADROOM"}, {"verdict": "NO-HEADROOM"}))
    assert "head's accuracy" in XR.l8_consequence("HEADROOM", "DECORATIVE", XR.headroom_path({"verdict": "NO-HEADROOM"}, {"verdict": "HEADROOM"}))
    assert "REPLACE" in XR.l8_consequence("NO-HEADROOM", "ADVERSE", "x")
    assert "non-zero baseline" in XR.l8_consequence("NO-HEADROOM", "LOAD-BEARING", "x")


# ---- C6 and the decision-function mutation (must go RED) -----------------------------------------------------------------------------------
def test_c6_passes_for_the_committed_functions():
    assert XR.c6_control()["pass"] is True


@pytest.mark.parametrize("name,mut", [
    ("always_headroom", lambda recs, fl: {"verdict": "HEADROOM", "per_seed": {}}),
    ("mean_only_no_ci", lambda recs, fl: {"verdict": "HEADROOM" if all(r["delta_x100"] >= 1.0 for r in recs.values()) else "NO-HEADROOM", "per_seed": {}}),
    ("ci_clause_dropped", lambda recs, fl: {"verdict": "NO-HEADROOM" if any(r["delta_x100"] < 0.5 for r in recs.values()) else "HEADROOM", "per_seed": {}}),
])
def test_c6_goes_red_on_a_mutated_taco(name, mut):
    # the OWN-as-every-arm record has delta 0 -> only the always-HEADROOM mutant is wrong HERE; the two others agree on delta = 0 and are caught by the next test
    r = XR.c6_control(taco_fn=mut)
    if name == "always_headroom":
        assert r["pass"] is False
    else:
        assert r["pass"] is True


def test_the_mutants_that_c6_alone_cannot_see_are_caught_by_the_rule_tests():
    """A mutant that is right at Delta = 0 but drops the CI clause is caught by the committed-rule rows (a CI that includes 0 with a big mean)."""
    mutant = lambda recs, fl: {"verdict": "HEADROOM" if all(r["delta_x100"] >= 1.0 for r in recs.values()) else "NO-HEADROOM"}  # noqa: E731
    assert XR.c6_control(taco_fn=mutant)["pass"] is True
    wide = two(rec(2.0, -0.1, 4.0))
    assert mutant(wide, 0.2)["verdict"] != XR.decide_taco(wide, 0.2)["verdict"]


def test_c6_goes_red_on_a_mutated_tack():
    assert XR.c6_control(tack_fn=lambda recs: {"verdict": "LOAD-BEARING"})["pass"] is False
    assert XR.c6_control(tack_fn=lambda recs: {"verdict": "ADVERSE"})["pass"] is False


def test_c6_fed_a_nonzero_estimator_goes_red():
    """The control is only a control if a pairing that does NOT collapse to zero is caught: feed OWN-vs-OWN a biased pair function."""
    r = XR.c6_control(pair_fn=lambda a, b: rec(2.0, 1.0, 3.0))
    assert r["pass"] is False


# ---- the real estimator on synthetic frames ---------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def B():
    X = XR._load(XR.X2READ, "x2_read_for_xtac_test")
    return X.load_bars8(CF.BARS8, CF.NAVSIM_CI)


def frames(n_logs=12, per=6, seed=0, shift=None):
    rng = np.random.default_rng(seed)
    toks = [f"t{i:03d}" for i in range(n_logs * per)]
    logs = [f"log{i // per}" for i in range(len(toks))]
    base = np.clip(rng.normal(0.7, 0.15, len(toks)), 0.05, 1.0)
    out = {}
    for arm in XR.ARMS_SCORED:
        out[arm] = {}
        for s in XR.SEEDS:
            sh = (shift or {}).get(arm, 0.0)
            noise = np.random.default_rng(100 + (s == "s1")).normal(0, 0.004, len(toks)) if arm == "OWN" else np.random.default_rng(100 + (s == "s1")).normal(0, 0.004, len(toks))
            p = np.clip(base + sh + noise, 0, 1)
            df = pd.DataFrame({"NC": 1.0, "DAC": 1.0, "TTC": p, "EP": p, "C": p, "DDC": 1.0}, index=pd.Index(toks, name="token"))
            df["PDMS"] = df["NC"] * df["DAC"] * (5 * df["TTC"] + 5 * df["EP"] + 2 * df["C"]) / 12.0
            out[arm][s] = df
    return out, toks, logs


CFG = {"n_boot": 2000, "seed": 0}


def test_real_estimator_headroom_and_load_bearing_and_c6(B):
    fr, toks, logs = frames(shift={"O-ALL": 0.05, "O-GOAL2": 0.05, "K-SHUF": -0.04})
    r = XR.analyse(fr, toks, logs, B, CFG)
    assert r["X-TACO"]["verdict"] == "HEADROOM" and r["X-TACK"]["verdict"] == "LOAD-BEARING"
    assert r["controls"]["C6a_self_pair"]["pass"] and r["controls"]["C6_decision_fed_OWN_as_every_arm"]["pass"]
    assert r["controls"]["C6b_real_estimator_OWN_as_every_arm"]["pass"]
    assert r["estimator"]["B"] == 2000 and r["F_inf"] >= 0.0


def test_real_estimator_decorative_when_the_shuffle_costs_nothing(B):
    fr, toks, logs = frames(shift={"O-ALL": 0.0, "K-SHUF": 0.0})
    r = XR.analyse(fr, toks, logs, B, CFG)
    assert r["X-TACK"]["verdict"] == "DECORATIVE" and r["X-TACO"]["verdict"] == "NO-HEADROOM"
    assert "MANDATORY" in r["l8_consequence"]


def test_real_estimator_adverse(B):
    fr, toks, logs = frames(shift={"K-SHUF": 0.05})
    assert XR.analyse(fr, toks, logs, B, CFG)["X-TACK"]["verdict"] == "ADVERSE"


def test_a_wrong_bootstrap_config_is_refused(B):
    fr, toks, logs = frames()
    with pytest.raises(SystemExit):
        XR.analyse(fr, toks, logs, B, {"n_boot": 200, "seed": 0})


# ---- artifact controls over real tiny rolls -----------------------------------------------------------------------------------------------------
def _roll(root, arm, tmp, **kw):
    d = os.path.join(root, f"roll_{arm}", "bridge")
    probe, fb, _ = TN.run_arm(arm, d, **kw)
    # a minimal seam + record, as the bridge / probe write them
    for s, name in ((0, "R8_LEGAL"), (1, "R8_LEGAL_s1")):
        toks = [t for (sd, t) in fb.outs if sd == s]
        np.savez(os.path.join(d, f"seam_{name}.npz"), token=np.asarray(toks), poses=np.stack([fb.outs[(s, t)]["traj"].float().numpy()[0] for t in toks]))
    json.dump({"rc": 0, "counts": probe.counts}, open(os.path.join(d, TP.RECORD_NAME), "w"))
    return d


def test_artifact_controls_pass_on_real_rolls_and_go_red_on_a_tampered_one(tmp_path):
    root = str(tmp_path)
    gt = TN.write_gt(os.path.join(root, "gt.npz"))
    g = TP.GT(gt)
    own = _roll(root, "OWN", tmp_path, gt=gt)
    tab = TP.table_from_own_dump([os.path.join(own, "tac_OWN_s0.npz"), os.path.join(own, "tac_OWN_s1.npz")])
    tp = os.path.join(root, "t.json")
    json.dump(tab, open(tp, "w"))
    _roll(root, "SELF", tmp_path)
    _roll(root, "K-CUT", tmp_path, table=tp)
    _roll(root, "K-SHUF", tmp_path, gt=gt, donor=own)
    for arm, kw in (("O-SHARP", {"donor": own}), ("O-HYP", {"gt": gt}), ("O-GOAL2", {"gt": gt}), ("O-ALL", {"gt": gt})):
        _roll(root, arm, tmp_path, **kw)
    c = XR.artifact_controls(root, g, list(TN.TOKENS))
    # the sample here has len(TOKENS) tokens x 2 seeds, exactly what the record counts
    failed = {k: v for k, v in c.items() if isinstance(v, dict) and v.get("pass") is False}
    assert not failed, failed
    assert c["C2_self_equals_own_s0"]["n_compared"] == len(TN.TOKENS)
    # RED: tamper SELF's seam -> C2 must fail
    p = os.path.join(root, "roll_SELF", "bridge", "seam_R8_LEGAL.npz")
    z = dict(np.load(p))
    z["poses"] = z["poses"] + 1e-6
    np.savez(p, **z)
    assert XR.artifact_controls(root, g, list(TN.TOKENS))["C2_self_equals_own_s0"]["pass"] is False
    # RED: K-CUT that replaced nothing (a dump equal to OWN) -> the differs-from-OWN control fails
    kd = os.path.join(root, "roll_K-CUT", "bridge")
    for s in (0, 1):
        np.savez(os.path.join(kd, f"tac_K-CUT_s{s}.npz"), **dict(np.load(os.path.join(own, f"tac_OWN_s{s}.npz"))))
    assert XR.artifact_controls(root, g, list(TN.TOKENS))["C4_kcut_every_replaced_tensor_differs_s0"]["pass"] is False


def test_mkconst_roundtrips_through_the_loader(tmp_path):
    root = str(tmp_path)
    gt = TN.write_gt(os.path.join(root, "gt.npz"))
    own = _roll(root, "OWN", tmp_path, gt=gt)
    out = os.path.join(root, "c.json")
    assert XR.main(["mkconst", "--own-dump", os.path.join(own, "tac_OWN_s0.npz"), os.path.join(own, "tac_OWN_s1.npz"), "--out", out]) == 0
    t = TP.load_const_table(out)
    assert t["lat_prior"].shape == (8,) and t["cons_lat8"].shape == (8, 2)
    with pytest.raises(TP.ProbeRefused):
        TP.load_const_table(out, "0" * 32)


def test_families_missing_is_incomplete_never_silent(tmp_path):
    r = XR.read_families(str(tmp_path), XR.ARMS_SCORED)
    assert r["complete"] is False and len(r["missing"]) == 2 * (len(XR.ARMS_SCORED) - 1)
