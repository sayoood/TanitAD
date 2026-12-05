"""L7-NS-0 Stage A kit tests (CPU, synthetic, fast) + one real-data test (skipped when the data paths are absent)."""
import inspect
import json
import os
import re

import numpy as np
import pytest

import fan_headroom as FH
import l7ns0_rerank as R
from conftest import BUILD, NAVSIM_CI

# the prereg's list (section 2), typed out independently of the module's constant
PREREG_NAMES = ["sel_score", "refined_logits", "reach_keep", "sel_rank", "sel_score_minus_max", "cand_idx",
                "end_x", "end_y", "progress", "max_abs_y", "mean_speed", "final_seg_speed", "max_abs_long_accel", "end_heading",
                "max_abs_heading_change", "mean_abs_lat_offset", "d_end_x_vs_own", "d_end_y_vs_own", "d_progress_vs_own", "mean_l2_vs_own",
                "own_progress", "max_progress_reach_keep", "frac_reach_keep"]


def synth(n_logs=30, per_log=8, seed=0, own_is_argmax=True):
    rng = np.random.RandomState(seed)
    n = n_logs * per_log
    toks = np.asarray([f"t{i:05d}" for i in range(n)])
    logs = [f"log_{(i // per_log):02d}" for i in range(n)]
    vmax = rng.uniform(0.5, 8.0, (n, 1, 1))
    frac = np.linspace(0.1, 1, 8)[None, None, :]
    lat = rng.normal(0, 0.5, (n, R.N_CAND, 1)) * frac
    x = vmax * rng.uniform(0.2, 1.0, (n, R.N_CAND, 1)) * np.cumsum(np.ones(8) * 0.5)[None, None, :]
    traj = np.stack([x, lat], -1).astype(np.float32)
    pdms = np.clip(rng.uniform(0, 1, (n, R.N_CAND)), 0, 1)
    ss = (0.3 * pdms + rng.normal(0, 1, (n, R.N_CAND))).astype(np.float32)           # a weak, noisy ranker
    sel = ss.argmax(1) if own_is_argmax else rng.randint(0, R.N_CAND, n)
    fan = {"token": toks, "anchor_traj": traj, "sel_score": ss, "refined_logits": rng.normal(0, 1, (n, R.N_CAND)).astype(np.float32),
           "reach_keep": rng.uniform(0, 1, (n, R.N_CAND)) > 0.1, "sel_idx": sel.astype(np.int64)}
    return fan, pdms, {str(t): lg for t, lg in zip(toks, logs)}


# ---------------------------------------------------------------------------------------------------- features (C4)
def test_feature_names_and_order_equal_the_prereg_list():
    assert R.FEATURE_NAMES == PREREG_NAMES and len(PREREG_NAMES) == 23
    fan, _, _ = synth(n_logs=2, per_log=3)
    X, names = R.build_features(fan)
    assert names == PREREG_NAMES and X.shape == (6 * R.N_CAND, 23) and np.isfinite(X).all()


def test_builder_cannot_see_scores():
    assert list(inspect.signature(R.build_features).parameters) == ["fan"]
    src = inspect.getsource(R.build_features)
    for bad in ("pdms", "scores", "nc\"", "metric", "token_log", "navsim"):
        assert bad not in src, bad
    fan, pdms, _ = synth(n_logs=2, per_log=3)
    X0, _ = R.build_features(fan)
    fan2 = dict(fan, pdms=pdms, ep=pdms * 2, extra_garbage=np.ones(3))
    X1, _ = R.build_features(fan2)
    assert np.array_equal(X0, X1)
    # only the declared keys are read: removing everything else must still work
    X2, _ = R.build_features({k: fan[k] for k in R.FAN_KEYS_USED})
    assert np.array_equal(X0, X2)
    assert R.c4_features(PREREG_NAMES)["pass"] and not R.c4_features(PREREG_NAMES[::-1])["pass"]


def test_geometry_hand_computed_straight_and_turn():
    n, c = 1, R.N_CAND
    a = np.zeros((n, c, 8, 2))
    a[0, 0, :, 0] = 1.0 * np.arange(1, 9)                         # 2 m/s straight line
    a[0, 1, :, 0] = 1.0 * np.arange(1, 9)
    a[0, 1, 4:, 1] = np.arange(1, 5) * 1.0                        # last 4 knots move left too
    fan = {"anchor_traj": a, "sel_score": np.zeros((n, c)), "refined_logits": np.zeros((n, c)), "reach_keep": np.ones((n, c), bool),
           "sel_idx": np.array([0])}
    X, names = R.build_features(fan)
    f = {nm: X.reshape(n, c, -1)[0, :, i] for i, nm in enumerate(names)}
    assert f["end_x"][0] == 8.0 and f["end_y"][0] == 0.0 and np.isclose(f["progress"][0], 8.0)
    assert np.isclose(f["mean_speed"][0], 2.0) and np.isclose(f["final_seg_speed"][0], 2.0) and np.isclose(f["max_abs_long_accel"][0], 0.0)
    assert np.isclose(f["end_heading"][0], 0.0) and np.isclose(f["max_abs_heading_change"][0], 0.0)
    assert np.isclose(f["end_heading"][1], np.pi / 4) and np.isclose(f["max_abs_heading_change"][1], np.pi / 4)
    assert np.isclose(f["max_abs_y"][1], 4.0) and np.isclose(f["mean_abs_lat_offset"][1], (1 + 2 + 3 + 4) / 8)
    assert f["d_end_x_vs_own"][1] == 0.0 and f["d_end_y_vs_own"][1] == 4.0 and np.isclose(f["d_progress_vs_own"][1], 4 * (np.sqrt(2) - 1))
    assert f["mean_l2_vs_own"][0] == 0.0 and np.isclose(f["mean_l2_vs_own"][1], (1 + 2 + 3 + 4) / 8)
    assert np.isclose(f["own_progress"][5], 8.0) and f["frac_reach_keep"][0] == 1.0
    assert f["cand_idx"][7] == 7.0 and f["reach_keep"][0] == 1.0
    # sel_rank: 0 = top, ties -> lower index first
    assert f["sel_rank"][0] == 0.0 and f["sel_rank"][1] == 1.0 and f["sel_score_minus_max"][3] == 0.0


def test_stopped_tail_does_not_fake_heading_change():
    a = np.zeros((1, R.N_CAND, 8, 2))
    a[0, :, :4, 0] = np.arange(1, 5)
    a[0, :, 4:, 0] = 4.0                                          # stops: zero-length segments carry the last heading
    fan = {"anchor_traj": a, "sel_score": np.zeros((1, R.N_CAND)), "refined_logits": np.zeros((1, R.N_CAND)),
           "reach_keep": np.ones((1, R.N_CAND), bool), "sel_idx": np.array([0])}
    X, names = R.build_features(fan)
    assert X[0, names.index("max_abs_heading_change")] == 0.0 and X[0, names.index("final_seg_speed")] == 0.0


# ---------------------------------------------------------------------------------------------------- folds (C3)
def test_folds_are_log_disjoint_and_cover_every_token_once():
    fan, _, tlog = synth()
    folds = R.make_folds(list(fan["token"]), tlog)
    c3 = R.c3_folds(folds, list(fan["token"]), tlog)
    assert c3["pass"] and c3["fold_test_log_counts"] == [6] * 5
    logs = sorted(set(tlog.values()))
    assert folds[2]["test_logs"] == [lg for i, lg in enumerate(logs) if i % 5 == 2]
    # a deliberately broken fold must fail C3
    bad = {k: dict(v) for k, v in folds.items()}
    bad[0]["train_idx"] = np.concatenate([bad[0]["train_idx"], bad[0]["test_idx"][:3]])
    bad[0]["train_logs"] = bad[0]["train_logs"] + bad[0]["test_logs"][:1]
    assert not R.c3_folds(bad, list(fan["token"]), tlog)["pass"]


# ---------------------------------------------------------------------------------------------------- pick / ties
def test_tie_rule_prefers_better_sel_score_rank():
    pred = np.array([[1.0, 1.0, 0.5, 1.0]])
    ss = np.array([[0.1, 0.7, 0.9, 0.3]])
    assert R.pick_from_pred(pred, ss)[0] == 1                     # among the tied top (0,1,3) the highest sel_score
    assert R.pick_from_pred(np.array([[0.2, 0.9, 0.1, 0.4]]), ss)[0] == 1
    assert R.pick_from_pred(np.array([[1.0, 1.0]]), np.array([[0.5, 0.5]]))[0] == 0   # equal sel_score -> lower index


# ---------------------------------------------------------------------------------------------------- controls C1 C1-MUT C2
def test_c1_identity_and_c1_mut():
    fan, pdms, _ = synth()
    c1 = R.c1_identity(fan["sel_score"], fan["sel_idx"], pdms)
    assert c1["pass"] and c1["n_pick_eq_sel_idx"] == len(pdms) and c1["G"] == 0.0
    pick = R.pick_from_pred(fan["sel_score"].astype(np.float64), fan["sel_score"])
    assert np.array_equal(pick, fan["sel_idx"])
    mut = R.c1_identity(fan["sel_score"], fan["sel_idx"], pdms, mutate=True)
    assert mut["pass"] and mut["frac_pick_ne_sel_idx"] >= 0.95 and mut["G"] != 0.0 and not mut["c1_condition_holds"]   # it FAILS C1, so the control passes


def test_c1_sealed_fails_when_own_pick_is_not_the_argmax_and_amendment1_does_not():
    """MM 2026-12-03, AMENDMENT-1: the real fans' sel_idx is the argmax of the POST-graft score (refc_v3.py:2151-2165), not of the dumped
    sel_score.  The sealed predictor fails there; the amended one_hot(sel_idx) passes; C1-MUT is unchanged and still fails C1."""
    fan, pdms, _ = synth()
    sel = fan["sel_idx"].copy()
    sel[:5] = (sel[:5] + 1) % R.N_CAND
    assert not R.c1_identity(fan["sel_score"], sel, pdms, variant="sealed")["pass"]
    a1 = R.c1_identity(fan["sel_score"], sel, pdms, variant="amendment1")
    assert a1["pass"] and a1["n_pick_eq_sel_idx"] == len(sel) and a1["G"] == 0.0
    assert R.c1_identity(fan["sel_score"], sel, pdms)["variant"].startswith("AMENDMENT-1")   # the default is the amendment
    mut = R.c1_identity(fan["sel_score"], sel, pdms, mutate=True)
    assert mut["pass"] and not mut["c1_condition_holds"]
    import pytest
    with pytest.raises(ValueError):
        R.c1_identity(fan["sel_score"], sel, pdms, variant="argmax")


def test_c2_oracle_reproduces_known_h():
    pdms = np.zeros((4, R.N_CAND))
    pdms[:, 5] = [1.0, 0.5, 0.2, 0.0]
    pdms[:, 9] = 0.1
    sel = np.array([9, 9, 9, 9])
    ss = np.zeros((4, R.N_CAND))
    expected = 100 * np.mean([0.9, 0.4, 0.1, 0.0])
    c2 = R.c2_oracle(pdms, sel, ss, expected)
    assert c2["pass"] and abs(c2["G_oracle"] - expected) < 1e-12
    assert not R.c2_oracle(pdms, sel, ss, expected + 0.01)["pass"]


# ---------------------------------------------------------------------------------------------------- leak arm
def test_leak_arm_reaches_08_of_h_on_synthetic_data():
    fan, pdms, tlog = synth(seed=3, own_is_argmax=False)
    toks = list(fan["token"])
    folds = R.make_folds(toks, tlog)
    X, _ = R.build_features(fan)
    Xl = np.concatenate([X, pdms.reshape(-1, 1)], axis=1)
    pred, held = R.cv_predictions(Xl, pdms, folds, 0, fold_ids=[0])
    pk = R.pick_from_pred(pred[held], fan["sel_score"][held])
    g = R.gap100(pdms[held], pk, fan["sel_idx"][held]).mean()
    own, orc, _ = FH.own_and_oracle(pdms[held], fan["sel_idx"][held])
    h = 100 * (orc - own).mean()
    assert g >= 0.8 * h, (g, h)
    # and without the leak the weak features cannot reach it (the arm is informative)
    pred0, held0 = R.cv_predictions(X, pdms, folds, 0, fold_ids=[0])
    g0 = R.gap100(pdms[held0], R.pick_from_pred(pred0[held0], fan["sel_score"][held0]), fan["sel_idx"][held0]).mean()
    assert g0 < 0.8 * h


# ---------------------------------------------------------------------------------------------------- outcome rules
CELLS = [(0, "s0"), (0, "s1"), (1, "s0"), (1, "s1")]


def _draw(g, lo, ft=0.1, fi=0.1):
    G = dict(zip(CELLS, g if isinstance(g, list) else [g] * 4))
    L = dict(zip(CELLS, lo if isinstance(lo, list) else [lo] * 4))
    return R.draw_outcome(G, L, {"s0": ft, "s1": ft}, {0: fi, 1: fi}, CELLS)["outcome"]


def test_outcome_boundaries():
    assert _draw(1.0, 0.01) == "PASS"                              # G >= 1.0 inclusive
    assert _draw(0.9999, 0.01) == "WEAK"
    assert _draw(1.0, [0.01, 0.01, 0.01, 0.0]) == "WEAK"          # one lower bound == 0 is not > 0
    assert _draw(1.0, [0.01, -0.5, -0.5, -0.5]) == "WEAK"
    assert _draw(1.0, -0.1) == "FAIL"                              # no lower bound > 0
    assert _draw(1.0, None) == "FAIL"
    assert _draw([2.0, 2.0, 2.0, 0.0], 0.1) == "FAIL"             # any G <= 0
    assert _draw([2.0, 2.0, 2.0, -0.01], 0.1) == "FAIL"
    assert _draw(2.0, 0.1, ft=1.0, fi=0.5) == "WEAK"              # G == 2 x max floor is not > 2 x floor
    assert _draw(2.0001, 0.1, ft=1.0, fi=0.5) == "PASS"
    assert _draw(3.0, 0.1, ft=0.1, fi=1.6) == "WEAK"              # the inference floor binds too
    # per-cell floor vs global-max variant are both reported
    G = dict(zip(CELLS, [5.0, 5.0, 5.0, 5.0]))
    d = R.draw_outcome(G, dict(zip(CELLS, [1.0] * 4)), {"s0": 0.1, "s1": 3.0}, {0: 0.1, 1: 0.1}, CELLS)
    assert d["all_G_gt_2x_floor_per_cell"] is False            # s1 cells: floor 3.0 -> need > 6


# ---------------------------------------------------------------------------------------------------- end to end (synthetic, fast model)
def _write_synth(tmp_path, n_logs=30, per_log=8):
    fan, pdms, tlog = synth(n_logs=n_logs, per_log=per_log)
    paths = {}
    for sd in ("s0", "s1"):
        rng = np.random.RandomState(7 if sd == "s0" else 8)
        f = dict(fan)
        f["sel_score"] = (fan["sel_score"] + rng.normal(0, 0.01, fan["sel_score"].shape)).astype(np.float32)
        f["sel_idx"] = f["sel_score"].argmax(1).astype(np.int64)
        np.savez(tmp_path / f"fan_{sd}.npz", **f)
        d = tmp_path / f"scores_{sd}"
        d.mkdir()
        for i, t in enumerate(fan["token"]):
            np.savez(d / f"{t}.npz", **{s: pdms[i] for s in FH.SUBS})
        paths[sd] = f
    toks = [str(t) for t in fan["token"]]
    json.dump({"tokens": toks, "token_log": tlog}, open(tmp_path / "tok.json", "w"))
    h = {}
    for sd in ("s0", "s1"):
        own, orc, _ = FH.own_and_oracle(pdms, paths[sd]["sel_idx"])
        h[sd] = {"H": round(float(100 * (orc - own).mean()), 4)}
    json.dump({"seeds": h}, open(tmp_path / "banked.json", "w"))
    return len(toks), h


def _args(tmp_path, n, out, extra=()):
    return ["--fan-s0", str(tmp_path / "fan_s0.npz"), "--fan-s1", str(tmp_path / "fan_s1.npz"), "--scores-s0", str(tmp_path / "scores_s0"),
            "--scores-s1", str(tmp_path / "scores_s1"), "--tokens-json", str(tmp_path / "tok.json"), "--navsim-ci", NAVSIM_CI,
            "--banked-verdict", str(tmp_path / "banked.json"), "--expected-n", str(n), "--out", str(out), *extra]


def test_end_to_end_full_run_writes_everything_and_draws_an_outcome(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "HGB_PARAMS", dict(R.HGB_PARAMS, max_iter=15, min_samples_leaf=50))
    n, h = _write_synth(tmp_path)
    out = tmp_path / "out"
    assert R.main(_args(tmp_path, n, out)) == 0
    v = json.load(open(out / "L7NS0_VERDICT.json"))
    assert v["controls_all_pass"] is True, [k for k, c in v["controls"].items() if not c["pass"]]
    assert v["outcome"] in ("PASS", "WEAK", "FAIL")
    line = open(out / "read.out").read().strip()
    assert line.startswith("ZZL7NS0 ") and json.loads(line[8:])["outcome"] == v["outcome"]
    for cell in ("train0_s0", "train0_s1", "train1_s0", "train1_s1"):
        z = np.load(out / f"picks_{cell}.npz")
        assert len(z["token"]) == n and z["pick_idx"].shape == (n,) and z["sel_idx"].shape == (n,)
        c = v["cells"][cell]
        assert {"G", "interval", "H_same_tokens", "captured_share_G_over_H", "frac_pick_ne_own", "per_subscore_gap_pick_minus_own_x100",
                "own_score_only_baseline"} <= set(c)
    assert set(v["F_train_per_inference_seed"]) == {"s0", "s1"} and set(v["F_inf_per_training_seed"]) == {"0", "1"}
    assert abs(v["controls"]["C2_s0"]["G_oracle"] - h["s0"]["H"]) < 1e-4


def test_end_to_end_control_failure_withholds_the_outcome_but_writes_everything(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "HGB_PARAMS", dict(R.HGB_PARAMS, max_iter=5, min_samples_leaf=50))
    n, h = _write_synth(tmp_path)
    json.dump({"seeds": {"s0": {"H": h["s0"]["H"] + 0.5}, "s1": h["s1"]}}, open(tmp_path / "banked.json", "w"))      # C2 must fail
    out = tmp_path / "out"
    R.main(_args(tmp_path, n, out))
    v = json.load(open(out / "L7NS0_VERDICT.json"))
    assert v["controls_all_pass"] is False and not v["controls"]["C2_s0"]["pass"]
    assert v["outcome"] == "NO_OUTCOME_DRAWN_CONTROL_FAILED" and v["outcome_if_controls_had_passed_UNADMISSIBLE"] in ("PASS", "WEAK", "FAIL")
    assert len(list(out.glob("picks_*.npz"))) == 4 and (out / "read.out").exists()


def test_smoke_mode_is_never_an_outcome(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "HGB_PARAMS", dict(R.HGB_PARAMS, max_iter=5, min_samples_leaf=50))
    n, _ = _write_synth(tmp_path)
    out = tmp_path / "out"
    R.main(_args(tmp_path, n, out, ["--smoke"]))
    v = json.load(open(out / "L7NS0_VERDICT.json"))
    assert v["outcome"] == "SMOKE_NO_OUTCOME" and v["smoke"] is True


def test_missing_scores_refuse(tmp_path, monkeypatch):
    n, _ = _write_synth(tmp_path)
    os.remove(tmp_path / "scores_s1" / "t00003.npz")
    out = tmp_path / "out"
    assert R.main(_args(tmp_path, n, out)) == 2
    assert json.load(open(out / "L7NS0_VERDICT.json"))["outcome"] == "NO_OUTCOME_DRAWN_INCOMPLETE_INPUT"


# ---------------------------------------------------------------------------------------------------- pod scripts
def test_pod_scripts_have_no_crlf_and_use_the_prereg_layout():
    pod = os.path.join(BUILD, "pod")
    names = [f for f in os.listdir(pod) if f.endswith((".sh", ".py"))]
    assert "pod_l7ns0_fam.sh" in names
    for f in names:
        assert b"\r" not in open(os.path.join(pod, f), "rb").read(), f
    sh = open(os.path.join(pod, "pod_l7ns0_fam.sh"), encoding="utf-8").read()
    assert sh.startswith("#!/bin/bash") and "/workspace/r8ns/x2x3kit/pod_common.sh" in sh
    for must in ("picks_train0_s0.npz", "picks_train0_s1.npz", "paired_families_navsim", "--seam-a", "--seam-b", "l7ns0_mkseam.py", "ZZREFUSE_missing_input"):
        assert must in sh, must


# ---------------------------------------------------------------------------------------------------- real data
D = "E:/Projects/TanitAD-artifacts/mm/x2pod/fanhead_out/workspace/r8ns/nt/x2x3/fanhead"
TOK = os.path.join(BUILD, "inputs", "NAVTRAIN_SAMPLE_TOKENS.json")
REAL = os.path.join(D, "roll_fh12478/bridge/fan_R8_LEGAL.npz")


@pytest.mark.skipif(not (os.path.exists(REAL) and os.path.isdir(os.path.join(D, "scores_s0")) and os.path.exists(TOK)), reason="real data absent")
def test_real_c2_reproduces_banked_h_and_c3_on_the_real_token_log():
    fan = FH.load_fan(REAL)
    toks = [str(t) for t in fan["token"]]
    tl = json.load(open(TOK, encoding="utf-8"))["token_log"]
    sub, missing = FH.load_scores(os.path.join(D, "scores_s0"), toks)
    assert sub is not None and not missing
    c2 = R.c2_oracle(sub["pdms"], fan["sel_idx"], fan["sel_score"], 9.9736)
    assert c2["pass"] and abs(c2["G_oracle"] - 9.9736) < 1e-4, c2
    folds = R.make_folds(toks, tl)
    c3 = R.c3_folds(folds, toks, tl)
    assert c3["pass"] and c3["n_logs"] == 30 and c3["fold_test_log_counts"] == [6] * 5
    X, names = R.build_features(fan)
    assert names == PREREG_NAMES and X.shape == (2089 * 149, 23) and np.isfinite(X).all()
