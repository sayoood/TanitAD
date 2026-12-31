"""SCR-REWEIGHT core tests (CPU, numpy/scipy, no torch).  Every control of PREREG sec. 6 has a test AND a deliberate-regression (RED) arm."""
import json
import os
import sys

import numpy as np
import pytest

import scr_core as S

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth  # noqa: E402

from conftest import NAVSIM_CI  # noqa: E402


@pytest.fixture(scope="module")
def ci():
    return S.load_navsim_ci(NAVSIM_CI)


def _seed_data(planted=True, break_pick=False, per_log=4):
    toks, logs = synth.token_logs(per_log)
    sd = {}
    for k, name in (("s0", 0), ("s1", 1)):
        fan, sub = synth.make_seed(toks, name, planted=planted, break_pick=break_pick)
        sd[k] = {"fan": fan, "token": list(toks), "X": S.build_features(fan), "A": S.allowed_set(fan), "P": sub["pdms"], "sub": sub,
                 "sel": fan["sel_idx"], "logs": logs}
    return sd, logs


# ---------------------------------------------------------------------------------------------------------------- e9 replica + features
def test_e9_reach_only():
    key = np.array([[3.0, 2.0, 1.0]])
    assert S.e9_rank_np(key, reach=np.array([[False, True, True]])).tolist() == [[-np.inf, 2.0, 1.0]]


def test_e9_ceil_dead_row_keeps_reach_only_ranking():
    key = np.array([[3.0, 2.0, 1.0]])
    out = S.e9_rank_np(key, reach=np.array([[True, True, True]]), ceil=np.array([[False, False, False]]))
    assert out.tolist() == [[3.0, 2.0, 1.0]]                    # no candidate under both masks -> reach-only ranking (refc_v3.py:1190-1193)


def test_e9_emit_dead_row_masks_the_unmasked_key():
    key = np.array([[3.0, 2.0, 1.0]])
    emit = np.array([[False, True, False]])
    assert S.e9_rank_np(key, emit=emit).argmax() == 1
    all_off = S.e9_rank_np(key, reach=np.array([[False, False, False]]), emit=np.array([[True, False, True]]))
    assert np.isfinite(all_off).tolist() == [[True, False, True]]   # dead row: `blended.masked_fill(~ek)` (the key, not the reach-masked rank)


def test_rel_len_floor_and_normaliser():
    a = np.zeros((1, 3, 8, 2))
    a[0, 0, :, 0] = np.arange(1, 9) * 0.1           # L = 0.8
    a[0, 1, :, 0] = np.arange(1, 9) * 0.2           # L = 1.6  -> max < 5 m: the whole row is 1
    assert S.rel_len(a).tolist() == [[1.0, 1.0, 1.0]]
    b = np.zeros((1, 2, 8, 2))
    b[0, 0, :, 0] = np.arange(1, 9) * 1.0           # L = 8
    b[0, 1, :, 0] = np.arange(1, 9) * 0.5           # L = 4
    assert np.allclose(S.rel_len(b), [[1.0, 0.5]])


def test_features_whitelist_guard_and_red_arm():
    S.assert_feature_whitelist(S.FEATURES)
    for bad in (S.FEATURES + ("true_pdms",), S.FEATURES[:-1], ("gt_progress",) + S.FEATURES[1:]):
        with pytest.raises(S.ScrRefused):
            S.assert_feature_whitelist(bad)                  # RED arm: a future-derived / unregistered feature list is refused


def test_build_features_refuses_a_dump_without_the_heads():
    fan, _ = synth.make_seed(["a", "b"], 0)
    del fan["r10_term_logits"]
    with pytest.raises(S.ScrRefused):
        S.build_features(fan)


def test_feature_sources_are_the_models_own_outputs_only():
    src = open(S.__file__, encoding="utf-8").read()
    assert S.ADMISSIBLE_SOURCES == ("sel_score_v3", "r10_term_logits", "anchor_traj")
    body = src[src.index("def build_features"):src.index("def standardise_stats")]
    for forbidden in ("pdms", "gt", "label", "future", "human", "ego_state"):
        assert forbidden not in body.lower().replace("_", " ").replace("ground", ""), forbidden


# ---------------------------------------------------------------------------------------------------------------- loss / gradients
def test_gradient_linear_matches_finite_differences():
    sd, _ = _seed_data(per_log=1)
    d = sd["s0"]
    Z = S.to_z(d["X"], d["A"], S.standardise_stats(d["X"], d["A"]))
    R = S.regret(d["P"], d["A"])
    w = np.random.default_rng(0).normal(size=Z.shape[-1])
    f = lambda w_: S.softmax_regret(Z @ w_, R, d["A"])[0]    # noqa: E731
    g = np.einsum("ic,ick->k", S.softmax_regret(Z @ w, R, d["A"])[1], Z)
    num = np.array([(f(w + 1e-6 * e) - f(w - 1e-6 * e)) / 2e-6 for e in np.eye(len(w))])
    assert np.allclose(g, num, rtol=1e-4, atol=1e-6)


def test_gradient_mlp_matches_finite_differences():
    sd, _ = _seed_data(per_log=1)
    d = sd["s0"]
    Z = S.to_z(d["X"], d["A"], S.standardise_stats(d["X"], d["A"]))[:6]
    A, R = d["A"][:6], S.regret(d["P"], d["A"])[:6]
    from scipy.optimize import check_grad  # noqa: F401
    k, h = Z.shape[-1], S.MLP_HIDDEN
    th = np.random.default_rng(1).normal(scale=0.3, size=S.mlp_n_params())

    def fun(t):
        W1, b1, w2 = S._mlp_unpack(t, k, h)
        a = np.tanh(Z @ W1 + b1)
        s = a @ w2
        loss, ds = S.softmax_regret(s, R, A)
        gw2 = np.einsum("ic,ich->h", ds, a)
        dp = ds[..., None] * w2 * (1 - a ** 2)
        return loss, np.concatenate([np.einsum("ick,ich->kh", Z, dp).ravel(), dp.sum((0, 1)), gw2])

    g = fun(th)[1]
    num = np.array([(fun(th + 1e-6 * e)[0] - fun(th - 1e-6 * e)[0]) / 2e-6 for e in np.eye(len(th))])
    assert np.allclose(g, num, rtol=1e-4, atol=1e-6)
    assert S.mlp_n_params() == 7 * 8 + 8 + 8 == 72


def test_model_sizes_within_the_card():
    assert len(S.FEATURES) == 7 <= 8                         # M1: at most ~8 weights
    assert S.mlp_n_params() <= 80                            # M2: the one slightly larger alternative


# ---------------------------------------------------------------------------------------------------------------- C1 identity (+ MUT), C2 oracle
def test_c1_identity_and_mutation_red():
    sd, _ = _seed_data()
    for d in sd.values():
        assert S.control_identity(d)["pass"] is True
        m = S.control_identity(d, mutate=True)
        assert m["pass"] is False and m["n_equal"] < m["n"]            # the control is only worth something if the mutated key FAILS it


def test_c1_fails_on_a_dump_that_disagrees_with_its_own_key():
    sd, _ = _seed_data(break_pick=True)
    assert S.control_identity(sd["s0"])["pass"] is False


def test_e_blended_weights_reproduce_the_pick_exactly_through_the_fit_path():
    sd, _ = _seed_data()
    d = sd["s0"]
    w = np.zeros(len(S.FEATURES))
    w[0] = S.W_START_SCALE
    Z = S.to_z(d["X"], d["A"], S.standardise_stats(d["X"], d["A"]))
    pk = np.argmax(np.where(d["A"], Z @ w, -np.inf), axis=1)
    assert np.array_equal(pk, d["sel"])


def test_c2_oracle_gain_equals_headroom():
    sd, _ = _seed_data()
    d = sd["s0"]
    c = S.control_oracle(d)
    g = S.gains(d["P"], d["sel"], S.oracle_picks(d["P"], d["A"])).mean()
    assert c["pass"] and abs(g - c["H"]) < 1e-9 and c["H"] > S.BAR_H_MIN


# ---------------------------------------------------------------------------------------------------------------- folds (C3)
def test_folds_log_and_drive_are_disjoint_and_cover_once():
    toks, logs = synth.token_logs(3)
    for unit, n in (("log", 30), ("drive", 7)):
        f = S.make_folds(logs, unit)
        assert len(f) == n
        assert S.check_folds(f, logs, len(logs))["pass"]


def test_c3_red_arm_a_fold_that_leaks_its_log_fails():
    toks, logs = synth.token_logs(3)
    f = S.make_folds(logs, "log")
    g, ev, fi = f[0]
    f[0] = (g, ev, np.concatenate([fi, ev[:1]]))             # one eval token also in the fit side
    assert S.check_folds(f, logs, len(logs))["pass"] is False


# ---------------------------------------------------------------------------------------------------------------- the fit finds a planted signal; a shuffled fit does not
def test_planted_signal_is_found_out_of_fold_and_shuffled_labels_find_nothing(ci):
    sd, logs = _seed_data(per_log=5)
    picks, st = S.cv_picks(sd, logs, model="linear", unit="log", maxiter=60)
    g = {k: float(S.gains(d["P"], d["sel"], picks[k]).mean()) for k, d in sd.items()}
    assert min(g.values()) > 3.0, g                          # planted: the heads carry q, blended only half of it
    w = np.median(np.asarray(st["w"]), 0)
    assert np.abs(w[1:6]).max() > np.abs(w[0]) * 0.5         # the fit moved weight onto the heads
    sh = [float(S.gains(d["P"], d["sel"], S.cv_picks(sd, logs, model="linear", unit="log", shuffle_seed=k, shuffle_mode="within", maxiter=60)[0][s]).mean())
          for k in range(3) for s, d in sd.items()]
    assert np.mean(sh) < S.SHUFFLE_MEAN_MAX + 1.5 and max(sh) < g["s0"] * 0.5, (sh, g)


def test_c4_within_row_shuffle_is_a_true_null_and_the_row_shuffle_is_not():
    """A world where a candidate SLOT is good on average (no scene information at all): the cross-token row shuffle still finds it, the within-row shuffle must not."""
    rng = np.random.default_rng(3)
    n, logs = 240, [f"2021.05.12.00.00.{i % 12:02d}_veh-{i % 3}_0_1" for i in range(240)]
    slot = np.linspace(0.0, 1.0, 149)
    sd = {}
    for k in ("s0", "s1"):
        X = rng.normal(size=(n, 149, 7))
        X[..., 6] = slot + 0.01 * rng.normal(size=(n, 149))
        P = np.clip(0.2 + 0.6 * slot + 0.05 * rng.normal(size=(n, 149)), 0, 1)
        A = np.ones((n, 149), bool)
        sd[k] = {"X": X, "A": A, "P": P, "sel": X[..., 0].argmax(1)}
    g = {}
    for mode in ("within", "rows"):
        pk, _ = S.cv_picks(sd, logs, unit="log", shuffle_seed=0, shuffle_mode=mode, maxiter=60)
        g[mode] = float(np.mean([S.gains(sd[k]["P"], sd[k]["sel"], pk[k]).mean() for k in sd]))
    assert g["rows"] > 10.0                       # the slot prior survives the cross-token shuffle: why it cannot be the control
    assert abs(g["within"]) < 5.0 < g["rows"]


def test_c4_within_row_shuffle_keeps_each_rows_labels_and_moves_only_survivors():
    rng = np.random.default_rng(0)
    P, A = rng.random((50, 149)), rng.random((50, 149)) > 0.4
    Q = S.shuffle_labels(P, A, np.random.default_rng(1), "within")
    assert np.array_equal(Q[~A], P[~A]) and not np.array_equal(Q, P)
    for i in range(50):
        assert np.array_equal(np.sort(Q[i, A[i]]), np.sort(P[i, A[i]]))
    with pytest.raises(S.ScrRefused):
        S.shuffle_labels(P, A, rng, "tokens")


def test_no_signal_gives_no_pass(ci):
    """With NO planted structure the labels are independent of every feature: the out-of-fold gain is pure noise (about +-1.4 PDMS at 150 tokens, which is why the card
    needs the paired log-cluster interval and not a point), and the sealed outcome rule must not say PASS."""
    sd, logs = _seed_data(planted=False, per_log=8)
    picks, _ = S.cv_picks(sd, logs, model="linear", unit="log", maxiter=60)
    g, boots = {}, {}
    for k, d in sd.items():
        ar = np.arange(len(d["sel"]))
        boots[k] = S.paired_gain(ci, 100 * d["P"][ar, picks[k]], 100 * d["P"][ar, d["sel"]], d["logs"], 300)
        g[k] = boots[k]["delta"]
    assert abs(np.mean(list(g.values()))) < 3.0, g
    assert S.outcome(g, 10.0, g, boots)[0] != "PASS"


def test_survivor_set_drops_every_mask_and_the_dead_row_rule_holds():
    """Each of the three masks alone must remove its candidate from the set the fit may pick from (a dropped mask let all other tests pass: MM mutation 2026-12-13)."""
    n = 4
    base = {"anchor_traj": np.zeros((n, 149, 8, 2)), "reach_keep": np.ones((n, 149), bool), "ceil_keep": np.ones((n, 149), bool), "r8_emit_keep": np.ones((n, 149), bool)}
    assert S.allowed_set(base).all()
    for j, k in enumerate(("reach_keep", "ceil_keep", "r8_emit_keep")):
        f = {**base, k: base[k].copy()}
        f[k][:, 10 + j] = False
        A = S.allowed_set(f)
        assert not A[:, 10 + j].any() and A.sum() == n * 148, k
    f = {**base, "r8_emit_keep": np.zeros((n, 149), bool)}
    f["r8_emit_keep"][:, 5] = True
    f["reach_keep"] = base["reach_keep"].copy()
    f["reach_keep"][:, 5] = False                      # no candidate passes both: the emit mask decides alone (e9 dead-row rule)
    assert np.array_equal(S.allowed_set(f).nonzero()[1], np.full(n, 5))


def test_mlp_runs_and_is_deterministic():
    sd, logs = _seed_data(per_log=2)
    sub = {k: {**v} for k, v in sd.items()}
    a, _ = S.cv_picks(sub, logs[:], model="mlp", unit="drive", mlp_seed=1, maxiter=25)
    b, _ = S.cv_picks(sub, logs[:], model="mlp", unit="drive", mlp_seed=1, maxiter=25)
    assert all(np.array_equal(a[k], b[k]) for k in a)


# ---------------------------------------------------------------------------------------------------------------- outcome rule
def _b(lo, hi):
    return {"lo": lo, "hi": hi}


@pytest.mark.parametrize("g,gd,boots,H,want", [
    ({"s0": 1.4, "s1": 1.2}, {"s0": 0.9, "s1": 0.8}, {"s0": _b(0.3, 2.4), "s1": _b(0.1, 2.3)}, 10.0, "PASS"),
    ({"s0": 1.4, "s1": 1.2}, {"s0": 0.9, "s1": 0.8}, {"s0": _b(0.3, 2.4), "s1": _b(-0.1, 2.3)}, 10.0, "NULL"),        # one seed's CI touches 0
    ({"s0": 1.9, "s1": 0.2}, {"s0": 0.9, "s1": 0.8}, {"s0": _b(0.3, 2.4), "s1": _b(0.1, 2.3)}, 10.0, "NULL"),         # mean 1.05 but a seed < +0.5
    ({"s0": 1.4, "s1": 1.2}, {"s0": 0.9, "s1": 0.2}, {"s0": _b(0.3, 2.4), "s1": _b(0.1, 2.3)}, 10.0, "NULL"),         # leave-drive-out guard fails
    ({"s0": 0.9, "s1": 0.9}, {"s0": 0.9, "s1": 0.8}, {"s0": _b(0.3, 1.5), "s1": _b(0.1, 1.7)}, 10.0, "NULL"),         # below +1.0
    ({"s0": -1.4, "s1": -1.2}, {"s0": -0.9, "s1": -0.8}, {"s0": _b(-2.4, -0.3), "s1": _b(-2.3, -0.1)}, 10.0, "ADVERSE"),
    ({"s0": -1.4, "s1": 0.2}, {"s0": -0.9, "s1": 0.8}, {"s0": _b(-2.4, -0.3), "s1": _b(-1.3, 1.1)}, 10.0, "NULL"),
    ({"s0": 2.0, "s1": 2.0}, {"s0": 1.0, "s1": 1.0}, {"s0": _b(0.5, 3.0), "s1": _b(0.5, 3.0)}, 2.9, "NULL_NO_HEADROOM"),  # ceiling gate
])
def test_outcome_table(g, gd, boots, H, want):
    assert S.outcome(g, H, gd, boots)[0] == want


# ---------------------------------------------------------------------------------------------------------------- end to end on synthetic files
def _args(tmp, d, **kw):
    ns = dict(sample_inputs=d["inputs"], fan_s0=d["s0"]["fan"], fan_s1=d["s1"]["fan"], scores_s0=d["s0"]["scores"], scores_s1=d["s1"]["scores"], navsim_ci=NAVSIM_CI,
              out_dir=os.path.join(tmp, "out"), seam_s0="", seam_s1="", bridge_py="", nt_heldout=d["heldout"], nt_heldout_sha256="", n_boot=200, shuffles=2,
              expected_n=len(d["tokens"]), mlp=False)
    ns.update(kw)
    return type("A", (), ns)()


def _verdict(tmp):
    return json.load(open(os.path.join(tmp, "out", "SCR_FIT_VERDICT.json")))


def test_fit_eval_end_to_end_pass_on_a_planted_signal(tmp_path):
    d = synth.write_dump(str(tmp_path), per_log=6)
    assert S.fit_eval(_args(str(tmp_path), d)) == 0
    v = _verdict(str(tmp_path))
    assert v["controls_all_pass"], {k: c for k, c in v["controls"].items() if not c.get("pass")}
    assert v["outcome"] == "PASS" and v["G_two_seed_mean"] > 3.0
    assert v["controls"]["C5_leak_arm"]["pass"] and v["controls"]["C7_train_disjoint"]["n_in_heldout"] == 30
    assert v["controls"]["C4_shuffled_label"]["pass"]


def test_fit_eval_c4_is_the_within_row_shuffle_and_c4b_the_row_shuffle(tmp_path, monkeypatch):
    """Which shuffle decides is part of the card: C4 (a control) = 'within', C4b (beside) = 'rows', and a shuffle without a named mode is refused."""
    d, seen, real = synth.write_dump(str(tmp_path), per_log=2), [], S.shuffle_labels
    monkeypatch.setattr(S, "shuffle_labels", lambda P, A, rng, mode: (seen.append(mode), real(P, A, rng, mode))[1])
    S.fit_eval(_args(str(tmp_path), d, shuffles=1, n_boot=50))
    assert seen == ["within"] * 30 + ["rows"] * 30
    v = _verdict(str(tmp_path))
    assert "C4b_slot_prior_gain_x100" in v["beside"] and not any(k.startswith("C4b") for k in v["controls"])
    sd, logs = _seed_data(per_log=2)
    with pytest.raises(S.ScrRefused):
        S.cv_picks(sd, logs, unit="drive", shuffle_seed=0)


def test_fit_eval_no_signal_is_not_a_pass(tmp_path):
    d = synth.write_dump(str(tmp_path), planted=False, per_log=6)
    S.fit_eval(_args(str(tmp_path), d))
    v = _verdict(str(tmp_path))
    assert v["outcome"] in ("NULL", "ADVERSE", "NULL_NO_HEADROOM", "NO_OUTCOME_DRAWN_CONTROL_FAILED") and v["outcome"] != "PASS"


def test_fit_eval_red_arm_a_broken_dump_draws_no_outcome(tmp_path):
    d = synth.write_dump(str(tmp_path), break_pick=True, per_log=6)
    rc = S.fit_eval(_args(str(tmp_path), d))
    v = _verdict(str(tmp_path))
    assert rc == 3 and v["outcome"] == "NO_OUTCOME_DRAWN_CONTROL_FAILED" and v["controls"]["C1_identity_s0"]["pass"] is False


def test_fit_eval_red_arm_training_overlap_draws_no_outcome(tmp_path):
    d = synth.write_dump(str(tmp_path), per_log=6)
    held = json.load(open(d["heldout"]))
    held["heldout_logs"] = held["heldout_logs"][:-4]         # some sample logs are NOT in R10-SCR's training-exclusion list -> they were trained on
    json.dump(held, open(d["heldout"], "w"))
    S.fit_eval(_args(str(tmp_path), d))
    v = _verdict(str(tmp_path))
    assert v["controls"]["C7_train_disjoint"]["pass"] is False and v["outcome"] == "NO_OUTCOME_DRAWN_CONTROL_FAILED"


def test_fit_eval_red_arm_wrong_heldout_sha_fails_c7(tmp_path):
    d = synth.write_dump(str(tmp_path), per_log=6)
    S.fit_eval(_args(str(tmp_path), d, nt_heldout_sha256="0" * 64))
    assert _verdict(str(tmp_path))["controls"]["C7_train_disjoint"]["pass"] is False


def test_fit_eval_a_control_not_supplied_is_a_failure(tmp_path):
    d = synth.write_dump(str(tmp_path), per_log=6)
    S.fit_eval(_args(str(tmp_path), d, nt_heldout="", shuffles=0))
    v = _verdict(str(tmp_path))
    assert v["controls"]["C7_train_disjoint"]["pass"] is False and v["controls"]["C4_shuffled_label"]["pass"] is False
    assert v["outcome"] == "NO_OUTCOME_DRAWN_CONTROL_FAILED"


# ---------------------------------------------------------------------------------------------------------------- freeze / pick / confirm: the go gate
def test_freeze_roundtrip_and_apply(tmp_path):
    d = synth.write_dump(str(tmp_path), per_log=4)
    out = os.path.join(str(tmp_path), "w.json")
    a = type("A", (), dict(sample_inputs=d["inputs"], fan_s0=d["s0"]["fan"], fan_s1=d["s1"]["fan"], scores_s0=d["s0"]["scores"], scores_s1=d["s1"]["scores"], out=out))()
    assert S.freeze(a) == 0
    doc = json.load(open(out))
    assert doc["navtest_tokens_read"] == 0 and doc["features"] == list(S.FEATURES) and len(doc["w"]) == 7
    fan = S.load_npz(d["s0"]["fan"])
    idx = S.apply_frozen(doc, fan)
    assert idx.shape == fan["sel_idx"].shape and (idx != fan["sel_idx"]).mean() > 0.05        # a planted-signal rule changes picks
    doc["features"] = doc["features"][:-1]
    with pytest.raises(S.ScrRefused):
        S.apply_frozen(doc, fan)


def _conv(k):
    return np.concatenate([k, np.zeros(k.shape[:-1] + (1,), k.dtype)], -1)


def test_pick_refuses_without_go_and_on_a_wrong_weights_sha(tmp_path, monkeypatch):
    d = synth.write_dump(str(tmp_path), per_log=3)
    w = os.path.join(str(tmp_path), "w.json")
    S.freeze(type("A", (), dict(sample_inputs=d["inputs"], fan_s0=d["s0"]["fan"], fan_s1=d["s1"]["fan"], scores_s0=d["s0"]["scores"], scores_s1=d["s1"]["scores"], out=w))())
    sha = S.sha256_file(w)
    monkeypatch.setattr(S, "load_converter", lambda p: _conv)
    base = dict(fan=d["s0"]["fan"], seam=d["s0"]["seam"], weights=w, weights_sha256=sha, bridge_py="x", out_seam=os.path.join(str(tmp_path), "pick.npz"))
    with pytest.raises(S.ScrRefused, match="ZZREFUSE_no_go"):
        S.pick_main(type("A", (), {**base, "go_file": os.path.join(str(tmp_path), "nogo.txt")})())
    empty = os.path.join(str(tmp_path), "empty_go.txt")
    open(empty, "w").close()
    with pytest.raises(S.ScrRefused, match="ZZREFUSE_no_go"):
        S.pick_main(type("A", (), {**base, "go_file": empty})())                       # an EMPTY go file is no go
    go = os.path.join(str(tmp_path), "go.txt")
    open(go, "w").write("PI go 2026-12-xx\n")
    with pytest.raises(S.ScrRefused, match="ZZREFUSE_weights_sha"):
        S.pick_main(type("A", (), {**base, "go_file": go, "weights_sha256": "0" * 64})())
    # the e_blended identity gate of `pick`: this synthetic dump's sel_idx IS the blended pick, so with a go and the right sha the pick is written
    assert S.pick_main(type("A", (), {**base, "go_file": go})()) == 0
    z = np.load(base["out_seam"], allow_pickle=False)
    assert str(z["arm"]).startswith("SCRPICK_") and not str(z["arm"]).startswith("ORACLE")


def test_pick_red_arm_dump_whose_blended_pick_is_not_the_emitted_pick(tmp_path, monkeypatch):
    d = synth.write_dump(str(tmp_path), per_log=3, break_pick=True)
    w = os.path.join(str(tmp_path), "w.json")
    doc = {"features": list(S.FEATURES), "w": [3.0] + [0.0] * 6, "std": [1.0] * 7}
    json.dump(doc, open(w, "w"))
    go = os.path.join(str(tmp_path), "go.txt")
    open(go, "w").write("go\n")
    monkeypatch.setattr(S, "load_converter", lambda p: _conv)
    a = type("A", (), dict(fan=d["s0"]["fan"], seam=d["s0"]["seam"], weights=w, weights_sha256=S.sha256_file(w), go_file=go, bridge_py="x", out_seam=os.path.join(str(tmp_path), "p.npz")))()
    with pytest.raises(S.ScrRefused, match="ZZREFUSE_identity"):
        S.pick_main(a)


def test_confirm_read_refuses_without_go(tmp_path):
    kw = {k: "x" for k in ("inputs", "new_s0", "new_s1", "attr_s0", "attr_s1", "own_s0", "own_s1", "navsim_ci", "out_dir")}
    with pytest.raises(S.ScrRefused, match="ZZREFUSE_no_go"):
        S.confirm_read(type("A", (), {**kw, "go_file": os.path.join(str(tmp_path), "none"), "n_boot": 10, "expect_n": 12146})())


def test_confirm_read_on_synthetic_navtest_scores(tmp_path, ci):
    """own == attr, new = attr + a planted +0.6 on 40 % of tokens -> PASS; new == attr -> NULL with D exactly 0; own != attr -> the identity control FAILS."""
    import csv
    import gzip
    toks, logs = synth.token_logs(8)
    # 30 logs over 7 drives; the navtest bar needs the drive level to be able to rule (>= 8 drives) -> relabel to 12 drives
    logs = [f"2021.0{1 + (i // 4) % 9}.{10 + i // 4:02d}.00.00.00_veh-{35 + i // 40}_{i:05d}_{i + 5:05d}" for i in range(len(toks))]
    inp = os.path.join(str(tmp_path), "nt_inputs.json.gz")
    with gzip.open(inp, "wt", encoding="utf-8") as fh:
        json.dump({"tokens": {t: {"log_name": lg} for t, lg in zip(toks, logs)}}, fh)
    rng = np.random.default_rng(0)
    base = rng.uniform(0.3, 1.0, len(toks))
    bump = np.where(rng.random(len(toks)) < 0.4, 0.06, 0.0)

    def wr(name, v):
        p = os.path.join(str(tmp_path), name)
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["", "token", "valid", "score"])
            for i, (t, s) in enumerate(zip(toks, v)):
                w.writerow([i, t, True, s])
            w.writerow([len(toks), "average", True, float(np.mean(v))])
        return p

    gp = os.path.join(str(tmp_path), "go.txt")
    open(gp, "w").write("go\n")
    paths = {f"{k}_{s}": wr(f"{k}_{s}.csv", v) for s in ("s0", "s1") for k, v in (("attr", base), ("own", base), ("new", base + bump))}
    kw = dict(inputs=inp, navsim_ci=NAVSIM_CI, out_dir=os.path.join(str(tmp_path), "o"), go_file=gp, n_boot=200, expect_n=len(toks), **paths)
    S.confirm_read(type("A", (), kw)())
    v = json.load(open(os.path.join(str(tmp_path), "o", "SCR_CONFIRM_VERDICT.json")))
    assert v["controls_all_pass"] and v["mean_D"] > S.NT_BAR_D and v["outcome"] == "PASS"
    kw.update({f"new_{s}": paths[f"attr_{s}"] for s in ("s0", "s1")})                     # no change at all
    S.confirm_read(type("A", (), kw)())
    v = json.load(open(os.path.join(str(tmp_path), "o", "SCR_CONFIRM_VERDICT.json")))
    assert v["mean_D"] == 0.0 and v["outcome"] == "NULL"
    kw.update({f"own_{s}": paths[f"new_{s}"] for s in ("s0", "s1")})                       # RED arm: the own seam does not reproduce the banked attr scores
    S.confirm_read(type("A", (), kw)())
    v = json.load(open(os.path.join(str(tmp_path), "o", "SCR_CONFIRM_VERDICT.json")))
    assert v["outcome"] == "NO_OUTCOME_DRAWN_CONTROL_FAILED" and not v["controls"]["own_equals_banked_attr_s0"]["pass"]


def test_fit_eval_command_line_runs_isolated(tmp_path):
    """The runbook's own command, `python -I code/scr_core.py fit-eval ...`, in a fresh process: conftest's path setup hid that it could not import taniteval."""
    import subprocess
    a = _args(str(tmp_path), synth.write_dump(str(tmp_path), per_log=2))
    cmd = [sys.executable, "-I", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code", "scr_core.py"), "fit-eval"]
    for k in ("sample_inputs", "fan_s0", "fan_s1", "scores_s0", "scores_s1", "navsim_ci", "out_dir", "nt_heldout"):
        cmd += ["--" + k.replace("_", "-"), str(getattr(a, k))]
    cmd += ["--n-boot", "50", "--shuffles", "1", "--expected-n", str(a.expected_n)]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=str(tmp_path))
    assert "ZZSCRFIT" in r.stdout, r.stderr[-1500:]
    assert os.path.isfile(os.path.join(str(a.out_dir), "SCR_FIT_VERDICT.json"))
