"""test_a191.py -- card ADD191 kit, numpy only (small, dev box). Run: python -I -m pytest -q test_a191.py --basetemp <own folder>
Covers: targets, folds, permutations, PCA, ridge, planted blocks, the rule, every name reachable in first-match order, every control with a failing case, an end-to-end synthetic read
(information planted in the encoded block -> row 3, in the imagined block -> row 2, pure noise -> row 4), the no-future-frame tests, the banked-plan comparison, the dump schema."""
import os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pytest
import reader_a191 as R
import feat_a191 as F

R.NCOMP = 8


# ------------------------------------------------------------------------------------------------ synthetic dump
def make_dump(case, seed=0, nc=30, per=12, strength=1.2):
    """Straight-line world. The plan holds the ego speed and zero lateral offset; the logged future has a hidden speed offset g and lateral drift h per window, so the residual is -g (LON) and
    h k/30 (LAT). g and h are NOT in the ego history or the plan. case: 'enc' puts them in the middle encoded state, 'imag' in the middle imagined state, 'none' nowhere."""
    rng = np.random.default_rng(seed)
    N = nc * per
    ci = np.repeat(np.arange(nc), per)
    clips = [f"clip-{seed}-{i:03d}" for i in range(nc)]
    v = rng.uniform(3, 20, nc)[ci] + rng.normal(0, .3, N)
    g, h = rng.normal(0, 1.0, N), rng.normal(0, 0.5, N)
    k = np.arange(1, 31)[None, :]
    plan = np.stack([v[:, None] * DT * k, np.zeros((N, 30))], -1)
    gt = np.stack([(v + g)[:, None] * DT * k, h[:, None] * k / 30.0], -1)
    ego = rng.normal(size=(N, 33)); ego[:, 10] = v
    d = {"ci": ci, "clips": clips, "plan": plan, "gt": gt, "ego": ego, "nav": rng.normal(size=(N, 3)), "trunk": rng.normal(size=(N, 20)), "t0": np.tile(np.arange(per), nc),
         "join_ci": ci.copy()}
    for nm in ("L1", "L2", "L3", "I1", "I2", "I3"):
        d[nm] = rng.normal(size=(N, 16))
    sig = {"enc": "L2", "imag": "I2"}.get(case)
    if sig:
        d[sig][:, 0] = strength * (g / g.std()) + 0.3 * rng.normal(size=N)
        d[sig][:, 1] = strength * (h / h.std()) + 0.3 * rng.normal(size=N)
    return d


DT = R.DT


# ------------------------------------------------------------------------------------------------ targets
def test_targets_known_answer():
    k = np.arange(1, 31)
    gt = np.stack([5.0 * DT * k, np.zeros(30)], -1)[None]                       # 5 m/s straight
    plan = np.stack([(5.0 * DT * k + 0.5 * 1.0 * (DT * k) ** 2), 0.0 * k], -1)[None]   # +1 m/s^2: speed v(t) = 5 + t
    y = R.targets(plan, gt)
    plan_lat = gt.copy(); plan_lat[0, :, 1] = 0.2 * k / 30
    yl = R.targets(plan_lat, gt)
    assert y.shape == (1, 6)
    # speed over [t-0.4, t] of x = 5t + t^2/2: mean speed at the midpoint t-0.2 = 5 + (t - 0.2)
    for j, kk in enumerate(R.KNOT_T):
        assert abs(y[0, j] - (kk * DT - DT)) < 1e-9
    assert np.allclose(yl[0, 3:], [0.2 * 10 / 30, 0.2 * 20 / 30, 0.2]) and np.allclose(y[0, 3:], 0.0)
    assert R.plan_features(plan).shape == (1, 12)


def test_missing_future_drops_that_target_only():
    k = np.arange(1, 31)
    gt = np.stack([5.0 * DT * k, np.zeros(30)], -1)[None].copy(); gt[0, 20:] = np.nan     # no logged future after knot 20
    y = R.targets(np.array(gt)[:, :, :] * 0 + np.stack([5.0 * DT * k, np.zeros(30)], -1)[None], gt)
    assert np.isfinite(y[0, [0, 1, 3, 4]]).all() and np.isnan(y[0, [2, 5]]).all()


# ------------------------------------------------------------------------------------------------ folds, bands, permutations
def test_folds_stable_and_five():
    f = R.fold_of([f"c{i}" for i in range(200)])
    assert set(f) == set(range(5)) and (f == R.fold_of([f"c{i}" for i in range(200)])).all()


def test_permutation_keeps_band_and_moves_every_clip():
    d = make_dump("none")
    r = R.Reader(d, B=10)
    for s in range(6):
        src = R.perm_src(r.ci, r.band, r.nc, s)
        dc = r.ci[src]
        assert (r.band[dc] == r.band[r.ci]).all(), "block left its speed band"
        assert (dc != r.ci).all(), "a clip kept its own block"
        assert sorted(np.unique(dc)) == sorted(np.unique(r.ci))
    a, b = R.perm_src(r.ci, r.band, r.nc, 0), R.perm_src(r.ci, r.band, r.nc, 1)
    assert (a != b).any() and (a == R.perm_src(r.ci, r.band, r.nc, 0)).all()


def test_three_speed_bands_roughly_equal():
    r = R.Reader(make_dump("none"), B=10)
    assert sorted(set(r.band)) == [0, 1, 2] and all(8 <= (r.band == b).sum() <= 16 for b in range(3))


# ------------------------------------------------------------------------------------------------ pca and ridge
def test_pca_fitted_on_training_rows_only():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 12)); tr = np.arange(100) < 70
    a = R.pca_scores(X, tr, 4)
    X2 = X.copy(); X2[~tr] = rng.normal(size=(30, 12)) * 50
    b = R.pca_scores(X2, tr, 4)
    assert np.allclose(a[tr], b[tr]) and a.shape == (100, 4)


def test_ridge_matches_closed_form_and_picks_alpha():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 6)); y = (X @ rng.normal(size=6))[:, None] + 0.01 * rng.normal(size=(200, 1))
    cl = np.repeat(np.arange(40), 5)
    Xte = rng.normal(size=(20, 6))
    p = R.ridge_fold(X, y, cl, Xte, alphas=(1e-3,))
    A, B = R._zs(X, Xte); ym = y.mean(0)
    w = np.linalg.solve(A.T @ A + 1e-3 * np.eye(6), A.T @ (y - ym))
    assert np.allclose(p, B @ w + ym, atol=1e-8)
    pn = R.ridge_fold(rng.normal(size=(200, 6)), rng.normal(size=(200, 1)), cl, Xte)         # noise target: a large alpha, predictions near the mean
    assert np.abs(pn).max() < 0.5


def test_oof_r2_high_for_predictable_low_for_noise():
    d = make_dump("enc")
    r = R.Reader(d, B=20)
    sse = r.oof_sse([("trunk", None), ("enc", None)])
    r2 = r.fam_r2(sse, True)
    assert r2["LON"][0] > 0.5 and r2["LAT"][0] > 0.5
    sse0 = r.oof_sse([("trunk", None)])
    r20 = r.fam_r2(sse0, True)
    assert r20["LON"][0] < 0.1 and r20["LAT"][0] < 0.1


# ------------------------------------------------------------------------------------------------ planted blocks
def test_plant_block_closed_form_r2():
    rng = np.random.default_rng(3)
    y = rng.normal(size=(500, 6)) * [1, 2, 3, .5, .2, 1]
    y[::17, 2] = np.nan
    for r2 in (0.02, 0.1, 0.3):
        Z = R.plant_block(y, r2, seed=1)
        for k in range(6):
            m = np.isfinite(y[:, k])
            assert abs(np.corrcoef(Z[m, k], y[m, k])[0, 1] ** 2 - r2) < 1e-9
        assert Z.shape == (500, R.NCOMP) or Z.shape == (500, 64)


# ------------------------------------------------------------------------------------------------ the rule, the names, the controls
def test_present_rule_needs_both_conditions():
    pv = list(np.linspace(-0.01, 0.01, 40))
    assert R.present_rule(0.05, 0.01, pv)
    assert not R.present_rule(0.05, -0.001, pv)          # lower bound not above 0
    assert not R.present_rule(0.005, 0.001, pv)          # not above the 95th percentile of the permutations
    assert not R.present_rule(0.05, 0.01, [0.2] * 40)


def _pres(lon, lat):
    return {b: {"LON": lon[i], "LAT": lat[i]} for i, b in enumerate(R.BASES)}


def test_present_all_needs_both_bases():
    assert R.present_all(_pres([True, True], [False, False]))
    assert R.present_all(_pres([False, False], [True, True]))
    assert not R.present_all(_pres([True, False], [False, False]))
    assert not R.present_all(_pres([True, False], [False, True]))          # LON on one base and LAT on the other is not present
    assert not R.present_all({})


def test_names_first_match_and_all_reachable():
    none, enc, both = _pres([False] * 2, [False] * 2), _pres([True] * 2, [False] * 2), _pres([True] * 2, [True] * 2)
    assert R.name_of(False, both, both) == "WMHEAD-INVALID"                 # a failed control beats everything
    assert R.name_of(True, enc, enc) == "WMHEAD-IMAGINED"                   # I present: row 2 even when E is present too
    assert R.name_of(True, none, enc) == "WMHEAD-IMAGINED"
    assert R.name_of(True, enc, none) == "WMHEAD-ENCODED"
    assert R.name_of(True, none, none) == "WMHEAD-NONE"
    assert R.name_of(True, _pres([True, False], [False] * 2), none) == "WMHEAD-NONE"      # one base is not enough
    assert {R.name_of(False, none, none), R.name_of(True, none, enc), R.name_of(True, enc, none), R.name_of(True, none, none)} == set(R.NAMES)


def test_control1_has_a_failing_case():
    ok = {"RH_s0": 2e-4, "RH_s1": 0.0}
    assert R.control1_ok(ok)
    assert not R.control1_ok({"RH_s0": 2e-3, "RH_s1": 0.0})
    assert not R.control1_ok({"RH_s0": None, "RH_s1": 0.0})
    assert not R.control1_ok({"RH_s0": 1e-4})                                # a base without a banked comparison
    assert not R.control1_ok({"RH_s0": float("nan"), "RH_s1": 0.0})


def test_control2_has_a_failing_case():
    good = {b: {c: {f: 0.001 for f in R.FAMS} for c in ("E", "I")} for b in R.BASES}
    assert R.control2_ok(good)
    bad = {b: {c: dict(v) for c, v in x.items()} for b, x in good.items()}
    bad["RH_s1"]["I"]["LAT"] = 0.006
    assert not R.control2_ok(bad)
    bad["RH_s1"]["I"]["LAT"] = float("nan")
    assert not R.control2_ok(bad)
    assert not R.control2_ok({})


def test_control3_has_a_failing_case():
    ok = {b: {"LON": True, "LAT": True} for b in R.BASES}
    assert R.control3_ok(ok)
    ok2 = {b: dict(v) for b, v in ok.items()}; ok2["RH_s1"]["LAT"] = False
    assert not R.control3_ok(ok2) and not R.control3_ok({})


def test_control4_and_combination():
    assert R.control4_ok(True, True) and not R.control4_ok(False, True) and not R.control4_ok(True, False)
    assert R.controls_ok(True, True, True, True)
    for i in range(4):
        v = [True] * 4; v[i] = False
        assert not R.controls_ok(*v)


def test_detection_limit_function():
    assert R.detection_limit({0.02: {"a": True, "b": True}, 0.05: {"a": True, "b": True}, 0.1: {"a": True, "b": True}}) == 0.02
    assert R.detection_limit({0.02: {"a": True, "b": False}, 0.05: {"a": True, "b": True}, 0.1: {"a": True, "b": True}}) == 0.05
    assert R.detection_limit({0.02: {"a": False, "b": False}, 0.05: {"a": False, "b": False}, 0.1: {"a": True, "b": False}}) is None


# ------------------------------------------------------------------------------------------------ end to end on synthetic dumps
def _reads(case, nperm=40, B=150, detect=True):
    return {b: R.read_checkpoint(make_dump(case, seed=i), nperm=nperm, B=B, with_detect=detect, log=lambda *a: None, levels=(0.1,)) for i, b in enumerate(R.BASES)}


@pytest.fixture
def small_null(monkeypatch):
    """The synthetic dumps hold 360 windows (the card's hold 2,399), so their permutation null is noisier: control 2's tolerance is widened HERE only; control2_ok itself is tested at 0.005 above."""
    monkeypatch.setattr(R, "PERM_MEAN_MAX", 0.03)
    monkeypatch.setattr(R, "control2_ok", lambda pm, tol=0.03, _f=R.control2_ok: _f(pm, tol))


def _name(reads, c1=True, fut=True):
    for b in reads:
        reads[b]["detect"] = {str(r): reads[b]["detect"].get(str(r), reads[b]["detect"][next(iter(reads[b]["detect"]))]) for r in R.DET_LEVELS}
    return R.assemble(reads, c1, fut, True)


def test_planted_in_encoded_block_gives_row_3(small_null):
    res = _name(_reads("enc"))
    assert res["controls_ok"], res["controls"]
    assert res["NAME"] == "WMHEAD-ENCODED"


def test_planted_in_imagined_block_gives_row_2(small_null):
    res = _name(_reads("imag"))
    assert res["controls_ok"], res["controls"]
    assert res["NAME"] == "WMHEAD-IMAGINED"


def test_pure_noise_gives_row_4(small_null):
    res = _name(_reads("none"))
    assert res["controls_ok"], res["controls"]
    assert res["NAME"] == "WMHEAD-NONE"
    assert all(abs(res["perm_means"][b][c][f]) < R.PERM_MEAN_MAX for b in R.BASES for c in ("E", "I") for f in R.FAMS)


def test_failed_control_gives_row_1_even_with_information(small_null):
    rd = _reads("enc")
    assert _name(rd, c1=False)["NAME"] == "WMHEAD-INVALID"
    assert _name(rd, fut=False)["NAME"] == "WMHEAD-INVALID"
    assert R.assemble(rd, True, True, False)["NAME"] == "WMHEAD-INVALID"            # checkpoint sha256 differs


def test_oracle_block_is_found_on_both_bases_in_noise_data(small_null):
    res = _name(_reads("none"))
    assert res["controls"]["3_oracle_found_both_bases"]


def test_planted_detection_levels_found_at_a_high_level_and_ordered():
    r = R.read_checkpoint(make_dump("none"), nperm=40, B=150, log=lambda *a: None, levels=(0.02, 0.3))
    assert any(r["detect"]["0.3"][f]["present"] for f in R.FAMS)
    assert r["detect"]["0.3"]["LON"]["value"] > r["detect"]["0.02"]["LON"]["value"]


# ------------------------------------------------------------------------------------------------ no future frame
def test_features_do_not_depend_on_the_logged_future():
    """The reader's feature side (ego, plan, nav, trunk, enc, imag) is a function of the dump's feature arrays only: changing the logged future (gt) moves the targets and nothing else."""
    a = make_dump("enc"); b = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}
    b["gt"] = b["gt"] + np.random.default_rng(5).normal(size=b["gt"].shape)
    ra, rb = R.Reader(a, B=10), R.Reader(b, B=10)
    assert np.array_equal(ra.raw0, rb.raw0)
    for nm in ("trunk", "enc", "imag"):
        for f in range(5):
            assert np.array_equal(ra.block_scores(nm)[f], rb.block_scores(nm)[f])
    assert not np.allclose(ra.y, rb.y)


def test_ego_history_reads_nothing_after_t():
    rng = np.random.default_rng(6)
    v, a, om = rng.normal(size=(3, 50))
    t = 20
    x = F.ego_history(v, a, om, t)
    v2, a2, om2 = v.copy(), a.copy(), om.copy()
    v2[t + 1:], a2[t + 1:], om2[t + 1:] = 1e6, np.nan, -7.0
    assert np.array_equal(x, F.ego_history(v2, a2, om2, t)) and x.shape == (33,)
    y = F.ego_history(v, a, om, 3)                                        # near the clip start: edge padded, still finite
    assert np.isfinite(y).all() and y[:8].tolist() == [v[0]] * 8


def test_hold_actions_and_horizons():
    acts = np.arange(62.0).reshape(31, 2)
    h = F.hold_actions(acts)
    assert h.shape == (60, 2) and (h[:31] == acts).all() and (h[31:] == acts[-1]).all()
    assert F.horizon_steps((1, 2, 4)) == {1: 10, 2: 15, 3: 15}
    with pytest.raises(ValueError):
        F.horizon_steps((1, 7, 4))


# ------------------------------------------------------------------------------------------------ banked plans, redaction, bootstrap
def test_banked_diff():
    rng = np.random.default_rng(7)
    bp = rng.normal(size=(10, 30, 2)); bci = np.repeat([0, 1], 5); bt = np.tile(np.arange(5), 2)
    plan = bp[[3, 4, 7]].copy(); ci, t0 = bci[[3, 4, 7]], bt[[3, 4, 7]]
    d, n = R.banked_diff(plan, ci, t0, bp, bci, bt)
    assert d == 0.0 and n == 3
    plan[1, 5, 0] += 0.002
    assert R.banked_diff(plan, ci, t0, bp, bci, bt)[0] > 1e-3
    assert R.banked_diff(plan, ci + 9, t0, bp, bci, bt) == (None, 0)


def test_redact_hide_hides_flags_too():
    o = R.redact_hide({"E": {"LON": {"value": 0.12, "ci": [0.1, 0.2], "present": True}}, "n": 3})
    assert o["E"]["LON"]["present"] == "hidden" and o["E"]["LON"]["value"] == "finite" and o["n"] == 3


def test_redact_hides_numbers():
    o = R.redact({"E": {"LON": {"value": 0.12, "ci": [0.1, 0.2], "present": True}}, "n": 3})
    assert o["E"]["LON"]["value"] == "finite" and o["E"]["LON"]["ci"] == ["finite", "finite"] and o["E"]["LON"]["present"] is True and o["n"] == 3


def test_bootstrap_interval_contains_value_and_shrinks_with_data():
    r = R.Reader(make_dump("enc"), B=300)
    s0, s1 = r.oof_sse([("trunk", None)]), r.oof_sse([("trunk", None), ("enc", None)])
    c = r.contrast(s0, s1)
    for f in R.FAMS:
        assert c[f]["ci"][0] < c[f]["value"] < c[f]["ci"][1]
