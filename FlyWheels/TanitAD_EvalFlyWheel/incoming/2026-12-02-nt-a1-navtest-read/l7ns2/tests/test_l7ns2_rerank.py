"""The L7-NS-2 read (l7ns2_rerank.py) on SYNTHETIC data only: names, outcome table, in-sample bands, controls and refusals, learning curve, picks schema, end to end."""
import importlib.util
import json
import os
import shutil
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.dirname(HERE)
X2POD = os.path.dirname(BUILD)
for p in (os.path.join(BUILD, "code"), os.path.join(X2POD, "l7ns1_build", "code"), os.path.join(X2POD, "l7ns0_build", "code"), os.path.join(X2POD, "fanhead_build", "code")):
    if p not in sys.path:
        sys.path.insert(0, p)
_REF = os.path.join(X2POD, "l7ns0_build", "tests", "_ref")
try:
    _have = importlib.util.find_spec("taniteval") is not None
except Exception:  # noqa: BLE001
    _have = False
if not _have:
    sys.path.append(_REF)
NAVSIM_CI = os.environ.get("NAVSIM_CI_PATH") or os.path.join(_REF, "taniteval", "adapters", "navsim_ci.py")

import fan_headroom as FH  # noqa: E402
import l7ns0_rerank as R0  # noqa: E402
import l7ns1_rerank as R1  # noqa: E402
import l7ns2_read_synth as SY  # noqa: E402
import l7ns2_rerank as L2  # noqa: E402

D = 4


@pytest.fixture(autouse=True)
def fast_hgb(monkeypatch):
    monkeypatch.setattr(R0, "HGB_PARAMS", dict(R0.HGB_PARAMS, max_iter=15, min_samples_leaf=50))
    monkeypatch.setattr(L2, "RETRY_SLEEP_S", 0.0)


# ------------------------------------------------------------------------------------------------------ the 407 names
def test_407_names_equal_l7ns1_sealed_list():
    rs = np.random.RandomState(0)
    n = 3
    fan = {"anchor_traj": rs.normal(size=(n, 149, 8, 2)).cumsum(2).astype(np.float32), "sel_score": rs.normal(size=(n, 149)).astype(np.float32),
           "refined_logits": rs.normal(size=(n, 149)).astype(np.float32), "reach_keep": rs.uniform(size=(n, 149)) > 0.1, "sel_idx": np.array([1, 2, 3]),
           "token": np.asarray(["a", "b", "c"])}
    q = rs.normal(size=(n, 149, 384)).astype(np.float32)
    X, names = L2.build_X32(fan, q, chunk=2)
    assert X.shape == (n * 149, 407) and X.dtype == np.float64 and len(names) == 407     # MM 2026-12-04: float64 = L7-NS-1's dtype
    typed = R0.FEATURE_NAMES + [f"q_{i:03d}" for i in range(384)]            # L7-NS-1's sealed list, rebuilt independently here
    assert names == typed == L2.expected_names() == R1.SEALED_NAMES + R1.q_names(384)
    assert L2.c4_names_407(names, 384)["pass"]
    assert not L2.c4_names_407(names[::-1], 384)["pass"]                     # must-fail: order
    assert not L2.c4_names_407(names[:-1], 384)["pass"]                      # must-fail: a dropped column
    X1, _ = L2.build_X32(fan, q, chunk=1000)
    assert np.array_equal(X, X1)                                             # chunking changes nothing
    Xref, _ = R1.build_all_features(fan, q)
    assert Xref.dtype == np.float64 and np.array_equal(X, Xref)               # = L7-NS-1's builder output, bit for bit (no cast)


def test_fit_predict_multi_is_r0_fit_predict():
    rs = np.random.RandomState(1)
    Xtr, y = rs.normal(size=(600, 5)), rs.uniform(size=600)
    Xa, Xb = rs.normal(size=(40, 5)), rs.normal(size=(30, 5))
    pa, pb = L2.fit_predict_multi(Xtr, y, [Xa, Xb], 3)
    assert np.array_equal(pa, R0.fit_predict(Xtr, y, Xa, 3)) and np.array_equal(pb, R0.fit_predict(Xtr, y, Xb, 3))


def test_fit_retries_on_memoryerror(monkeypatch):
    import sklearn.ensemble as E
    calls = {"n": 0}
    real = E.HistGradientBoostingRegressor.fit

    def flaky(self, X, y, *a, **k):
        calls["n"] += 1
        if calls["n"] < 3:
            raise MemoryError("boom")
        return real(self, X, y, *a, **k)

    monkeypatch.setattr(E.HistGradientBoostingRegressor, "fit", flaky)
    rs = np.random.RandomState(0)
    p, = L2.fit_predict_multi(rs.normal(size=(200, 3)), rs.uniform(size=200), [rs.normal(size=(5, 3))], 0)
    assert calls["n"] == 3 and p.shape == (5,)


# ------------------------------------------------------------------------------------------------------ outcome table
def _cells(G, lo, fT=(0.1, 0.1), fI=(0.1, 0.1)):
    cells = [(0, "s0"), (0, "s1"), (1, "s0"), (1, "s1")]
    Gd = dict(zip(cells, G))
    lod = dict(zip(cells, lo))
    return L2.draw_outcome(Gd, lod, {"s0": fT[0], "s1": fT[1]}, {0: fI[0], 1: fI[1]}, cells)["outcome"]


def test_outcome_table_edges():
    assert _cells([1.0, 1.0, 1.0, 1.0], [0.1] * 4) == "PASS"                         # G exactly +1.0 qualifies
    assert _cells([0.999, 1.5, 1.5, 1.5], [0.1] * 4) == "WEAK"                       # one cell just under the +1.0 bar
    assert _cells([1.5, 1.5, 1.5, 1.5], [0.1, 0.1, 0.1, 0.0]) == "WEAK"              # a lower bound of exactly 0 is not > 0 but another one is
    assert _cells([1.5, 1.5, 1.5, 1.5], [0.0, 0.0, None, -0.1]) == "FAIL"            # no cell's lower bound > 0
    assert _cells([1.5, 1.5, 1.5, 0.0], [0.1] * 4) == "FAIL"                         # a cell with G <= 0
    assert _cells([1.5, 1.5, 1.5, -0.2], [0.1] * 4) == "FAIL"
    assert _cells([1.5, 1.5, 1.5, 1.5], [0.1] * 4, fT=(0.75, 0.1)) == "WEAK"        # G == 2 x floor is not > 2 x floor -> not PASS
    assert _cells([1.5, 1.5, 1.5, 1.5], [0.1] * 4, fT=(0.7, 0.1)) == "PASS"
    assert _cells([0.3, 0.2, 0.4, 0.5], [0.05, None, None, None]) == "WEAK"          # all G > 0 and one lower bound > 0, not PASS


# ------------------------------------------------------------------------------------------------------ in-sample bands
def test_in_sample_bands_same_and_shift():
    ok = lambda a, b, c: L2.in_sample_verdict({"own_pdms_x100": a, "H": b, "spearman": c})["verdict"]  # noqa: E731
    assert ok(0, 0, 0) == "SAME" and ok(1.0, -1.0, 0.05) == "SAME" and ok(-1.0, 1.0, -0.05) == "SAME"
    assert ok(1.0001, 0, 0) == "SHIFT" and ok(0, -1.0001, 0) == "SHIFT" and ok(0, 0, 0.0501) == "SHIFT" and ok(0, 0, -0.0501) == "SHIFT"
    assert ok(-3.0, 0.2, 0.0) == "SHIFT"


def test_per_token_spearman_mean_is_the_fanhead_instrument():
    rs = np.random.RandomState(2)
    s, p = rs.normal(size=(30, 149)), rs.uniform(size=(30, 149))
    s[3] = 1.0                                                                       # a constant row is undefined (NaN)
    pt = L2.per_token_spearman(s, p)
    assert np.isnan(pt[3]) and abs(np.nanmean(pt) - FH.spearman_within_token(s, p)["mean"]) < 1e-12


def test_unpaired_log_bootstrap_detects_a_shift_and_not_a_null():
    rs = np.random.RandomState(0)
    la, lb = [f"a{i // 5}" for i in range(100)], [f"b{i // 5}" for i in range(100)]
    base = {k: rs.normal(0, 1, 100) for k in L2.STAT_KEYS}
    same = {k: v.copy() for k, v in base.items()}                                    # the same values in both groups: a true null
    r0 = L2.unpaired_log_bootstrap(base, la, same, lb)
    assert all(r0[k]["lo"] < 0 < r0[k]["hi"] and r0[k]["delta_point"] == 0.0 for k in L2.STAT_KEYS)
    shifted = {k: v + 2.0 for k, v in base.items()}
    r1 = L2.unpaired_log_bootstrap(shifted, la, same, lb)
    assert all(r1[k]["lo"] > 0 for k in L2.STAT_KEYS) and all(abs(r1[k]["delta_point"] - 2.0) < 0.6 for k in L2.STAT_KEYS)
    assert L2.unpaired_log_bootstrap(base, la, same, lb) == r0                       # deterministic (seed 0)


def test_sample_reproduction_tolerance_and_must_fail(monkeypatch):
    ref = dict(L2.SAMPLE_REF)
    assert L2.sample_reproduction(dict(ref))["pass"]
    near = dict(ref, H=ref["H"] + 0.0009)
    assert L2.sample_reproduction(near)["pass"] is False or L2.sample_reproduction(near)["rows"]["H"]["within_tol"]    # within 1e-3 on the exact value
    off = dict(ref, H=ref["H"] + 0.002)
    assert not L2.sample_reproduction(off)["pass"]                                   # 2e-3 off: a refusal
    printed = {"own_pdms_x100": 89.67, "H": 9.97, "spearman": 0.499, "share_own_reaches_oracle": 0.410}
    for k, (v, dec) in L2.SAMPLE_REF_PRINTED.items():
        assert printed[k] == v and round(ref[k], dec) == v                          # the exact reference rounds to the prereg's printed numbers


# ------------------------------------------------------------------------------------------------------ K records
def test_k_records(tmp_path):
    w = SY.make_world(str(tmp_path / "w"))
    kd = os.path.join(w["root"], "controls")
    assert all(v["pass"] for v in L2.load_k_records(kd).values())
    # must-fail arms
    os.remove(os.path.join(kd, "K5_synthetic.json"))
    r = L2.load_k_records(kd)
    assert not r["K5"]["pass"] and r["K5"]["status"] == "MISSING" and all(r[k]["pass"] for k in L2.K_NAMES if k != "K5")
    json.dump({"pass": False}, open(os.path.join(kd, "K5_x.json"), "w"))
    assert not L2.load_k_records(kd)["K5"]["pass"]
    json.dump({"pass": "true"}, open(os.path.join(kd, "K5_x.json"), "w"))          # a truthy string is not True
    assert not L2.load_k_records(kd)["K5"]["pass"]
    json.dump({"pass": True}, open(os.path.join(kd, "K5_x.json"), "w"))
    json.dump({"pass": True}, open(os.path.join(kd, "K5_y.json"), "w"))            # two records for one control: ambiguous
    assert L2.load_k_records(kd)["K5"]["status"] == "AMBIGUOUS"
    os.remove(os.path.join(kd, "K5_y.json"))
    assert L2.load_k_records(kd)["K5"]["pass"]
    assert not L2.load_k_records(str(tmp_path / "nope"))["K1"]["pass"]


# ------------------------------------------------------------------------------------------------------ small controls
def test_bank_counts_and_disjointness_must_fail():
    toks = [f"t{i}" for i in range(6)]
    sub = {s: np.full((6, 149), 0.5) for s in FH.SUBS}
    doc = {"tokens": toks}
    assert L2.bank_counts(toks, sub, doc)["pass"]
    assert not L2.bank_counts(toks[:5], {s: v[:5] for s, v in sub.items()}, doc)["pass"]
    bad = dict(sub, pdms=np.where(np.arange(6)[:, None] == 2, np.nan, 0.5) * np.ones((6, 149)))
    assert not L2.bank_counts(toks, bad, doc)["pass"]
    assert L2.disjoint_recheck({"a"}, {"b"}, {"x"}, {"y"})["pass"]
    assert not L2.disjoint_recheck({"a"}, {"a", "b"}, {"x"}, {"y"})["pass"] and not L2.disjoint_recheck({"a"}, {"b"}, {"x"}, {"x"})["pass"]


def test_learning_curve_subsets_are_nested_and_by_log():
    assert L2.curve_sizes(200) == {0.25: 50, 0.5: 100, 1.0: 200} and L2.curve_sizes(30) == {0.25: 8, 0.5: 15, 1.0: 30}
    order = [f"L{i:03d}" for i in np.random.RandomState(0).permutation(200)]      # a non-alphabetical sampled order
    sub = L2.nested_log_subsets(order, [50, 100, 200])
    assert sub[50] < sub[100] < sub[200] and sub[50] == set(order[:50]) and sub[200] == set(order)
    assert sub[50] != set(sorted(order)[:50])                                        # the FIRST logs in sampled order, not the first alphabetically
    r = L2.curve_rule({"s0": 1.0, "s1": 1.0}, {"s0": 1.6, "s1": 1.5})
    assert r["more_bank_is_the_lever"] and "20,000" in r["next_lever"]
    r = L2.curve_rule({"s0": 1.0, "s1": 1.0}, {"s0": 1.5, "s1": 1.5})
    assert not r["more_bank_is_the_lever"] and "TRAIN" in r["next_lever"]            # +0.5 exactly is not > +0.5


# ------------------------------------------------------------------------------------------------------ end to end
def _argv(w, out, **over):
    r = w["root"]
    a = {"bank-fan": f"{r}/bank_fan.npz", "bank-q": f"{r}/bank_q.npz", "bank-scores": f"{r}/bank_scores", "bank-tokens": f"{r}/bank_tokens.json",
         "bank-check-tokens": f"{r}/bank_check.json", "fan-s0": f"{r}/fan_s0.npz", "fan-s1": f"{r}/fan_s1.npz", "q-s0": f"{r}/q_s0.npz", "q-s1": f"{r}/q_s1.npz",
         "scores-s0": f"{r}/scores_s0", "scores-s1": f"{r}/scores_s1", "tokens-json": f"{r}/sample_tokens.json", "navsim-ci": NAVSIM_CI,
         "controls-dir": f"{r}/controls", "prereg": os.path.join(X2POD, "l7ns2_prereg", "PREREG_L7NS2_TRAINBANK.md"), "l7ns1-picks": f"{r}/l7ns1_picks",
         "expected-n": str(w["n_sample"]), "expect-d": str(D), "out": str(out)}
    a.update(over)
    argv = []
    for k, v in a.items():
        argv += [f"--{k}", str(v)]
    return argv


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("l7ns2")
    w = SY.make_world(str(root / "w"), d=D)
    SY.write_fake_l7ns1_picks(w["root"], os.path.join(w["root"], "l7ns1_picks"))
    return w


@pytest.fixture()
def ref_matches_sample(world, monkeypatch):
    """The synthetic sample cannot equal E-NS-HEAD's numbers: pin SAMPLE_REF to what the module computes from the synthetic s0 (the reproduction check stays active)."""
    fan = FH.load_fan(os.path.join(world["root"], "fan_s0.npz"))
    sub, _ = FH.load_scores(os.path.join(world["root"], "scores_s0"), [str(t) for t in fan["token"]])
    st = L2.stat_means(L2.token_stats(sub["pdms"], fan["sel_idx"], fan["sel_score"]))
    monkeypatch.setattr(L2, "SAMPLE_REF", dict(st))


@pytest.fixture(scope="module")
def full_run(world, tmp_path_factory):
    """One full non-smoke end-to-end read, shared by the assertions below (7 small fits)."""
    mp = pytest.MonkeyPatch()
    mp.setattr(R0, "HGB_PARAMS", dict(R0.HGB_PARAMS, max_iter=15, min_samples_leaf=50))
    fan = FH.load_fan(os.path.join(world["root"], "fan_s0.npz"))
    sub, _ = FH.load_scores(os.path.join(world["root"], "scores_s0"), [str(t) for t in fan["token"]])
    mp.setattr(L2, "SAMPLE_REF", dict(L2.stat_means(L2.token_stats(sub["pdms"], fan["sel_idx"], fan["sel_score"]))))
    out = tmp_path_factory.mktemp("out")
    try:
        rc = L2.main(_argv(world, out))
    finally:
        mp.undo()
    return rc, out, json.load(open(out / "L7NS2_VERDICT.json"))


def test_end_to_end_outcome_and_beside_items(world, full_run):
    rc, out, v = full_run
    assert rc == 0 and v["controls_all_pass"] is True, v.get("failing_controls")
    assert v["outcome"] in ("PASS", "WEAK", "FAIL") and v["outcome_status"] == "DRAWN" and v["d"] == D
    assert {f"K{i}" for i in range(1, 8)} <= set(v["controls"])
    assert {"C1_s0", "C1_MUT_s1", "C4_features", "C4_leak_arm", "C5_s0", "C5_s1", "C5_bank", "K2_recheck_disjoint"} <= set(v["controls"])
    assert v["prereg_sha256"] and len(v["prereg_sha256"]) == 64
    line = open(out / "read.out").read().strip()
    assert line.startswith("ZZL7NS2 ") and json.loads(line[8:])["outcome"] == v["outcome"]
    assert set(v["G"]) == {"train0_s0", "train0_s1", "train1_s0", "train1_s1"}
    assert set(v["F_train_per_inference_seed"]) == {"s0", "s1"} and set(v["F_inf_per_training_seed"]) == {"0", "1"}
    for cell in v["G"]:
        c = v["cells"][cell]
        assert {"G", "interval", "captured_share_G_over_H", "frac_pick_ne_own", "per_subscore_gap_pick_minus_own_x100", "q_only_ablation", "paired_vs_l7ns1"} <= set(c)
        pv = c["paired_vs_l7ns1"]
        assert pv["status"] == "OK" and pv["l7ns1_sel_idx_equal"] is True and abs(pv["mean_diff_G2_minus_G1"] - (pv["G2"] - pv["G1"])) < 1e-9
        assert c["q_only_ablation"]["status"] == "OK" and c["interval"]["status"] == "OK"
    # the signal is in q, so a bank-trained scorer must beat A1's own pick on the synthetic sample (a learnable plant, not a result)
    assert min(v["G"].values()) > 0


def test_end_to_end_controls_c1_exact_zero_c1mut_fails_leak_arm(full_run):
    _, _, v = full_run
    for sd in ("s0", "s1"):
        c1, mut = v["controls"][f"C1_{sd}"], v["controls"][f"C1_MUT_{sd}"]
        assert c1["G"] == 0.0 and c1["n_pick_eq_sel_idx"] == c1["n_tokens"] and c1["pass"]
        assert mut["must_fail_c1"] and mut["c1_condition_holds"] is False and mut["pass"]        # C1-MUT: the mutated predictor FAILS the C1 condition
    leak = v["controls"]["C4_leak_arm"]
    assert leak["pass"] and leak["G_leak"] >= 0.8 * leak["H_on_sample_s0"] and leak["n_features"] == 23 + D + 1
    assert v["controls"]["C4_features"]["names_equal_l7ns1_sealed_list"]


def test_end_to_end_in_sample_check(full_run):
    _, _, v = full_run
    i = v["in_sample_check"]
    assert i["verdict"] in ("SAME", "SHIFT") and set(i["delta"]) == {"own_pdms_x100", "H", "spearman"}
    assert i["check_subset"]["n_logs"] == 12 and i["sample_s0"]["n_tokens"] == 60
    assert all(i["delta_check_minus_sample"][k]["lo"] <= i["delta_check_minus_sample"][k]["delta_point"] <= i["delta_check_minus_sample"][k]["hi"] for k in L2.STAT_KEYS)
    assert v["sample_reproduction"]["pass"]


def test_end_to_end_learning_curve(world, full_run):
    _, _, v = full_run
    lc = v["learning_curve"]
    assert lc["nested_by_log"] is True and lc["training_seed"] == 0
    c = lc["curve"]
    assert [c[k]["n_logs"] for k in ("25pct", "50pct", "100pct")] == [8, 15, 30]
    per = 10
    assert [c[k]["n_train_tokens"] for k in ("25pct", "50pct", "100pct")] == [8 * per, 15 * per, 30 * per]
    for k in c:
        assert set(c[k]) >= {"s0", "s1"} and c[k]["s0"]["interval"]["status"] == "OK"
    assert lc["rule"]["next_lever"] and abs(lc["rule"]["mean_delta"] - np.mean([c["100pct"][s]["G"] - c["50pct"][s]["G"] for s in ("s0", "s1")])) < 1e-12
    # the 100 % point is the main training-seed-0 fit
    assert abs(c["100pct"]["s0"]["G"] - v["G"]["train0_s0"]) < 1e-12 and abs(c["100pct"]["s1"]["G"] - v["G"]["train0_s1"]) < 1e-12


def test_picks_schema_matches_l7ns1(world, full_run, tmp_path):
    _, out, v = full_run
    # what L7-NS-1 writes (l7ns1_rerank.py: np.savez(..., token=np.asarray(toks_hi), pick_idx=pick, sel_idx=d["sel"][hi]))
    fan = FH.load_fan(os.path.join(world["root"], "fan_s0.npz"))
    pick = np.zeros(len(fan["token"]), np.int64)
    np.savez(tmp_path / "ref.npz", token=np.asarray([str(t) for t in fan["token"]]), pick_idx=pick, sel_idx=np.asarray(fan["sel_idx"], np.int64))
    ref = np.load(tmp_path / "ref.npz")
    for cell in v["G"]:
        z = np.load(out / f"picks_{cell}.npz")
        assert sorted(z.files) == sorted(ref.files) == ["pick_idx", "sel_idx", "token"]
        for k in z.files:
            assert z[k].dtype.kind == ref[k].dtype.kind and z[k].shape == ref[k].shape, k
        assert z["pick_idx"].dtype == np.int64 and z["sel_idx"].dtype == np.int64
        assert list(z["token"]) == [str(t) for t in fan["token"]]
        assert z["pick_idx"].min() >= 0 and z["pick_idx"].max() < 149


def test_k_failure_gives_null_outcome_naming_the_failing_control(world, ref_matches_sample, tmp_path):
    w = dict(world, root=str(tmp_path / "w"))
    shutil.copytree(world["root"], w["root"])
    kd = os.path.join(w["root"], "controls")
    json.dump({"pass": False}, open(os.path.join(kd, "K3_synthetic.json"), "w"))
    out = tmp_path / "out"
    rc = L2.main(_argv(w, out))
    v = json.load(open(out / "L7NS2_VERDICT.json"))
    assert rc == 3 and v["outcome"] is None and v["outcome_status"] == "NO_OUTCOME_DRAWN_CONTROL_FAILED" and v["failing_controls"] == ["K3"]
    assert v["G"] == {} and v["controls_all_pass"] is False and not list(out.glob("picks_*.npz"))
    assert json.loads(open(out / "read.out").read()[8:])["outcome"] is None


def test_missing_k_record_gives_null_outcome(world, ref_matches_sample, tmp_path):
    w = dict(world, root=str(tmp_path / "w"))
    shutil.copytree(world["root"], w["root"])
    os.remove(os.path.join(w["root"], "controls", "K7_synthetic.json"))
    out = tmp_path / "out"
    assert L2.main(_argv(w, out)) == 3
    v = json.load(open(out / "L7NS2_VERDICT.json"))
    assert v["outcome"] is None and v["failing_controls"] == ["K7"]


def test_compute_anyway_marks_numbers_unadmissible(world, ref_matches_sample, tmp_path):
    w = dict(world, root=str(tmp_path / "w"))
    shutil.copytree(world["root"], w["root"])
    json.dump({"pass": False}, open(os.path.join(w["root"], "controls", "K1_synthetic.json"), "w"))
    out = tmp_path / "out"
    rc = L2.main(_argv(w, out) + ["--compute-anyway", "--skip-q-only", "--skip-curve"])
    v = json.load(open(out / "L7NS2_VERDICT.json"))
    assert rc == 3 and v["outcome"] is None and v["outcome_if_controls_had_passed_UNADMISSIBLE"] in ("PASS", "WEAK", "FAIL") and v["failing_controls"] == ["K1"]


def test_refusal_when_sample_statistics_do_not_reproduce(world, tmp_path):
    out = tmp_path / "out"                                                           # SAMPLE_REF NOT patched: the synthetic sample is not E-NS-HEAD's
    rc = L2.main(_argv(world, out))
    v = json.load(open(out / "L7NS2_VERDICT.json"))
    assert rc == 2 and v["outcome"] is None and v["outcome_status"] == "NO_OUTCOME_DRAWN_INCOMPLETE_INPUT" and "do not reproduce" in v["refused"]
    assert not list(out.glob("picks_*.npz"))


def test_synthetic_q_refused_outside_smoke(world, ref_matches_sample, tmp_path):
    w = SY.make_world(str(tmp_path / "w"), d=D, mark_synthetic=True)
    out = tmp_path / "out"
    rc = L2.main(_argv(w, out))
    v = json.load(open(out / "L7NS2_VERDICT.json"))
    assert rc == 2 and "SYNTHETIC" in v["refused"]


def test_wrong_q_dim_refused(world, ref_matches_sample, tmp_path):
    out = tmp_path / "out"
    rc = L2.main(_argv(world, out, **{"expect-d": "384"}))
    assert rc == 2 and "expected 384" in json.load(open(out / "L7NS2_VERDICT.json"))["refused"]


def test_bank_token_not_in_log_map_refused(world, ref_matches_sample, tmp_path):
    w = dict(world, root=str(tmp_path / "w"))
    shutil.copytree(world["root"], w["root"])
    doc = json.load(open(os.path.join(w["root"], "bank_tokens.json")))
    doc["token_log"].pop(doc["tokens"][0])
    json.dump(doc, open(os.path.join(w["root"], "bank_tokens.json"), "w"))
    out = tmp_path / "out"
    assert L2.main(_argv(w, out)) == 2


# ------------------------------------------------------------------------------------------------ K5 routing: the two evaluation sets (MM 2026-12-04)
def _k5(**kw):
    return dict({"status": "RECORD"}, **kw)


def test_k5_routing_unit():
    # K5 passed -> the pod set decides
    assert L2.k5_routing(_k5(**{"pass": True, "evaluation_set": "pod"}), "pod")["pass"]
    r = L2.k5_routing(_k5(**{"pass": True, "evaluation_set": "pod"}), "devbox")
    assert not r["pass"] and r["routed_to"] == "pod" and "NOT DECIDING" in r["role"]
    # K5 failed and routed to the dev box -> the dev-box set decides, the pod read is reported only
    r = L2.k5_routing(_k5(**{"pass": False, "evaluation_set": "devbox"}), "devbox")
    assert r["pass"] and r["record_pass"] is False and r["routed_to"] == "devbox"
    r = L2.k5_routing(_k5(**{"pass": False, "evaluation_set": "devbox"}), "pod")
    assert not r["pass"] and r["routed_to"] == "devbox"
    # must-fail: an unrouted failing record, a missing record, a truthy-string pass
    assert not L2.k5_routing(_k5(**{"pass": False}), "devbox")["pass"]
    assert not L2.k5_routing(_k5(**{"pass": False}), "pod")["pass"]
    assert not L2.k5_routing({"status": "MISSING", "pass": False}, "devbox")["pass"]
    assert not L2.k5_routing(_k5(**{"pass": "true", "evaluation_set": "devbox"}), "pod")["pass"]


def _devbox_world(world, tmp_path, cov_pass=True, bad_md5=False):
    w = dict(world, root=str(tmp_path / "w"))
    shutil.copytree(world["root"], w["root"])
    kd = os.path.join(w["root"], "controls")
    for f in os.listdir(kd):
        if f.startswith("K5"):
            os.remove(os.path.join(kd, f))
    json.dump({"pass": False, "evaluation_set": "devbox"}, open(os.path.join(kd, "K5_synthetic.json"), "w"))
    per = {sd: {"fan_md5": ("0" * 32 if bad_md5 and sd == "s1" else L2._md5(os.path.join(w["root"], f"fan_{sd}.npz"))), "pass": True} for sd in ("s0", "s1")}
    cov = os.path.join(kd, "DEVSAMPLE_coverage.json")
    json.dump({"pass": cov_pass, "per_seed": per}, open(cov, "w"))
    return w, cov


def test_devbox_read_decides_without_pod_reproduction(world, tmp_path):
    w, cov = _devbox_world(world, tmp_path)                                         # SAMPLE_REF NOT patched: the synthetic sample is not E-NS-HEAD's
    out = tmp_path / "out"
    rc = L2.main(_argv(w, out) + ["--evaluation-set", "devbox", "--devsample-coverage", cov, "--skip-q-only", "--skip-curve"])
    v = json.load(open(out / "L7NS2_VERDICT.json"))
    assert rc == 0 and v["evaluation_set"] == "devbox" and v["outcome_status"] == "DRAWN" and v["outcome"] in ("PASS", "WEAK", "FAIL")
    assert v["sample_reproduction"]["pass"] is False and v["sample_reproduction"]["role"].startswith("INFORMATIONAL")
    assert v["controls"]["K5"]["pass"] and v["controls"]["K5"]["routed_to"] == "devbox" and v["controls"]["DEVSAMPLE_identity"]["pass"]
    assert len(list(out.glob("picks_*.npz"))) == 4
    assert json.loads(open(out / "read.out").read()[8:])["evaluation_set"] == "devbox"


def test_pod_read_after_k5_devbox_is_reported_not_deciding(world, ref_matches_sample, tmp_path):
    w, _ = _devbox_world(world, tmp_path)
    out = tmp_path / "out"
    rc = L2.main(_argv(w, out) + ["--skip-q-only", "--skip-curve"])                  # default --evaluation-set pod, no --compute-anyway
    v = json.load(open(out / "L7NS2_VERDICT.json"))
    assert rc == 0 and v["outcome"] is None and v["outcome_status"] == L2.REPORTED_NOT_DECIDING and v["outcome_if_deciding"] in ("PASS", "WEAK", "FAIL")
    assert v["failing_controls"] == ["K5"] and "UNADMISSIBLE" not in json.dumps({k: 1 for k in v})
    assert len(list(out.glob("picks_*.npz"))) == 4


def test_devbox_identity_must_fail(world, tmp_path):
    w, cov = _devbox_world(world, tmp_path, bad_md5=True)
    out = tmp_path / "out"
    rc = L2.main(_argv(w, out) + ["--evaluation-set", "devbox", "--devsample-coverage", cov])
    v = json.load(open(out / "L7NS2_VERDICT.json"))
    assert rc == 3 and v["outcome"] is None and v["failing_controls"] == ["DEVSAMPLE_identity"] and not list(out.glob("picks_*.npz"))
    w2, cov2 = _devbox_world(world, tmp_path / "b", cov_pass=False)
    out2 = tmp_path / "out2"
    assert L2.main(_argv(w2, out2) + ["--evaluation-set", "devbox", "--devsample-coverage", cov2]) == 3
    out3 = tmp_path / "out3"                                                        # no coverage record at all
    assert L2.main(_argv(w2, out3) + ["--evaluation-set", "devbox"]) == 3


def test_devbox_read_when_k5_passed_is_refused(world, tmp_path):
    w, cov = _devbox_world(world, tmp_path)
    json.dump({"pass": True, "evaluation_set": "pod"}, open(os.path.join(w["root"], "controls", "K5_synthetic.json"), "w"))
    out = tmp_path / "out"
    rc = L2.main(_argv(w, out) + ["--evaluation-set", "devbox", "--devsample-coverage", cov])
    v = json.load(open(out / "L7NS2_VERDICT.json"))
    assert rc == 3 and v["failing_controls"] == ["K5"] and v["controls"]["K5"]["routed_to"] == "pod"
