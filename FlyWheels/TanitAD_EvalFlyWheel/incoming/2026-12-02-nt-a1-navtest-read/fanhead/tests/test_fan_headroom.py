"""fan_headroom: statistics, every prereg control with its deliberate-regression arm, the oracle-seam writer, the metric-cache / scoring glue (with
a FAKE score_plans that records what it was handed).  CPU, synthetic.  Run the WHOLE file.

POD-ONLY (cannot run on the dev box, which has NAVSIM v2): ``test_pod_only_real_score`` (skipped here unless ``navsim`` v1.1 imports and
FANHEAD_SMOKE_FAN / FANHEAD_SMOKE_CACHE / FANHEAD_REFE_DIR are set).  Exact pod smoke command: see pod/pod_fanhead.sh (step SMOKE)."""
import csv
import gzip
import json
import os
import pickle
import lzma
import types

import numpy as np
import pytest

import fan_headroom as FH
from conftest import NAVSIM_CI

N, LOGS, TOK_PER_LOG = FH.N_CAND, 10, 6
NT = LOGS * TOK_PER_LOG
conv = None


def converter():
    global conv
    if conv is None:
        conv = FH.default_converter()
    return conv


@pytest.fixture(scope="module")
def ci():
    return FH.load_navsim_ci(NAVSIM_CI)


def tok(i):
    return f"{i:016x}"


def make_world(tmp, seed=0, gap_scale=0.15, nt=NT, perturb=None):
    """sample inputs, per-seed fan / seam / scores dir / harness csv.  The model picks candidate sel; PDMS of c is random, so the oracle gap is ~gap_scale."""
    rng = np.random.default_rng(seed)
    tokens = [tok(i) for i in range(nt)]
    logs = {t: f"2021.05.0{(i // TOK_PER_LOG) % 9 + 1}.10.00.00_veh-1_{i // TOK_PER_LOG:05d}_00100" for i, t in enumerate(tokens)}
    inp = tmp / "sample_inputs.json.gz"
    with gzip.open(inp, "wt", encoding="utf-8") as fh:
        json.dump({"tokens": {t: {"log_name": logs[t], "stage": 1} for t in tokens}}, fh)
    w = {"inp": str(inp), "tokens": tokens, "logs": logs, "seeds": {}}
    conv = converter()
    base = np.cumsum(rng.normal(0.4, 0.05, (nt, N, 8, 2)).astype(np.float32) * np.array([5, 1], np.float32), axis=2)   # distinct plans
    for sd, name in (("s0", "R8_LEGAL"), ("s1", "R8_LEGAL_s1")):
        sel = rng.integers(0, N, nt)
        fan = (base + rng.normal(0, 0.02, base.shape).astype(np.float32)).astype(np.float32)
        fan[np.arange(nt), sel] = fan[np.arange(nt), sel]
        pdms = np.clip(rng.uniform(0.3, 1.0 - gap_scale, (nt, N)) + 0.0, 0, 1)
        sub = {s: rng.uniform(0.5, 1.0, (nt, N)) for s in FH.SUBS}
        sub["pdms"] = pdms
        d = tmp / sd
        (d / "scores").mkdir(parents=True)
        for i, t in enumerate(tokens):
            np.savez(d / "scores" / f"{t}.npz", token=np.asarray(t), **{s: sub[s][i].astype(np.float32) for s in FH.SUBS})
        np.savez(d / f"fan_{name}.npz", token=np.asarray(tokens), seed=np.arange(nt), anchor_traj=fan, sel_idx=sel, traj=fan[np.arange(nt), sel],
                 sel_score=rng.normal(size=(nt, N)).astype(np.float32), arm=np.asarray(name))
        poses = np.stack([conv(fan[i, sel[i]].astype(np.float64)) for i in range(nt)]).astype(np.float32)
        np.savez(d / f"seam_{name}.npz", token=np.asarray(tokens), fingerprint=np.asarray([f"fp{i}" for i in range(nt)]),
                 source=np.asarray(["precomputed"] * nt), poses=poses, knots=fan[np.arange(nt), sel], sampling=np.asarray([8, 0.5]), arm=np.asarray(name))
        own = pdms[np.arange(nt), sel]
        with open(d / "h.csv", "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["", "token", "valid", "score"])
            for i, t in enumerate(tokens):
                wr.writerow([i, t, True, float(own[i])])
        w["seeds"][sd] = {"fan": str(d / f"fan_{name}.npz"), "seam": str(d / f"seam_{name}.npz"), "scores": str(d / "scores"), "h": str(d / "h.csv"),
                          "pdms": pdms, "sel": sel, "dir": d, "name": name}
    if perturb:
        perturb(w)
    return w


def run_read(w, ci, **kw):
    S = w["seeds"]
    return FH.read_verdict(sample_inputs=w["inp"], fan_paths={s: S[s]["fan"] for s in S}, seam_paths={s: S[s]["seam"] for s in S},
                           scores_dirs={s: S[s]["scores"] for s in S}, harness_paths={s: S[s]["h"] for s in S}, ci=ci, converter=converter(),
                           expected_n=w.get("n", NT), n_boot=200, **kw)


# ----------------------------------------------------------------------------------------------------------------------- statistics
@pytest.mark.parametrize("H,want", [(8.0, "HEADROOM"), (7.9999, "PARTIAL"), (3.0, "PARTIAL"), (2.9999, "NO-HEADROOM"), (0.0, "NO-HEADROOM"),
                                     (25.0, "HEADROOM"), (float("nan"), "UNDEFINED")])
def test_outcome_table_boundaries(H, want):
    assert FH.outcome(H) == want


def test_thresholds_are_the_sealed_ones():
    assert (FH.H_HEADROOM, FH.H_PARTIAL, FH.K1_TOL, FH.K2_TOL, FH.K2_FRAC, FH.K2_MEAN_ABS_X100, FH.N_BOOT, FH.BOOT_SEED) == \
           (8.0, 3.0, 1e-5, 1e-3, 0.98, 0.5, 2000, 0)


def test_own_and_oracle_exact():
    p = np.array([[0.1, 0.9, 0.5], [0.7, 0.2, 0.7]])
    own, orc, oi = FH.own_and_oracle(p, np.array([2, 1]))
    assert own.tolist() == [0.5, 0.2] and orc.tolist() == [0.9, 0.7] and oi.tolist() == [1, 0]


def test_H_exact_two_seed_mean_and_floor(tmp_path, ci):
    w = make_world(tmp_path)
    v = run_read(w, ci)
    H = {}
    for sd, s in w["seeds"].items():
        n = np.arange(NT)
        H[sd] = float((100 * (s["pdms"].max(1) - s["pdms"][n, s["sel"]])).mean())
        assert v["seeds"][sd]["interval"]["status"] == "OK"
        assert abs(v["seeds"][sd]["interval"]["H"] - round(H[sd], 4)) < 1e-4
        iv = v["seeds"][sd]["interval"]
        assert iv["lo"] <= iv["H"] <= iv["hi"] and iv["n_clusters"] == LOGS
    assert abs(v["H_two_seed_mean"] - round(0.5 * (H["s0"] + H["s1"]), 4)) < 1e-4
    assert abs(v["F_H_inference_floor"] - round(abs(H["s0"] - H["s1"]), 4)) < 1e-4


def test_full_read_all_controls_pass_and_outcome_drawn(tmp_path, ci):
    v = run_read(make_world(tmp_path), ci, oracle_seam_dir=str(tmp_path / "oracle"))
    assert v["controls_all_pass"], {k: c.get("pass") for k, c in v["controls"].items()}
    assert v["outcome"] in ("HEADROOM", "PARTIAL", "NO-HEADROOM") and v["outcome"] == FH.outcome(v["H_two_seed_mean"])
    assert set(v["controls"]) >= {"K1_s0", "K1_s1", "K1_MUT_s0", "K1_MUT_s1", "K2_s0", "K2_s1", "K3_s0", "K3_s1", "K4_s0", "K4_s1", "K5"}
    assert "ceiling" in v["tier"]


def test_headroom_outcome_when_oracle_gap_is_large(tmp_path, ci):
    v = run_read(make_world(tmp_path, gap_scale=0.0), ci)           # U(0.3,1) per candidate: oracle ~0.99, own ~0.65 -> H ~ 34
    assert v["outcome"] == "HEADROOM" and v["H_two_seed_mean"] > 8


def test_no_headroom_when_the_pick_is_already_the_oracle(tmp_path, ci):
    def make_sel_the_oracle(w):
        for sd, s in w["seeds"].items():
            z = dict(np.load(s["fan"]))
            sel = s["pdms"].argmax(1)
            z["sel_idx"] = sel
            z["traj"] = z["anchor_traj"][np.arange(NT), sel]
            np.savez(s["fan"], **z)
            conv = converter()
            zs = dict(np.load(s["seam"]))
            zs["poses"] = np.stack([conv(z["anchor_traj"][i, sel[i]].astype(np.float64)) for i in range(NT)]).astype(np.float32)
            zs["knots"] = z["traj"]
            np.savez(s["seam"], **zs)
            own = s["pdms"][np.arange(NT), sel]
            with open(s["h"], "w", newline="") as fh:
                wr = csv.writer(fh)
                wr.writerow(["", "token", "valid", "score"])
                for i, t in enumerate(w["tokens"]):
                    wr.writerow([i, t, True, float(own[i])])
            s["sel"] = sel
    v = run_read(make_world(tmp_path, perturb=make_sel_the_oracle), ci)
    assert v["controls_all_pass"] and v["H_two_seed_mean"] == 0.0 and v["outcome"] == "NO-HEADROOM"
    assert v["beside"]["s0"]["frac_own_is_oracle_index"] == 1.0


# ----------------------------------------------------------------------------------------------------------------------- controls: RED arms
def test_K1_mutation_arm_must_fail_and_does(tmp_path):
    w = make_world(tmp_path)
    fan, seam = FH.load_fan(w["seeds"]["s0"]["fan"]), FH.load_seam(w["seeds"]["s0"]["seam"])
    assert FH.k1_identity(fan, seam, converter(), n_expected=NT)["pass"]
    mut = FH.k1_identity(fan, seam, converter(), n_expected=NT, mutate=True)
    assert not mut["pass"] and mut["n_pass"] == 0


def test_K1_goes_red_when_one_seam_pose_is_off(tmp_path, ci):
    def bad_pose(w):
        s = w["seeds"]["s1"]
        z = dict(np.load(s["seam"]))
        z["poses"][3, 2, 0] += 2e-5
        np.savez(s["seam"], **z)
    v = run_read(make_world(tmp_path, perturb=bad_pose), ci)
    assert v["controls"]["K1_s1"]["pass"] is False and v["controls"]["K1_s1"]["n_pose_fail"] == 1
    assert not v["controls_all_pass"] and v["outcome"] == "NO_OUTCOME_DRAWN_CONTROL_FAILED"
    assert v["outcome_if_controls_had_passed_UNADMISSIBLE"] in ("HEADROOM", "PARTIAL", "NO-HEADROOM")


def test_K1_goes_red_when_knots_differ_by_one_ulp(tmp_path):
    w = make_world(tmp_path)
    s = w["seeds"]["s0"]
    z = dict(np.load(s["seam"]))
    z["knots"][0, 0, 0] = np.nextafter(z["knots"][0, 0, 0], np.float32(1e9))
    fan, seam = FH.load_fan(s["fan"]), dict(z, token=np.asarray([str(t) for t in z["token"]]), source=np.asarray([str(t) for t in z["source"]]))
    r = FH.k1_identity(fan, seam, converter(), n_expected=NT)
    assert r["n_knot_fail"] == 1 and not r["pass"]


def test_K1_mut_control_is_itself_checked_by_a_blind_fan(tmp_path, ci):
    """If every candidate of a token equalled its neighbour the MUT arm could not see a misalignment; with ALL tokens degenerate the MUT control must
    report 'did not fail' (control FAIL), i.e. the read refuses to draw an outcome with a blind control."""
    def flat_fans(w):
        for sd, s in w["seeds"].items():
            z = dict(np.load(s["fan"]))
            z["anchor_traj"] = np.repeat(z["anchor_traj"][:, :1], N, axis=1)
            z["traj"] = z["anchor_traj"][:, 0]
            np.savez(s["fan"], **z)
            zs = dict(np.load(s["seam"]))
            zs["knots"] = z["traj"]
            zs["poses"] = np.stack([converter()(z["traj"][i].astype(np.float64)) for i in range(NT)]).astype(np.float32)
            np.savez(s["seam"], **zs)
    v = run_read(make_world(tmp_path, perturb=flat_fans), ci)
    assert v["controls"]["K1_s0"]["pass"] and v["controls"]["K1_MUT_s0"]["pass"] is False
    assert v["outcome"] == "NO_OUTCOME_DRAWN_CONTROL_FAILED"


def test_K2_goes_red_when_the_ruler_differs(tmp_path, ci):
    def shift_harness(w):
        s = w["seeds"]["s0"]
        rows = list(csv.reader(open(s["h"])))
        for r in rows[1:6]:
            r[3] = str(float(r[3]) - 0.05)
        csv.writer(open(s["h"], "w", newline="")).writerows(rows)
    v = run_read(make_world(tmp_path, perturb=shift_harness), ci)
    k2 = v["controls"]["K2_s0"]
    assert k2["pass"] is False and k2["frac_within_1e-3"] == round((NT - 5) / NT, 6) and v["controls"]["K2_s1"]["pass"]
    assert v["outcome"] == "NO_OUTCOME_DRAWN_CONTROL_FAILED"


def test_K2_bars_exact():
    toks = [tok(i) for i in range(100)]
    own = np.full(100, 0.5)
    h = {t: 0.5 for t in toks}
    assert FH.k2_nsel(toks, own, h)["pass"]
    for t in toks[:2]:
        h[t] = 0.6                                              # 98 % within: passes the fraction bar, mean abs 0.2 x100 <= 0.5
    assert FH.k2_nsel(toks, own, h)["pass"]
    h[toks[2]] = 0.6                                            # 97 %: fails
    assert not FH.k2_nsel(toks, own, h)["pass"]
    h2 = {t: 0.5 + 0.006 for t in toks}                         # every token off by 0.6 x100: fraction bar and mean bar both fail
    assert not FH.k2_nsel(toks, own, h2)["pass"]
    h3 = {t: 0.5 for t in toks}
    h3.pop(toks[0])
    assert not FH.k2_nsel(toks, own, h3)["pass"]                # a missing harness row is a fail, not a skip


def test_K3_goes_red_on_a_nan_subscore_and_on_a_short_fan(tmp_path, ci):
    def nan_sub(w):
        s = w["seeds"]["s0"]
        p = s["dir"] / "scores" / f"{w['tokens'][4]}.npz"
        z = dict(np.load(p))
        z["ttc"][17] = np.nan
        np.savez(p, **z)
    v = run_read(make_world(tmp_path, perturb=nan_sub), ci)
    assert v["controls"]["K3_s0"]["pass"] is False and v["controls"]["K3_s0"]["sub_scores_finite_149"]["ttc"] is False
    fan = {"anchor_traj": np.zeros((3, 117, 8, 2), np.float32)}
    assert not FH.k3_fan_shape(fan, {s: np.zeros((3, N)) for s in FH.SUBS})["pass"]


def test_K4_bound_violation_is_caught():
    assert FH.k4_bound(np.array([0.5, 0.6]), np.array([0.5, 0.7]), np.array([1, 2]))["pass"]
    r = FH.k4_bound(np.array([0.5, 0.8]), np.array([0.5, 0.7]), np.array([1, 2]))
    assert not r["pass"] and r["n_violations"] == 1
    assert not FH.k4_bound(np.array([0.5]), np.array([0.5]), np.array([N]))["pass"]            # sel_idx out of range


def test_K5_goes_red_on_a_missing_token_a_duplicate_set_and_a_missing_seed(tmp_path, ci):
    def drop_fan_token(w):
        s = w["seeds"]["s1"]
        z = dict(np.load(s["fan"]))
        keep = np.arange(NT) != 7
        np.savez(s["fan"], **{k: (v[keep] if getattr(v, "shape", ())[:1] == (NT,) else v) for k, v in z.items()})
    v = run_read(make_world(tmp_path, perturb=drop_fan_token), ci)
    assert v["controls"]["K5"]["pass"] is False and v["controls"]["K5"]["seeds"]["s1"]["fan"]["missing"] == 1
    (tmp_path / "b").mkdir()
    w = make_world(tmp_path / "b")
    toks = w["tokens"]
    cov = {"s0": {k: set(toks) for k in ("fan", "seam", "scores", "harness")}}
    assert not FH.k5_coverage(toks, cov, NT)["pass"]                                            # a seed absent
    cov["s1"] = {k: set(toks) for k in ("fan", "seam", "scores", "harness")}
    assert FH.k5_coverage(toks, cov, NT)["pass"]
    assert not FH.k5_coverage(toks, cov, NT + 1)["pass"]                                        # wrong expected count


def test_missing_scores_refuse_the_outcome(tmp_path, ci):
    def rm(w):
        os.remove(w["seeds"]["s0"]["dir"] / "scores" / f"{w['tokens'][0]}.npz")
    v = run_read(make_world(tmp_path, perturb=rm), ci)
    assert not v["controls_all_pass"] and v["outcome"].startswith("NO_OUTCOME_DRAWN")


# ----------------------------------------------------------------------------------------------------------------------- beside
def test_beside_items():
    rng = np.random.default_rng(1)
    n = 20
    sub = {s: rng.uniform(0, 1, (n, N)) for s in FH.SUBS}
    sel = rng.integers(0, N, n)
    b = FH.beside(sub, sel, sub["pdms"] + 0.0)            # a perfect sel_score
    assert abs(b["sel_score_vs_pdms_spearman_within_token"]["mean"] - 1.0) < 1e-12
    oi = sub["pdms"].argmax(1)
    assert abs(b["per_subscore_gap_oracle_minus_own_x100"]["nc"] - 100 * (sub["nc"][np.arange(n), oi] - sub["nc"][np.arange(n), sel]).mean()) < 1e-3
    assert b["mean_pdms_x100"]["uniform_random_candidate"] == round(100 * sub["pdms"].mean(), 4)
    assert FH.beside(sub, sel, None)["sel_score_vs_pdms_spearman_within_token"]["status"] == "UNAVAILABLE"
    assert FH.beside(sub, oi)["frac_own_is_oracle_index"] == 1.0


def test_spearman_ties_and_constants():
    assert FH.average_rank(np.array([3, 1, 1, 2])).tolist() == [4.0, 1.5, 1.5, 3.0]
    s = np.array([[1, 2, 3, 4.0], [5, 5, 5, 5.0]])
    p = np.array([[4, 3, 2, 1.0], [1, 2, 3, 4.0]])
    r = FH.spearman_within_token(s, p)
    assert r["n_tokens_defined"] == 1 and abs(r["mean"] + 1.0) < 1e-12


# ----------------------------------------------------------------------------------------------------------------------- oracle seam
def test_oracle_seam_schema_and_content(tmp_path, ci):
    v = run_read(make_world(tmp_path), ci, oracle_seam_dir=str(tmp_path / "o"))
    for sd, name in FH.SEED_FILES.items():
        p = v["beside"][sd]["oracle_seam"]["path"]
        z = np.load(p, allow_pickle=False)
        own = np.load(str(tmp_path / sd / f"seam_{name}.npz"))
        assert set(z.files) == {"token", "fingerprint", "source", "poses", "knots", "sampling", "arm"} == set(own.files)
        assert list(z["token"]) == list(own["token"]) and list(z["fingerprint"]) == list(own["fingerprint"])
        assert z["poses"].shape == (NT, 8, 3) and z["knots"].shape == (NT, 8, 2) and str(z["arm"]) == "ORACLE_" + name
        fan = np.load(str(tmp_path / sd / f"fan_{name}.npz"))
        pdms = np.stack([np.load(tmp_path / sd / "scores" / f"{t}.npz")["pdms"] for t in own["token"]])
        oi = pdms.argmax(1)
        assert np.array_equal(z["knots"], fan["anchor_traj"][np.arange(NT), oi])
        assert np.allclose(z["poses"][5], converter()(z["knots"][5].astype(np.float64)), atol=1e-6)
        assert not np.array_equal(z["knots"], own["knots"])            # the oracle differs from the own pick


def test_oracle_seam_refuses_a_seam_token_without_a_fan_row(tmp_path):
    w = make_world(tmp_path)
    s = w["seeds"]["s0"]
    fan = FH.load_fan(s["fan"])
    seam = FH.load_seam(s["seam"])
    fan = {k: (v[:-1] if getattr(v, "shape", ())[:1] == (NT,) else v) for k, v in fan.items()}
    with pytest.raises(FH.ReadRefused, match="no fan row"):
        FH.write_oracle_seam(str(tmp_path / "x.npz"), seam, fan, np.zeros(NT - 1, int), converter())


# ----------------------------------------------------------------------------------------------------------------------- metric cache + score glue
class FakeMC:
    def __init__(self, with_fields=True):
        if with_fields:
            self.trajectory, self.ego_state, self.observation = "TRAJ", "EGO", "OBS"
            self.centerline, self.route_lane_ids, self.drivable_area_map = "CL", ("a", "b"), "DAM"
            self.file_path = "ignored"


def test_parts_from_metric_cache_order_and_refusal():
    assert FH.parts_from_metric_cache(FakeMC()) == ("TRAJ", "EGO", "OBS", "CL", ["a", "b"], "DAM")
    with pytest.raises(FH.ReadRefused, match="trajectory"):
        FH.parts_from_metric_cache(FakeMC(False))


def test_load_metric_cache_lzma_and_raw(tmp_path):
    for name, blob in (("a", lzma.compress(pickle.dumps(FakeMC()))), ("b", pickle.dumps(FakeMC()))):
        p = tmp_path / f"{name}.pkl"
        p.write_bytes(blob)
        assert FH.parts_from_metric_cache(FH.load_metric_cache(str(p)))[0] == "TRAJ"


def test_cache_index_any_depth_and_duplicate_refused(tmp_path):
    for rel in ("logA/typeX/tokenone", "logB/typeY/tokentwo"):
        d = tmp_path / rel
        d.mkdir(parents=True)
        (d / "metric_cache.pkl").write_bytes(b"x")
    idx = FH.build_cache_index(str(tmp_path))
    assert sorted(idx) == ["tokenone", "tokentwo"]
    d = tmp_path / "logC/typeZ/tokenone"
    d.mkdir(parents=True)
    (d / "metric_cache.pkl").write_bytes(b"x")
    with pytest.raises(FH.ReadRefused, match="two metric caches"):
        FH.build_cache_index(str(tmp_path))


def test_score_one_hands_score_plans_the_right_parts_and_candidates(tmp_path, monkeypatch):
    """_score_one with a FAKE score_plans: asserts the ``parts`` tuple order, 149 converted plans, atomic per-token output, error capture."""
    seen = {}

    class PT:
        @staticmethod
        def score_plans(parts, plans8):
            seen["parts"], seen["plans"] = parts, plans8
            return {s: np.arange(len(plans8), dtype=np.float64) * (i + 1) for i, s in enumerate(FH.SUBS)}

    monkeypatch.setitem(FH._W, "PT", PT)
    monkeypatch.setitem(FH._W, "conv", converter())
    mcp = tmp_path / "metric_cache.pkl"
    mcp.write_bytes(lzma.compress(pickle.dumps(FakeMC())))
    knots = np.cumsum(np.ones((N, 8, 2), np.float32), axis=1)
    out = tmp_path / "tok.npz"
    r = FH._score_one(("tok", str(mcp), knots, str(out)))
    assert r["ok"] and seen["parts"] == ("TRAJ", "EGO", "OBS", "CL", ["a", "b"], "DAM") and seen["plans"].shape == (N, 8, 3)
    z = np.load(out)
    assert set(z.files) == set(FH.SUBS) | {"token"} and z["pdms"].shape == (N,) and not list(tmp_path.glob("*.tmp*"))
    bad = FH._score_one(("tok2", str(tmp_path / "nope.pkl"), knots, str(tmp_path / "tok2.npz")))
    assert bad["ok"] is False and "FileNotFoundError" in bad["err"] and not (tmp_path / "tok2.npz").exists()


def test_score_main_resumes_and_reports_absent_caches(tmp_path, monkeypatch):
    """score_main with the pool and navsim stubbed: pre-existing per-token outputs are skipped; a token with no metric cache is reported, rc 1."""
    monkeypatch.setattr(FH, "require_navsim_v11", lambda: None)
    toks = [tok(i) for i in range(4)]
    fan = tmp_path / "fan.npz"
    np.savez(fan, token=np.asarray(toks), anchor_traj=np.zeros((4, N, 8, 2), np.float32), sel_idx=np.zeros(4, int))
    cache = tmp_path / "cache"
    for t in toks[:3]:
        (cache / "l" / "s" / t).mkdir(parents=True)
        (cache / "l" / "s" / t / "metric_cache.pkl").write_bytes(b"x")
    out = tmp_path / "out"
    out.mkdir()
    np.savez(out / f"{toks[0]}.npz", token=np.asarray(toks[0]), **{s: np.zeros(N, np.float32) for s in FH.SUBS})      # already done

    class FakePool:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def imap_unordered(self, fn, jobs, chunksize=1):
            for j in jobs:
                np.savez(j[3], token=np.asarray(j[0]), **{s: np.zeros(N, np.float32) for s in FH.SUBS})
                yield {"token": j[0], "ok": True, "cpu_s": 1.0}

    import multiprocessing as mp
    monkeypatch.setattr(mp, "Pool", FakePool)
    a = types.SimpleNamespace(fan_npz=str(fan), cache_dir=str(cache), refe_dir="x", out=str(out), workers=99, limit=0, harness_csv="")
    assert FH.score_main(a) == 1
    rec = json.load(open(out / "_score_record.json"))
    assert rec["n_absent_cache"] == 1 and rec["absent_head"] == [toks[3]] and rec["workers"] == FH.MAX_WORKERS and rec["n_scored_on_disk"] == 3


def test_load_navsim_ci_pins_and_refuses(tmp_path):
    with pytest.raises(FH.ReadRefused):
        FH.load_navsim_ci(str(tmp_path / "missing.py"))
    bad = tmp_path / "navsim_ci.py"
    bad.write_text("ESTIMATOR='x'\nCLUSTER_UNIT='log_name'\nN_BOOT=1\nMIN_CLUSTERS=8\n")
    with pytest.raises(FH.ReadRefused, match="not the registered estimator"):
        FH.load_navsim_ci(str(bad))


def test_bootstrap_matches_the_estimator_directly(ci):
    rng = np.random.default_rng(3)
    g = rng.uniform(0, 30, 60)
    cl = [f"log{i // 6}" for i in range(60)]
    r = FH.bootstrap_H(g, cl, ci, n_boot=300, seed=0)
    d = ci.log_cluster_bootstrap(g, cl, aggregation=ci.AGG_SINGLE_STAGE, n_boot=300, seed=0)
    assert (r["H"], r["lo"], r["hi"]) == (d["point"], d["lo"], d["hi"])
    few = FH.bootstrap_H(g[:12], [f"l{i // 6}" for i in range(12)], ci, n_boot=50)
    assert few["status"] == "UNAVAILABLE"                           # < 8 logs: refused, never a fallback to tokens


# ----------------------------------------------------------------------------------------------------------------------- POD ONLY
def test_pod_only_real_score():
    pytest.importorskip("navsim")
    fan, cache, refe = (os.environ.get(k) for k in ("FANHEAD_SMOKE_FAN", "FANHEAD_SMOKE_CACHE", "FANHEAD_REFE_DIR"))
    if not (fan and cache and refe):
        pytest.skip("pod smoke inputs not set")
    FH.require_navsim_v11()
    FH._init_worker(refe)
    f = FH.load_fan(fan)
    idx = FH.build_cache_index(cache)
    t = str(f["token"][0])
    out = os.path.join(os.environ.get("TMPDIR", "/tmp"), "fanhead_smoke_one.npz")
    r = FH._score_one((t, idx[t], f["anchor_traj"][0], out))
    assert r["ok"], r
    z = np.load(out)
    assert z["pdms"].shape == (N,) and np.isfinite(z["pdms"]).all()


def test_converter_by_path_equals_package_import(monkeypatch):
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(here, "_ref", "taniteval", "bench", "navsim", "bridge.py")
    k = np.cumsum(np.ones((8, 2)), 0) * [3.0, 0.2]
    a, b = FH.default_converter(p)(k), FH.default_converter()(k)
    assert np.array_equal(a, b)
    monkeypatch.setenv("FANHEAD_BRIDGE_PY", p)
    assert np.array_equal(FH.default_converter()(k), a)
