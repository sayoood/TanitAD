"""test_a190.py -- card ADD190 kit: names, controls, planted worlds, refusals, list, instruments. Small numpy arrays only; no model, no GPU."""
import json, os, sys
os.environ["A190_PMIN"] = "150"
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
import numpy as np
import pytest
import reader_a190 as R

A1 = R.A1


@pytest.fixture(autouse=True)
def small_boot(monkeypatch):
    monkeypatch.setattr(A1, "B_BOOT", 200)
    monkeypatch.setattr(A1, "ALPHAS", (1.0, 100.0, 1e4, 1e6))


def lbs(**kw):
    base = {s: {"s0": -0.1, "s1": -0.1} for s in R.STAGES}
    for k, v in kw.items():
        base[k] = {b: v[i] for i, b in enumerate(("s0", "s1"))}
    return base


# ---------------------------------------------------------------- names: reachable, first match
def test_every_name_reachable():
    got = {R.name_of(False, lbs()), R.name_of(True, lbs(L2=(0.1, 0.1))), R.name_of(True, lbs(L1=(0.1, 0.1))), R.name_of(True, lbs(TOK=(0.1, 0.1))), R.name_of(True, lbs())}
    assert got == set(R.NAMES) and len(got) == 5


def test_first_match_order():
    assert R.name_of(True, lbs(L2=(0.1, 0.1), L1=(0.1, 0.1), TOK=(0.1, 0.1))) == R.NAMES[1]
    assert R.name_of(True, lbs(L1=(0.1, 0.1), TOK=(0.1, 0.1))) == R.NAMES[2]
    assert R.name_of(False, lbs(L2=(0.1, 0.1), L1=(0.1, 0.1), TOK=(0.1, 0.1))) == R.NAMES[0]
    # both bases are needed
    assert R.name_of(True, lbs(L2=(0.1, -0.1))) == R.NAMES[4]
    assert R.name_of(True, lbs(L2=(0.1, -0.1), L1=(0.1, 0.1))) == R.NAMES[2]
    # a stage at exactly 0 is not above 0
    assert R.name_of(True, lbs(L2=(0.0, 0.0))) == R.NAMES[4]


GOOD = dict(c1_ok=True, plant_lb=[0.05, 0.04], perm_dr2=[0.0, -0.1, 0.02], perm_contrast_lb=[-0.01, 0.0], ckpt_ok=True, route_ok=True, break_refused=True)


def test_controls_ok_baseline_and_each_failing_case_gives_row_1():
    assert R.controls_ok(**GOOD)
    bad = [dict(c1_ok=False), dict(plant_lb=[0.05, 0.0]), dict(plant_lb=[-0.01, 0.04]), dict(perm_dr2=[0.0, 0.0201]), dict(perm_contrast_lb=[0.001]), dict(ckpt_ok=False),
           dict(route_ok=False), dict(break_refused=False), dict(n_p_ok=False)]
    for b in bad:
        kw = dict(GOOD, **b)
        ok = R.controls_ok(**kw)
        assert not ok, b
        assert R.name_of(ok, lbs(L2=(0.5, 0.5))) == R.NAMES[0]


# ---------------------------------------------------------------- synthetic world
def world(nc=40, nt=25, seed=0):
    rng = np.random.default_rng(seed)
    clips = [f"clip{i:03d}" for i in range(nc)]
    ci = np.repeat(np.arange(nc), nt); t = np.tile(np.arange(10, 10 + nt), nc)
    ego = rng.normal(size=(len(ci), 33))
    gap = 45 + 6 * rng.normal(size=nc)[ci] + 4 * rng.normal(size=len(ci))
    gap = np.clip(gap, 30.5, 59.5)
    return R.Frame190(clips, ci, t, ego, gap), rng


def states(fr, rng, D=6, signal=None, snr=2.0):
    gz = (fr.gap - fr.gap.mean()) / fr.gap.std()
    st = {s: rng.normal(size=(len(fr.ci), D)) for s in R.STAGES}
    return st, gz


def with_signal(st, gz, stages, rng, snr=2.5):
    o = {k: v.copy() for k, v in st.items()}
    for s in stages:
        o[s][:, 0] = snr * gz + 0.5 * rng.normal(size=len(gz))
    return o


def run_world(stages, controls_pass=True):
    fr, rng = world()
    ctl, gz = {}, None
    ctl_b, int_b = {}, {}
    for b in ("s0", "s1"):
        st, gz = states(fr, rng)
        ctl_b[b] = st
        int_b[b] = with_signal(st, gz, stages, rng)
    # the planted power control lives in CTLr's L2: give CTLr real per-base independence from the gap (noise), so the control reads the reader's power
    c1 = {"PASS": controls_pass}
    return R.assemble(fr, int_b, ctl_b, c1, True, True, True)


def test_planted_world_tok_gives_stops_at_tokens():
    r = run_world(("TOK",))
    assert r["controls_ok"], r["controls"]
    assert r["NAME"] == R.NAMES[3]


def test_planted_world_l1_gives_stops_at_l1():
    r = run_world(("TOK", "L1"))
    assert r["controls_ok"], r["controls"]
    assert r["NAME"] == R.NAMES[2]


def test_planted_world_l2_gives_reaches():
    r = run_world(("TOK", "L1", "L2"))
    assert r["controls_ok"], r["controls"]
    assert r["NAME"] == R.NAMES[1]


def test_noise_world_gives_absent():
    r = run_world(())
    assert r["controls_ok"], r["controls"]
    assert r["NAME"] == R.NAMES[4]


def test_failed_control_gives_row_1_even_with_a_planted_effect():
    r = run_world(("TOK", "L1", "L2"), controls_pass=False)
    assert not r["controls_ok"] and r["NAME"] == R.NAMES[0]


def test_failed_route_or_ckpt_or_break_gives_row_1():
    fr, rng = world()
    ctl = {b: states(fr, rng)[0] for b in ("s0", "s1")}; gz = (fr.gap - fr.gap.mean()) / fr.gap.std()
    itn = {b: with_signal(ctl[b], gz, ("TOK", "L1", "L2"), rng) for b in ctl}
    for args in ((False, True, True), (True, False, True), (True, True, False)):
        r = R.assemble(fr, itn, ctl, {"PASS": True}, *args)
        assert r["NAME"] == R.NAMES[0], args


def test_leak_in_permuted_labels_gives_row_1():
    """States that carry the CLIP identity read permuted labels above zero -> control 3 fails."""
    fr, rng = world(nc=40, nt=25, seed=3)
    ctl, itn = {}, {}
    gp = fr.permuted_gap()
    for b in ("s0", "s1"):
        st, gz = states(fr, rng)
        ctl[b] = st
        o = {k: v.copy() for k, v in st.items()}
        for s in R.STAGES:
            o[s][:, 0] = np.where(np.isfinite(gp), (gp - np.nanmean(gp)) / np.nanstd(gp), 0.0) * 3          # the permuted label itself written into the state
        itn[b] = o
    r = R.assemble(fr, itn, ctl, {"PASS": True}, True, True, True)
    assert not r["controls"]["3_permuted_dr2_le_0.02"] and r["NAME"] == R.NAMES[0]


# ---------------------------------------------------------------- planted power control
def test_planted_direction_reads_the_gap_at_the_planted_r2_in_closed_form():
    fr, rng = world(nc=60, nt=40, seed=1)
    Z = rng.normal(size=(len(fr.ci), 12))
    for r2 in (0.05, 0.15, 0.5):
        Zp = R.plant_direction(Z, fr.gap, r2)
        assert abs(R.plant_closed_form_r2(Zp, Z, fr.gap) - r2) < 1e-9
        # only the one direction moved
        u = np.random.default_rng(11).normal(size=12); u /= np.linalg.norm(u)
        P = np.eye(12) - np.outer(u, u)
        assert np.allclose(Zp @ P, Z @ P)


def test_planted_power_control_detects_the_plant_and_not_the_unplanted_state():
    fr, rng = world(nc=60, nt=40, seed=2)
    Z = rng.normal(size=(len(fr.ci), 12)); m = fr.mask("far")
    su, _ = R.read_state(fr, Z, fr.gap, m)
    sp, _ = R.read_state(fr, R.plant_direction(Z, fr.gap, 0.15), fr.gap, m)
    assert R.contrast(sp, su, fr.W)["ci"][0] > 0
    sp2, _ = R.read_state(fr, R.plant_direction(Z, fr.gap, 0.0), fr.gap, m)
    assert R.contrast(sp2, su, fr.W)["ci"][0] <= 0.02


# ---------------------------------------------------------------- E0 tokens handed to INT
GOODMAN = {"arm": "E1_s0", "lora_sha256": R.LORA_SHA, "n_ok": 10, "fails": []}


def test_e0_tokens_as_int_refused():
    assert R.refuse_if_e0(GOODMAN, [0.39, 0.4, 0.38], 10) is None
    assert R.refuse_if_e0(None, [0.4], 10)                               # an E0 folder has no manifest
    assert R.refuse_if_e0(GOODMAN, [0.0, 0.0, 0.0], 10)                  # forged manifest, E0 content
    assert R.refuse_if_e0(GOODMAN, [0.39, 0.0, 0.4], 10)                 # one clip is E0
    assert R.refuse_if_e0(dict(GOODMAN, arm="E0"), [0.4], 10)
    assert R.refuse_if_e0(dict(GOODMAN, lora_sha256="0" * 64), [0.4], 10)
    assert R.refuse_if_e0(dict(GOODMAN, n_ok=9), [0.4], 10)
    assert R.refuse_if_e0(dict(GOODMAN, fails=[{"clip": "x"}]), [0.4], 10)
    assert R.refuse_if_e0(GOODMAN, [], 10)


def test_check_int_tokens_refuses_an_e0_folder_on_disk(tmp_path):
    torch = pytest.importorskip("torch")
    P = ["a", "b", "c", "d"]
    u = tmp_path / "union"; (u / "clips").mkdir(parents=True)
    for c in P:
        torch.save({"pool4x10": torch.randn(3, 4, 8)}, u / "clips" / f"{c}.pt")
    # the E0 folder itself, with a forged valid manifest
    json.dump(dict(GOODMAN, n_ok=4), open(u / "clips" / "A190_E1_TOKENS.json", "w"))
    assert "indistinguishable" in R.check_int_tokens(str(u / "clips"), P, str(u))
    e = tmp_path / "e1"; e.mkdir()
    for c in P:
        torch.save({"pool4x10": torch.randn(3, 4, 8)}, e / f"{c}.pt")
    json.dump(dict(GOODMAN, n_ok=4), open(e / "A190_E1_TOKENS.json", "w"))
    assert R.check_int_tokens(str(e), P, str(u)) is None


# ---------------------------------------------------------------- read set P
def test_clip_list_count_sha_first_and_stop_under_150(tmp_path):
    P = [f"c{i:04d}" for i in range(183)]
    n, sha = R.write_clip_list(str(tmp_path / "P.txt"), P)
    first = open(tmp_path / "P.txt").readline().split()
    assert first == ["count", "183", "sha256", sha] and R.read_clip_list(str(tmp_path / "P.txt")) == P
    with pytest.raises(RuntimeError):
        R.write_clip_list(str(tmp_path / "Q.txt"), P[:149])
    assert not (tmp_path / "Q.txt").exists()
    R.write_clip_list(str(tmp_path / "R.txt"), P[:150])
    txt = open(tmp_path / "P.txt").read().replace("c0005", "c9999")
    open(tmp_path / "T.txt", "w").write(txt)
    with pytest.raises(RuntimeError):
        R.read_clip_list(str(tmp_path / "T.txt"))


def test_build_clip_list_needs_union_and_frames():
    P = R.build_clip_list(["b", "a", "c", "d"], lambda c: c != "c", lambda c: c != "d")
    assert P == ["a", "b"]


def tiny_tab():
    clips = ["x", "y", "z"]
    ci = np.array([0, 0, 1, 1, 2, 2]); t = np.array([10, 11, 10, 11, 10, 11]); return {"clips": clips, "clip_idx": ci, "t": t, "egoh": np.arange(6 * 33.0).reshape(6, 33), "gap": np.arange(6) + 30.0}


def test_rows_for_P_order_and_selection():
    r = R.rows_for_P(tiny_tab(), ["z", "x"])
    assert list(r["ci"]) == [0, 0, 1, 1] and list(r["src_row"]) == [4, 5, 0, 1] and r["clips"] == ["z", "x"]


def test_time_index_check_passes_and_catches_a_shift():
    T = 40; rng = np.random.default_rng(0)
    cache = {c: tuple(rng.normal(size=T) for _ in range(3)) for c in ("x", "y")}
    ci = np.repeat([0, 1], 5); t = np.tile(np.arange(10, 15), 2)
    ego = np.zeros((10, 33))
    for i in range(10):
        c = ("x", "y")[ci[i]]
        ego[i] = np.concatenate([cache[c][k][t[i] - 10:t[i] + 1] for k in range(3)])
    rows = {"clips": ["x", "y"], "ci": ci, "t": t, "ego": ego}
    assert R.time_index_check(rows, lambda c: cache[c])["PASS"]
    shifted = dict(rows, t=t + 1)
    assert not R.time_index_check(shifted, lambda c: cache[c])["PASS"]
    assert not R.time_index_check(dict(rows, t=t + 100), lambda c: cache[c])["PASS"]


# ---------------------------------------------------------------- control 1 and instruments
def test_control1_on_banked_style_predictions(tmp_path):
    rng = np.random.default_rng(0)
    nc, nt = 30, 20
    ci_all = np.repeat(np.arange(nc), nt); y = rng.normal(size=nc * nt) + 0.5 * rng.normal(size=nc)[ci_all]
    P0 = y + rng.normal(size=nc * nt) * 0.5; P1 = y + rng.normal(size=nc * nt) * 0.5; E0 = y + rng.normal(size=nc * nt) * 1.5
    for a, p in (("E0", E0), ("E1_s0", P0)):
        np.savez(tmp_path / f"{a}.npz", P0=p, P1=(P1 if a == "E1_s0" else E0), PE=p, y=y, ci=ci_all)
    rows = {"clips": [f"c{i}" for i in range(nc)], "ci": ci_all, "gap": y, "src_row": np.arange(nc * nt)}
    r = R.control1(str(tmp_path), rows)
    assert r["PASS"] and r["seed0"]["delta"] > 0
    np.savez(tmp_path / "E1_s0.npz", P0=E0, P1=E0, PE=E0, y=y, ci=ci_all)
    assert not R.control1(str(tmp_path), rows)["PASS"]


def test_dr2_matches_a1_r2_stats_and_contrast_with_itself_is_zero():
    fr, rng = world(seed=4)
    Z = rng.normal(size=(len(fr.ci), 5)); m = fr.mask("far")
    s, _ = R.read_state(fr, Z, fr.gap, m)
    c = R.contrast(s, s, fr.W)
    assert c["contrast"] == 0.0 and c["ci"] == [0.0, 0.0]
    d = R.dr2(s, fr.W)
    assert abs(d["dr2"] - (d["r2_state_ego"] - d["r2_ego"])) < 1e-9


def test_closing_speed_from_logged_gap():
    fr = R.Frame190(["a"], np.zeros(5, int), np.arange(10, 15), np.zeros((5, 33)), np.array([40.0, 39.0, 38.0, 37.0, 36.0]))
    cl = fr.closing()
    assert np.isnan(cl[0]) and np.isnan(cl[-1]) and np.allclose(cl[1:-1], 5.0)      # gap shrinks 1 m per 0.2 s


def test_redact_keeps_no_number():
    o = R.redact({"a": 0.123, "b": [0.5, {"c": float("nan")}], "n": 3, "ok": True})
    assert o == {"a": "finite", "b": ["finite", {"c": "NOT-FINITE"}], "n": 3, "ok": True}


