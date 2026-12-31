"""test_speeddb.py -- CPU tests of the PREREG_SPEEDDB read (synthetic data, plus C1 on T6's real banked data).  Run the WHOLE file:
  python -I -m pytest -q -p no:cacheprovider --basetemp C:/Users/Admin/spdb_tmp/bt test_speeddb.py"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import speeddb_read as R  # noqa: E402
import run_speeddb as RUN  # noqa: E402

LOW = 6.0


def need_mem():
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("l", ctypes.c_ulong), ("ml", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "ae")]
    m = MS()
    m.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    free = m.apf / 2**30
    assert free >= LOW, f"free commit {free:.1f} GiB < {LOW}: not run (wait, rerun)"       # a FAIL, never a silent skip


def D(d, lo, hi, per):
    return {"D": d, "ci95": [lo, hi], "per_seed_D": per}


# ------------------------------------------------------------------ names
def test_names_every_name_reachable_and_boundaries():
    n = R.name_of
    assert n(D(-1.5, -2.0, -1.2, [-1.4, -1.6]), True) == "SPEEDDB-LOWERS"
    assert n(D(-0.2, -0.5, 0.3, [-0.1, -0.3]), True) == "SPEEDDB-NO-EFFECT"
    assert n(D(1.6, 1.2, 2.0, [1.5, 1.7]), True) == "SPEEDDB-RAISES"
    assert n(D(-0.8, -1.6, 0.1, [-0.8, -0.8]), True) == "UNRESOLVED"
    assert n(D(-1.5, -2.0, -1.2, [-1.4, -1.6]), False) == "BLOCKED"
    # LOWERS boundaries: upper CI exactly -1.0 is NOT below -1.0
    assert n(D(-1.5, -2.0, -1.0, [-1.4, -1.6]), True) == "UNRESOLVED"
    assert n(D(-1.5, -2.0, -1.0001, [-1.4, -1.6]), True) == "SPEEDDB-LOWERS"
    # D must be below -F (0.248): D = -0.2 with a CI below -1 cannot occur in practice, but the clause is read as written
    assert n(D(-0.2, -2.0, -1.2, [-0.1, -0.3]), True) == "UNRESOLVED"
    # both per-seed D below 0
    assert n(D(-1.5, -2.0, -1.2, [-3.0, 0.0]), True) == "UNRESOLVED"
    assert n(D(-1.5, -2.0, -1.2, [-3.0, 0.1]), True) == "UNRESOLVED"
    # RAISES boundary: lower CI exactly +1.0 is not above
    assert n(D(1.6, 1.0, 2.0, [1.5, 1.7]), True) == "UNRESOLVED"
    # NO-EFFECT boundaries: the whole CI inside the open interval (-1, +1)
    assert n(D(0.0, -1.0, 0.5, [0.0, 0.0]), True) == "UNRESOLVED"
    assert n(D(0.0, -0.5, 1.0, [0.0, 0.0]), True) == "UNRESOLVED"
    assert n(D(0.0, -0.9999, 0.9999, [0.0, 0.0]), True) == "SPEEDDB-NO-EFFECT"


def synth_blocks(shift, n_ep=30, per_ep=6, seed=3):
    rng = np.random.default_rng(seed)
    out = []
    for k in (0, 1):
        g = np.repeat(np.arange(n_ep), per_ep)
        keys = [(int(c), int(t)) for c, t in zip(g, np.tile(np.arange(per_ep), n_ep))]
        base = rng.normal(5.0, 0.3, len(g)) + np.repeat(rng.normal(0, 0.2, n_ep), per_ep)
        out.append({"keys": keys, "valid": np.ones(len(g), bool), "group": g, "base": base})
    return out


def with_arm(blocks, shift, seed):
    rng = np.random.default_rng(seed)
    res = []
    for b in blocks:
        ea = b["base"] + shift + rng.normal(0, 0.05, len(b["base"]))
        res.append({"keys": b["keys"], "valid": b["valid"].copy(), "group": b["group"], "ex_a": ea, "ex_c": ea * 0.0})
    return res


def test_primary_delta_recovers_shift_and_names():
    bl = synth_blocks(0)
    t6, t8 = with_arm(bl, 0.0, 1), with_arm(bl, -1.5, 2)
    d = R.delta(t8, t6, "ex_a")
    assert abs(d["D"] - (-1.5)) < 0.05 and d["ci95"][1] < -1.0 and all(x < 0 for x in d["per_seed_D"])
    assert R.name_of(d, True) == "SPEEDDB-LOWERS"
    d0 = R.delta(t6, t6, "ex_a")
    assert d0["D"] == 0.0 and d0["ci95"] == [0.0, 0.0]            # identity: an arm against itself reads exactly 0


def test_D_sign_mutant_goes_red():
    """the sign of D_T8 is T8 minus T6.  A mutant computing T6 minus T8 must NOT read the expected name on the planted effect"""
    bl = synth_blocks(0)
    t6, t8 = with_arm(bl, 0.0, 1), with_arm(bl, -1.5, 2)
    assert R.name_of(R.delta(t8, t6, "ex_a"), True) == "SPEEDDB-LOWERS"
    mutant = R.name_of(R.delta(t6, t8, "ex_a"), True)               # the mutated sign
    assert mutant == "SPEEDDB-RAISES" and mutant != "SPEEDDB-LOWERS"


def test_paired_uses_window_keys_and_validity():
    bl = synth_blocks(0)
    t6, t8 = with_arm(bl, 0.0, 1), with_arm(bl, -1.0, 2)
    t8[0]["valid"][:5] = False
    d, g, per, ns = R.paired(t8, t6, "ex_a")
    assert ns[0] == len(bl[0]["keys"]) - 5 and ns[1] == len(bl[1]["keys"])


# ------------------------------------------------------------------ route read
def synth_route(coefs, n_ep=40, per_ep=20, seed=5, noise=0.05, cam_mix=0.6):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_ep), per_ep)
    n = len(g)
    v_own = rng.normal(8, 2, n)
    v_cam = v_own * cam_mix + rng.normal(0, 1.5, n) + 3
    v_scene = rng.normal(8, 2, n) * 0.5 + v_own * 0.5
    b_own, b_cam, b_sc, icpt = coefs
    y = b_own * v_own + b_cam * v_cam + b_sc * v_scene + icpt + rng.normal(0, noise, n)
    return {"y": y, "v_own": v_own, "v_cam": v_cam, "v_scene": v_scene, "group": g}


def test_route_read_recovers_known_coefficients():
    a6 = synth_route((0.9, 0.05, 0.10, 0.3), seed=5)
    a8 = synth_route((0.4, 0.05, 0.60, 0.3), seed=6)
    r = R.route_read({"T6": a6, "T8": a8}, ["v_own", "v_cam", "v_scene"], B=300)
    for lab, want in (("T6", (0.9, 0.05, 0.10, 0.3)), ("T8", (0.4, 0.05, 0.60, 0.3))):
        for c, w in zip(("v_own", "v_cam", "v_scene", "intercept"), want):
            got = r[lab]["coef"][c]
            assert abs(got["b"] - w) < 0.03, (lab, c, got)
            assert got["ci95"][0] <= got["b"] <= got["ci95"][1]
    df = r["difference_T8_minus_T6"]
    assert abs(df["v_own"]["b"] - (-0.5)) < 0.05 and abs(df["v_scene"]["b"] - 0.5) < 0.05
    assert df["v_own"]["ci95"][1] < -0.3 and df["v_scene"]["ci95"][0] > 0.3
    corr = np.array(r["T8"]["corr_regressors"])
    assert corr.shape == (3, 3) and np.allclose(np.diag(corr), 1.0) and np.allclose(corr, corr.T)


def test_route_read_mutant_swapping_cam_and_scene_is_caught():
    a = synth_route((0.9, 0.0, 0.5, 0.0), seed=7)
    ok = R.route_read({"T6": a, "T8": a}, ["v_own", "v_cam", "v_scene"], B=100)["T6"]["coef"]
    assert abs(ok["v_scene"]["b"] - 0.5) < 0.03 and abs(ok["v_cam"]["b"]) < 0.03
    swapped = dict(a, v_cam=a["v_scene"], v_scene=a["v_cam"])           # the mutant: the two regressors exchanged
    bad = R.route_read({"T6": swapped, "T8": swapped}, ["v_own", "v_cam", "v_scene"], B=100)["T6"]["coef"]
    assert abs(bad["v_scene"]["b"] - 0.5) > 0.3 and abs(bad["v_cam"]["b"] - 0.5) < 0.03       # the coefficient lands in the wrong slot: a check on the true slot goes red


def test_route_read_shared_resampling_and_fresh_two_regressors():
    a6, a8 = synth_route((0.9, 0.0, 0.1, 0.0), seed=8), synth_route((0.9, 0.0, 0.1, 0.0), seed=8)
    r = R.route_read({"T6": a6, "T8": a8}, ["v_own", "v_scene"], B=200)
    assert r["difference_T8_minus_T6"]["v_own"]["b"] == 0.0 and r["difference_T8_minus_T6"]["v_own"]["ci95"] == [0.0, 0.0]     # same data, same draws: exactly 0
    assert len(r["T6"]["regressors"]) == 2


def test_plan_speed_knots_10_to_29():
    tr = np.zeros((1, 30, 2))
    tr[0, :, 0] = np.cumsum(np.where(np.arange(30) >= 10, 2.0, 100.0)) * 0.2        # steps into knots 10..29 are 2.0 m/s * 0.2
    # step j = |tr[j+1]-tr[j]|: knots 10..29 use steps (k-1 -> k), k = 10..29
    v = R.plan_speed(tr)
    assert abs(v[0] - 2.0) < 1e-9


# ------------------------------------------------------------------ controls
def test_c5_records(tmp_path):
    def make(arm, rep, summ, passv=True):
        d = tmp_path / arm
        (d / "selfcheck").mkdir(parents=True, exist_ok=True)
        (d / "train").mkdir(exist_ok=True)
        (d / "selfcheck" / "c5_t8.json").write_text(json.dumps({"pass": passv, "probe": {"replaced_by_tick": rep}}))
        (d / "train" / "summary.json").write_text(json.dumps({"dagger_label_replaced": summ}))
    good = {"1": 10, "2": 20, "3": 5}
    make("T8_s0", good, 1234)
    make("T8_s1", good, 99)
    assert R.c5_check(str(tmp_path))["pass"] is True
    make("T8_s1", {"1": 10, "2": 20, "3": 0}, 99)
    assert R.c5_check(str(tmp_path))["pass"] is False
    make("T8_s1", good, 0)
    assert R.c5_check(str(tmp_path))["pass"] is False
    make("T8_s1", good, 99, passv=False)
    assert R.c5_check(str(tmp_path))["pass"] is False
    assert R.c5_check(str(tmp_path / "absent"))["pass"] is False


def test_c4_share():
    b = [{"valid": np.array([True] * 98 + [False] * 2)}, {"valid": np.array([True] * 100)}]
    c = R.c4_share(b)
    assert c["n_aged"] == 200 and c["n_excluded"] == 2 and abs(c["share"] - 0.01) < 1e-12


def test_c1_reproduces_t6_state_part_2_exactly():
    """C1 on T6's REAL banked data: the read's code reproduces H-ST-STATEPART-2's T6 S_along (and S_cross, n, speed cell R2) exactly"""
    need_mem()
    c1 = R.c1_t6()
    json.dump(c1, open(HERE + "/C1_T6.json", "w", encoding="utf-8"), indent=1)
    assert c1["pass"] is True, c1
    assert c1["S_along"]["mine"]["S"] == c1["S_along"]["ref"]["S"]
    assert abs(c1["F_recomputed_abs_diff_T6_per_seed_S_along"] - R.F_CARD) < 5e-4, c1["F_recomputed_abs_diff_T6_per_seed_S_along"]


def test_c4_and_identity_on_t6_real_data():
    need_mem()
    b6 = [R.blk("T6", k) for k in (0, 1)]
    c4 = R.c4_share(b6)
    json.dump(c4, open(HERE + "/C4_T6_check.json", "w", encoding="utf-8"), indent=1)
    assert c4["n_aged"] == R.N_AGED and c4["share"] <= 0.02, c4
    d0 = R.delta(b6, b6, "ex_a")
    assert d0["D"] == 0.0 and d0["ci95"] == [0.0, 0.0]


def test_c2_build_strict_load_on_a_real_checkpoint():
    """the C2 function on T6_s0's checkpoint (same build as T8's): strict load, 0 missing, 0 unexpected"""
    need_mem()
    r = R.c2_build({"T6_s0": "C:/Users/Admin/lever3/runs/T6_s0/train/ckpt_last.pt"})
    json.dump(r, open(HERE + "/C2_T6_check.json", "w", encoding="utf-8"), indent=1)
    assert r["all_pass"] is True and r["arms"]["T6_s0"]["missing"] == [] and r["arms"]["T6_s0"]["unexpected"] == []


# ------------------------------------------------------------------ driver
def test_driver_refuses_to_start_rollouts_without_both_arm_done(tmp_path):
    runs = tmp_path / "runs"
    for a in ("T8_s0", "T8_s1"):
        (runs / a / "train").mkdir(parents=True)
    (runs / "T8_s0" / "ARM_DONE").write_text("x")
    (runs / "T8_s0" / "train" / "ckpt_last.pt").write_text("x")          # s1 has neither ARM_DONE nor a checkpoint
    rc = RUN.main(["--runs", str(runs), "--wait-arm-s", "1", "--poll-s", "0.2", "--rec-dir", str(tmp_path)])
    assert rc == 1
    done = (tmp_path / "SPEEDDB.done").read_text()
    assert "STOP_WAITED_OUT_ARMS" in done and "T8_s1/ARM_DONE" in done.replace("\\", "/")
    seq = json.loads((tmp_path / "SPEEDDB_SEQ.json").read_text())
    assert not [s for s in seq["steps"] if s["step"].startswith(("roll_", "replay_", "argv_diff"))]
    assert not os.path.exists(HERE + "/out/t1/I10T8_RR50E1P30_s0")
    # ARM_DONE alone without the checkpoint is also a wait
    (tmp_path / "SPEEDDB.done").unlink()
    (runs / "T8_s1" / "ARM_DONE").write_text("x")
    assert RUN.main(["--runs", str(runs), "--wait-arm-s", "1", "--poll-s", "0.2", "--rec-dir", str(tmp_path)]) == 1
    assert "ckpt_last.pt" in (tmp_path / "SPEEDDB.done").read_text()


def test_driver_awaited_paths_are_the_card_paths():
    p = RUN.awaited("C:/Users/Admin/lever3/runs")
    assert "C:/Users/Admin/lever3/runs/T8_s0/ARM_DONE" in p and "C:/Users/Admin/lever3/runs/T8_s1/ARM_DONE" in p


def test_argv_diff_form_vs_t6_banked_argv():
    import subprocess
    r = subprocess.run([RUN.PY, "-I", HERE + "/sd_roll.py", "--diff"], capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"), encoding="utf-8")
    assert r.returncode == 0 and "all_pass True" in r.stdout, r.stdout + r.stderr
