"""test_priorsplit.py -- PREREG_PRIORSPLIT C1-C5 logic, the identity, the zero control, the mutant (must go RED), the real-window reachability, the wait / gate logic.
run:  C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -m pytest -q --basetemp F:/TanitAD-scratch/rollhist/deepbank/next_recov/priorsplit/tmp/pt test_priorsplit.py   (whole file, never -k: module fixtures)"""
import json
import math
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pytest  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
import priorsplit as PS  # noqa: E402
import run_priorsplit as RUN  # noqa: E402

S4, S2, SP = PS.S4, PS.S2, PS.SP


# ------------------------------------------------------------------------------------------------ toy
def pinned_map(x, pose, w0):
    """v8f_t1_eval.plan_to_world followed by the wrapper's to_frame, row by row (math.cos, as written in the tool)"""
    out = np.empty(x.shape)
    for i in range(len(x)):
        c, s = math.cos(pose[i, 2]), math.sin(pose[i, 2])
        wx = pose[i, 0] + c * x[i, :, 0] - s * x[i, :, 1]
        wy = pose[i, 1] + s * x[i, :, 0] + c * x[i, :, 1]
        dx, dy = wx - w0[i, 0], wy - w0[i, 1]
        c0, s0 = np.cos(-w0[i, 2]), np.sin(-w0[i, 2])
        out[i] = np.stack([dx * c0 - dy * s0, dx * s0 + dy * c0], -1)
    return out


def toy_rows(rng, n=7, k=10):
    x = rng.normal(size=(n, k, 2)) * 20
    pose = np.concatenate([rng.normal(size=(n, 2)) * 50, rng.uniform(-3, 3, (n, 1)), rng.uniform(0, 30, (n, 1))], 1)
    w0 = np.concatenate([rng.normal(size=(n, 2)) * 50, rng.uniform(-3, 3, (n, 1))], 1)
    return x, pose, w0


def test_to_logged_is_the_pinned_arithmetic():
    x, pose, w0 = toy_rows(np.random.default_rng(0))
    assert np.abs(PS.to_logged(x, pose, w0) - pinned_map(x, pose, w0)).max() <= 1e-12


def test_linear_map_is_the_map_of_a_difference():
    rng = np.random.default_rng(1)
    a, pose, w0 = toy_rows(rng)
    b = rng.normal(size=a.shape)
    d = PS.to_logged(a, pose, w0) - PS.to_logged(b, pose, w0)
    assert np.abs(d - PS.to_logged(a - b, pose, w0, linear=True)).max() <= 1e-12


def toy_blocks(rng, n=40, n_ep=9):
    bl = []
    for s in range(2):
        grp = rng.integers(0, n_ep, n)
        dv = rng.normal(size=n) * 3
        tk = (np.array(PS.KB) + 1) * PS.DT
        a_prior = np.zeros((n, 30))
        a_plan = np.zeros((n, 30))
        a_prior[:, 10:] = 0.9 * dv[:, None] * tk[None] + rng.normal(size=(n, 20)) * 0.3
        a_plan[:, 10:] = 0.5 * dv[:, None] * tk[None] + rng.normal(size=(n, 20)) * 0.3
        a_tau = a_plan + rng.normal(size=a_plan.shape) * 0.1
        bl.append({"dv": dv, "valid": rng.random(n) > 0.1, "group": grp, "a_plan": a_plan, "a_prior": a_prior, "a_tau": a_tau, "a_sig": a_plan})
    return bl


def test_beta_from_episode_sums_equals_statepart4_beta():
    bl = toy_blocks(np.random.default_rng(2))
    S = PS.episode_sums(bl, ("a_plan", "a_prior"))
    for key in ("a_plan", "a_prior"):
        want = S4.beta([dict(b, a_sig=b[key]) for b in bl])["beta"]
        assert abs(float(PS.slope(S, key)[0]) - want) <= 1e-10


def test_bootstrap_uses_the_prereg_resampling_and_one_draw_for_both_slopes():
    # the draws are SP.boot_mean's: its mean-of-resample interval equals the interval rebuilt from PS.draws on the same episodes
    rng = np.random.default_rng(3)
    x = rng.normal(size=200)
    g = rng.integers(0, 17, 200)
    u, inv = np.unique(g, return_inverse=True)
    w = PS.draws(len(u))
    m = (w @ np.bincount(inv, weights=x, minlength=len(u))) / (w @ np.bincount(inv, minlength=len(u)).astype(float))
    assert PS.pct(m) == SP.boot_mean(x, g)
    assert w.shape == (PS.B_BOOT, len(u))
    bl = toy_blocks(rng)
    r = PS.beta_block(bl)
    S = r["_S"]
    w = PS.draws(len(S["n"]))
    assert r["G"]["ci95"] == PS.pct(PS.slope(S, "a_prior", w) - PS.slope(S, "a_plan", w))      # G's interval comes from the paired resample, not from two intervals combined


def test_name_table_in_the_prereg_order():
    n = PS.name_of
    assert n([0.9, 1.1], [0.0, 0.1], False) == "BLOCKED"
    assert n([0.5, 0.8], [0.0, 0.1], True) == "PRIOR-NOT-OWN"
    assert n([0.9, 1.1], [0.0, 0.1], True) == "PRIOR-BOUND"
    assert n([0.9, 1.1], [0.16, 0.3], True) == "RESIDUAL-CORRECTS"
    assert n([0.9, 1.1], [0.05, 0.3], True) == "UNRESOLVED"
    assert n([0.84, 1.1], [0.0, 0.1], True) == "UNRESOLVED"          # lower CI of beta_prior below 0.85: not PRIOR-BOUND
    assert n([0.5, 0.84], [0.2, 0.3], True) == "PRIOR-NOT-OWN"       # PRIOR-NOT-OWN is checked before RESIDUAL-CORRECTS
    assert n([0.9, 1.1], [0.15, 0.3], True) == "UNRESOLVED"          # lower CI of G must be ABOVE 0.15


def test_identity_check_and_its_mutant():
    rng = np.random.default_rng(4)
    P = rng.normal(size=(5, 30, 2)) * 30
    res = rng.normal(size=P.shape)
    plan = P + res
    assert PS.check_split(plan, P, res) <= 1e-12
    # the mutant: the "prior" is read off the plan array -> the identity check reads max|res|, not 0 (RED)
    assert PS.check_split(plan, plan, res) == pytest.approx(np.abs(res).max()) and PS.check_split(plan, plan, res) > PS.TOL["C3"]


def test_zero_residual_gives_exactly_zero_G():
    bl = toy_blocks(np.random.default_rng(5))
    for b in bl:
        b["a_plan"] = b["a_prior"].copy()                   # the plan IS the prior
    r = PS.beta_block(bl, keys=("a_plan", "a_prior"))
    assert r["G"]["value"] == 0.0 and r["G"]["ci95"] == [0.0, 0.0]


def test_wait_file_and_commit_gate_poll_by_script_and_obey_the_cap():
    clock = {"t": 0.0}
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        clock["t"] += s

    now = lambda: clock["t"]  # noqa: E731
    p = HERE + "/tmp/_never_exists_rc"
    assert RUN.wait_file(p, 60.0, 600.0, sleep=sleep, now=now) is False and sleeps and set(sleeps) == {60.0} and clock["t"] >= 600.0
    clock["t"], sleeps[:] = 0.0, []
    seq = iter([2.0, 5.0, 7.9, 8.0, 9.0])
    assert RUN.wait_commit(8.0, 60.0, 3600.0, free=lambda: next(seq), sleep=sleep, now=now) == 8.0 and len(sleeps) == 3       # waits while < 8 GiB, goes at >= 8
    clock["t"], sleeps[:] = 0.0, []
    assert RUN.wait_commit(8.0, 60.0, 300.0, free=lambda: 1.0, sleep=sleep, now=now) is None
    assert RUN.wait_file(HERE + "/priorsplit.py", 60.0, 600.0, sleep=sleep, now=now) is True


def test_run_driver_waits_on_dose_rc_before_anything_else():
    src = open(HERE + "/run_priorsplit.py", encoding="utf-8").read()
    assert src.index("wait_file(a.dose_rc") < src.index("wait_commit(a.gib") < src.index("RL.launch") < src.index("PS.read(")
    assert PS.NR + "/dose/run_dose.rc" == RUN.DOSE_RC


# ------------------------------------------------------------------------------------------------ real banked T6 windows
@pytest.fixture(scope="module")
def real():
    bl = [PS.seed_block("T6", k) for k in (0, 1)]
    for k, b in enumerate(bl):
        b["seed"] = k
    return bl


def test_real_C1_C3_C4_C5_on_the_banked_T6_windows(real):
    c = PS.controls_banked(real)
    assert c["C1"]["pass"], c["C1"]
    assert c["C1"]["beta_plan_statepart4_path"] == pytest.approx(PS.BETA_C1, abs=1e-12)
    assert c["C3_banked_identity"]["pass"], c["C3_banked_identity"]
    assert c["C4_arrays"]["pass"], c["C4_arrays"]
    assert c["C5"]["pass"] and (c["C5"]["n_aged"], c["C5"]["n_excluded"]) == (2542, 34)


def test_real_plan_track_rebuilt_tick_by_tick_equals_the_dumped_cl(real):
    for b in real:
        assert np.abs(b["tr"]["plan"] - b["cl"])[b["valid"]].max() <= PS.TOL["C2"]
        # the prior's track is a different object from the plan's wherever O or the rule moved anything
        assert np.abs(b["tr"]["P"] - b["tr"]["plan"])[b["valid"]].max() > 1.0


def test_real_every_window_has_all_three_ticks_and_the_split_is_exact_per_tick(real):
    for b in real:
        z = b["zt"]
        assert all(len(r) == len(b["cl"]) for r in b["tr"]["rows"])
        # P is the prior part of tau: tau - P is O's residual on the knots and the rule's change is plan - tau
        assert np.abs((z["plan"] - z["P"]) - ((z["tau"] - z["P"]) + (z["plan"] - z["tau"]))).max() <= 1e-9


def test_real_mutant_prior_read_from_the_plan_array_goes_red(real):
    """beta_prior from the plan array reads G = 0.0 SILENTLY; the suite must flag it through C3 (identity) and C4 (zero control)"""
    mut = []
    for b in real:
        m = dict(b)
        m["tr"] = dict(b["tr"], P=b["tr"]["plan"])                 # the mutant: the 'prior' is the plan track
        m["a_prior"] = b["a_plan"]
        mut.append(m)
    r = PS.beta_block(mut, keys=("a_plan", "a_prior"))
    assert r["G"]["value"] == 0.0                                   # what the mutant would have reported if nothing checked it
    c = PS.controls_banked(mut)
    assert not c["C3_banked_identity"]["pass"], "C3 did not flag the mutant"
    assert c["C3_banked_identity"]["max_abs_plan_minus_prior_minus_res_m"] > 1.0
    mut2 = []
    for b in real:                                                  # the mutant, as the C4 zero control sees it: a prior that is not the track of P
        m = dict(b)
        m["a_prior"] = b["a_plan"]
        mut2.append(m)
    assert not PS.controls_banked(mut2)["C4_arrays"]["pass"], "C4 did not flag the mutant"


def test_real_G_is_a_difference_of_two_betas_and_per_seed_agrees(real):
    r = PS.beta_block(real)
    ps = PS.per_seed(real)
    assert r["G"]["value"] == pytest.approx(r["beta_prior"]["value"] - r["beta_plan"]["value"], abs=1e-15)
    assert all(abs(s["G"] - (s["beta_prior"] - s["beta_plan"])) < 1e-15 for s in ps)
    assert r["n_points"] == 20 * 2508


# ------------------------------------------------------------------------------------------------ the real checkpoint: the prior split is REACHABLE (a re-roll with the read-only hook, 64 windows)
def test_dev_rerun_record_C2_C3_C4_pass_on_the_real_checkpoint():
    rec = json.load(open(HERE + "/DEV_RERUN_CHECK.json", encoding="utf-8"))
    assert rec["ckpt_sha256"] == PS.verify_inputs()["ckpt_sha256"][0]
    assert rec["n_windows_compared"] >= 60
    for c in ("C2", "C3_recomputed", "C4_recomputed"):
        assert rec["controls"][c]["pass"], rec["controls"][c]
    s = rec["per_seed"]["T6_s0"]
    assert s["max_abs_C2_tick_plan_m"] <= PS.TOL["C2"] and s["max_abs_C4_zero_plan_minus_prior_m"] <= PS.TOL["C4"]
    # the recomputed prior (model.prior on the tick's own p10f, base) is the dumped P, and O's residual is non-zero (so 'prior == plan' is not a property of this checkpoint)
    assert s["max_abs_prior_recomputed_vs_dumped_m"] <= PS.TOL["C2"] and rec["mean_abs_O_residual_at_knot_30_m"] > 0.5


def test_live_recheck_of_the_dev_rerun_when_its_folder_is_still_there(real):
    d = HERE + "/tmp/dev_roll64"
    if not os.path.isdir(d):
        pytest.skip("scratch already deleted; DEV_RERUN_CHECK.json carries the result (previous test)")
    rc = PS.rerun_controls(real, {0: d})
    assert rc["C2"]["pass"] and rc["C3_recomputed"]["pass"] and rc["C4_recomputed"]["pass"]


def test_zero_forced_plan_is_not_the_banked_plan_so_C4_is_not_vacuous():
    """the zero control reads a plan that differs from the real one: O's residual is not ~0 on the dev rerun"""
    d = HERE + "/tmp/dev_roll64/ps_extra.npz"
    if not os.path.isfile(d):
        pytest.skip("scratch already deleted")
    ex = np.load(d)
    assert np.abs(ex["res_O30"][:, 29]).mean() > 0.5
    assert np.abs(ex["tau_zero"] - ex["P_direct"]).max() == 0.0


def test_delete_scratch_refuses_any_other_path():
    with pytest.raises(AssertionError):
        RUN.delete_scratch("F:/TanitAD-scratch/rollhist/deepbank/next_recov")
