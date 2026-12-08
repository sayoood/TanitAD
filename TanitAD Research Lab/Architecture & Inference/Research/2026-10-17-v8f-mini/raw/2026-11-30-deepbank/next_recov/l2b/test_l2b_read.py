"""test_l2b_read.py -- CPU tests of the PREREG_L2_B (+AM1) read (synthetic data, plus C1's comparator, C4 and the block equality on T6's real banked data).  Run the WHOLE file:
  python -I -m pytest -q -p no:cacheprovider --basetemp F:/TanitAD-scratch/rollhist/deepbank/next_recov/l2b/pt_tmp/bt test_l2b_read.py        (TMP / TEMP on F:)"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import l2b_read as R  # noqa: E402
import l2b_roll as RL  # noqa: E402
import run_l2b_read as RUN  # noqa: E402

LOW = 6.0
BANKED_S0 = R.BANKED_T1 + "/I10T6_RR50E1P30_s0/dump_I10T6_RR50E1P30_s0_m10_causal_heads"
BANKED_S1 = R.BANKED_T1 + "/I10T6_RR50E1P30_s1/dump_I10T6_RR50E1P30_s1_m10_causal_heads"


def need_mem():
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("l", ctypes.c_ulong), ("ml", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "ae")]
    import time
    t0 = time.time()
    while True:                                                    # the machine is shared: wait up to 20 min for commit, then FAIL (never a silent skip)
        m = MS()
        m.l = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        free = m.apf / 2**30
        if free >= LOW or time.time() - t0 > 1200:
            break
        time.sleep(20)
    assert free >= LOW, f"free commit {free:.1f} GiB < {LOW}: not run (wait, rerun)"


def D(d, lo, hi, per):
    return {"D": d, "ci95": [lo, hi], "per_seed_D": per}


# ------------------------------------------------------------------ names, D, S
def test_names_every_name_reachable_and_boundaries():
    n = R.name_of
    assert n(D(-1.5, -2.0, -1.2, [-1.4, -1.6]), True) == "B-LOWERS"
    assert n(D(-0.2, -0.5, 0.3, [-0.1, -0.3]), True) == "B-NO-EFFECT"
    assert n(D(1.6, 1.2, 2.0, [1.5, 1.7]), True) == "B-RAISES"
    assert n(D(-0.8, -1.6, 0.1, [-0.8, -0.8]), True) == "UNRESOLVED"
    assert n(D(-1.5, -2.0, -1.2, [-1.4, -1.6]), False) == "BLOCKED"
    assert n(D(-1.5, -2.0, -1.0, [-1.4, -1.6]), True) == "UNRESOLVED"            # upper CI exactly -1.0 is not below
    assert n(D(-1.5, -2.0, -1.0001, [-1.4, -1.6]), True) == "B-LOWERS"
    assert n(D(-0.2, -2.0, -1.2, [-0.1, -0.3]), True) == "UNRESOLVED"             # D must be below -F
    assert n(D(-0.248, -2.0, -1.2, [-0.1, -0.3]), True) == "UNRESOLVED"           # exactly -F is not below -F
    assert n(D(-0.2481, -2.0, -1.2, [-0.1, -0.3]), True) == "B-LOWERS"
    assert n(D(-1.5, -2.0, -1.2, [-3.0, 0.0]), True) == "UNRESOLVED"              # both seeds below 0
    assert n(D(-1.5, -2.0, -1.2, [-3.0, 0.1]), True) == "UNRESOLVED"
    assert n(D(1.6, 1.0, 2.0, [1.5, 1.7]), True) == "UNRESOLVED"                  # lower CI exactly +1.0 is not above
    assert n(D(0.0, -1.0, 0.5, [0.0, 0.0]), True) == "UNRESOLVED"
    assert n(D(0.0, -0.5, 1.0, [0.0, 0.0]), True) == "UNRESOLVED"
    assert n(D(0.0, -0.9999, 0.9999, [0.0, 0.0]), True) == "B-NO-EFFECT"


def synth_blocks(n_ep=30, per_ep=6, seed=3):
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
    bl = synth_blocks()
    t6, lb = with_arm(bl, 0.0, 1), with_arm(bl, -1.5, 2)
    d = R.delta(lb, t6, "ex_a")
    assert abs(d["D"] - (-1.5)) < 0.05 and d["ci95"][1] < -1.0 and all(x < 0 for x in d["per_seed_D"])
    assert R.name_of(d, True) == "B-LOWERS"
    d0 = R.delta(t6, t6, "ex_a")
    assert d0["D"] == 0.0 and d0["ci95"] == [0.0, 0.0]


def test_D_sign_mutant_goes_red():
    bl = synth_blocks()
    t6, lb = with_arm(bl, 0.0, 1), with_arm(bl, -1.5, 2)
    assert R.name_of(R.delta(lb, t6, "ex_a"), True) == "B-LOWERS"
    assert R.name_of(R.delta(t6, lb, "ex_a"), True) == "B-RAISES"               # the mutated sign reads the opposite name


def test_paired_uses_window_keys_and_validity():
    bl = synth_blocks()
    t6, lb = with_arm(bl, 0.0, 1), with_arm(bl, -1.0, 2)
    lb[0]["valid"][:5] = False
    d, g, per, ns = R.paired(lb, t6, "ex_a")
    assert ns[0] == len(bl[0]["keys"]) - 5 and ns[1] == len(bl[1]["keys"])


def planted_pair(shift_b, shift_x, n_ep=40, per_ep=8, seed=7):
    """paired window differences of the primary (mean shift_b) and a blind read (mean shift_x) on the same episodes"""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_ep), per_ep)
    common = rng.normal(0, 0.1, len(g))
    return shift_b + common + rng.normal(0, 0.05, len(g)), g, shift_x + common + rng.normal(0, 0.05, len(g)), g.copy()


def test_S_X_on_planted_data_and_shared_draws():
    dB, gB, dX, gX = planted_pair(-2.0, -1.0)
    s = R.s_stat(dB, gB, dX, gX)
    assert abs(s["S"] - 0.5) < 0.03 and s["ci95"][0] < s["S"] < s["ci95"][1] and s["ci95"][0] > 0.4
    s1 = R.s_stat(dB, gB, np.zeros_like(dX), gX)                              # a blind read that removes the whole effect: S = 1
    assert abs(s1["S"] - 1.0) < 1e-12 and s1["ci95"][0] > 0.9
    s0 = R.s_stat(dB, gB, dB.copy(), gB)                                      # the same data: S = 0 EXACTLY, interval [0, 0] (paired by resample index)
    assert s0["S"] == 0.0 and s0["ci95"] == [0.0, 0.0]
    sn = R.s_stat(dB, gB, 1.5 * dB, gB)                                       # a blind read with MORE effect: S negative
    assert abs(sn["S"] - (-0.5)) < 1e-9
    # the shared-draw interval of D_B equals statepart.boot_mean's when the episode universe is the same
    assert np.allclose(s["D_B_ci_same_draws"], R.SP.boot_mean(dB, gB))
    assert np.allclose(s["D_X_ci_same_draws"], R.SP.boot_mean(dX, gX))
    # unstable resamples are counted, not hidden
    z = R.s_stat(np.array([1.0, -1.0, 1.0, -1.0]), np.array([0, 0, 1, 1]), np.array([1.0, 1.0, 1.0, 1.0]), np.array([0, 0, 1, 1]))
    assert np.isnan(z["S"]) and z["n_unstable"] >= 0


def test_S_sign_mutant_is_caught():
    dB, gB, dX, gX = planted_pair(-2.0, -1.0)
    good = R.s_stat(dB, gB, dX, gX)["S"]
    mut = 1.0 + dX.mean() / dB.mean()                                         # the sign-mutated formula
    assert abs(good - 0.5) < 0.03 and abs(mut - 0.5) > 0.5


def test_wording_rule_am1():
    cam = lambda lo: {"S": 0.7, "ci95": [lo, 0.9]}
    off = lambda lo: {"S": 0.7, "ci95": [lo, 0.9]}
    w = R.wording("B-LOWERS", cam(0.6), off(0.2), D(-1.0, -1.5, -0.8, [-1, -1]))
    assert any("TRAINED with the logged (future-derived) band and route" in x for x in w)
    assert any(x.startswith("camera-carried") for x in w) and not any("needs the band channel" in x for x in w)
    w = R.wording("B-LOWERS", cam(0.5), off(0.6), None)                       # lower CI exactly 0.5 is NOT above 0.5; band lower 0.6 is
    assert any("NOT reported as camera-carried" in x for x in w) and any("needs the band channel (causal at evaluation)" in x for x in w)
    w = R.wording("B-LOWERS", None, None, None)
    assert any("BLOCKED" in x and "NOT reported as camera-carried" in x for x in w)
    w = R.wording("B-LOWERS", cam(0.1), off(0.1), D(-1.0, -1.5, -0.8, [-1, -1]))
    assert any("a separated gain remains with the band zeroed" in x for x in w)
    w = R.wording("B-LOWERS", cam(0.1), off(0.1), D(-0.3, -1.5, 0.8, [-1, 1]))
    assert any("no separated gain remains" in x for x in w)
    for nm in ("B-NO-EFFECT", "B-RAISES", "UNRESOLVED", "BLOCKED"):
        assert R.wording(nm, cam(0.9), off(0.9), None) == ["no wording rule applies: the name is not B-LOWERS"]


def test_meaning_table_is_the_prereg_table():
    txt = open(R.NR + "/l2/PREREG_L2_B.md", encoding="utf-8").read()
    for k, v in R.MEANING.items():
        assert f"| {k} | {v} |" in txt, k
    assert R.STATED_GUESS.startswith("D_B between -0.5 and -2.5 m, S_band above S_cam")


def test_prereg_pins():
    assert R.prereg_pins()["pass"] is True
    p = R.prereg_pins({R.NR + "/l2/PREREG_L2_B.md": "0" * 64})
    assert p["pass"] is False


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
    a6, ab = synth_route((0.9, 0.05, 0.10, 0.3), seed=5), synth_route((0.4, 0.05, 0.60, 0.3), seed=6)
    r = R.route_read({"T6": a6, "L2B": ab}, ["v_own", "v_cam", "v_scene"], B=300)
    for lab, want in (("T6", (0.9, 0.05, 0.10, 0.3)), ("L2B", (0.4, 0.05, 0.60, 0.3))):
        for c, w in zip(("v_own", "v_cam", "v_scene", "intercept"), want):
            assert abs(r[lab]["coef"][c]["b"] - w) < 0.03, (lab, c)
    df = r["difference_L2B_minus_T6"]
    assert abs(df["v_own"]["b"] - (-0.5)) < 0.05 and abs(df["v_scene"]["b"] - 0.5) < 0.05


def test_plan_speed_knots_10_to_29():
    tr = np.zeros((1, 30, 2))
    tr[0, :, 0] = np.cumsum(np.where(np.arange(30) >= 10, 2.0, 100.0)) * 0.2
    assert abs(R.plan_speed(tr)[0] - 2.0) < 1e-9


# ------------------------------------------------------------------ the argv rule
def test_argv_rule_green_on_every_rollout():
    res = RL.verify()
    assert len(res) == 13 and all(v["PASS"] for v in res.values()), {k: v["violations"] for k, v in res.items() if not v["PASS"]}
    cam = RL.blind_argv("L2B", "cam", 0)
    ref = RL.reference_primary("L2B", 0)
    ch = [(ref[i - 1], ref[i], cam[i]) for i in range(len(ref)) if ref[i] != cam[i]]
    assert ("--scene", "logged", "frozen") in ch and not [c for c in ch if c[0] == "--limit"]
    off = RL.blind_argv("T6", "off", 1)
    assert ("--limit", "causal", "off") in [(RL.reference_primary("T6", 1)[i - 1], RL.reference_primary("T6", 1)[i], off[i]) for i in range(len(off)) if RL.reference_primary("T6", 1)[i] != off[i]]


def test_argv_rule_mutants_are_refused():
    ok = RL.primary_argv("L2B_s0", "aged")
    assert RL.diff_primary("L2B_s0", "aged", ok)["PASS"] is True
    mut = list(ok)
    mut[mut.index("--kappa-max") + 1] = "0.3"
    assert RL.diff_primary("L2B_s0", "aged", mut)["PASS"] is False
    assert RL.diff_primary("L2B_s0", "aged", ok + ["--along-head", "on"])["PASS"] is False          # an extra flag
    assert RL.diff_primary("L2B_s0", "aged", ok[:-1])["PASS"] is False                                # a dropped token
    mut = list(ok)
    mut[mut.index("--tree") + 1] = "F:/TanitAD-scratch/rollhist/read/tree"                            # the old read tree is not the L2B tree
    assert RL.diff_primary("L2B_s0", "aged", mut)["PASS"] is False
    mut = list(ok)
    mut[mut.index("--scene") + 1] = "frozen"                                                          # a mode flag on a PRIMARY rollout
    assert RL.diff_primary("L2B_s0", "aged", mut)["PASS"] is False
    mut = list(ok)
    mut[mut.index("--replan-steps") + 1] = "5"
    assert RL.diff_primary("L2B_s0", "aged", mut)["PASS"] is False
    # blind: green control, then two flags changed, the wrong mode, an unchanged mode flag
    cam = RL.blind_argv("L2B", "cam", 0)
    assert RL.diff_blind("L2B", "cam", 0, cam)["PASS"] is True
    two = list(cam)
    two[two.index("--limit") + 1] = "off"
    assert RL.diff_blind("L2B", "cam", 0, two)["PASS"] is False                                       # the blind argv with TWO flags changed
    wrong = list(cam)
    wrong[wrong.index("--scene") + 1] = "logged"
    assert RL.diff_blind("L2B", "cam", 0, wrong)["PASS"] is False
    off = RL.blind_argv("L2B", "off", 1)
    assert RL.diff_blind("L2B", "off", 1, off)["PASS"] is True
    swapped = list(off)
    swapped[swapped.index("--limit") + 1] = "causal_all"
    assert RL.diff_blind("L2B", "off", 1, swapped)["PASS"] is False
    third = list(off)
    third[third.index("--nav") + 1] = "logged"
    assert RL.diff_blind("L2B", "off", 1, third)["PASS"] is False
    # C1: the tail is exactly --max-windows 64
    c1 = RL.c1_argv()
    assert RL.diff_c1(c1)["PASS"] is True and c1[-2:] == ["--max-windows", "64"]
    assert RL.diff_c1(c1[:-2] + ["--max-windows", "65"])["PASS"] is False
    assert RL.diff_c1(c1[:-2])["PASS"] is False


def test_blind_argv_modes_exist_in_the_pinned_tool():
    src = open(R.READ_TREE + "/stack/scripts/v8f_t1_eval.py", encoding="utf-8").read()
    assert 'SCENE_MODES = ("logged", "frozen")' in src and '"off"' in src.split("LIMIT_MODES =")[1].split("\n")[0]


# ------------------------------------------------------------------ C1 comparator on T6's real banked dump
def _subset_dump(src_dir, dst, n=64, seed=None):
    files = sorted(os.listdir(src_dir))
    allw = []
    for f in files:
        if f.startswith("ep") and f.endswith(".npz"):
            z = np.load(f"{src_dir}/{f}")
            allw += [(f, i) for i in range(len(z["ws"]))]
    pick = [allw[i] for i in np.linspace(0, len(allw) - 1, n).round().astype(int)]
    os.makedirs(dst, exist_ok=True)
    by = {}
    for f, i in pick:
        by.setdefault(f, []).append(i)
    for f, idx in by.items():
        z = np.load(f"{src_dir}/{f}")
        np.savez(f"{dst}/{f}", **{k: z[k][idx] for k in z.files})
    return len(pick)


def test_c1_comparator_on_real_banked_dump(tmp_path):
    need_mem()
    cand = str(tmp_path / "cand")
    assert _subset_dump(BANKED_S0, cand) == 64
    r = R.c1_compare(cand, BANKED_S0, 64)
    assert r["pass"] is True and r["n_windows_exactly_equal"] == 64 and all(v["equal"] for v in r["arrays"].values()), r
    json.dump(r, open(HERE + "/C1_comparator_on_banked_T6_s0.json", "w"), indent=1)
    # the same-breath mutants
    z = dict(np.load(cand + "/" + sorted(os.listdir(cand))[0]))
    z["cl"] = z["cl"].copy()
    z["cl"][0, 3, 0] += 1e-9
    mut = str(tmp_path / "mut")
    os.makedirs(mut)
    for f in os.listdir(cand):
        os.replace(f"{cand}/{f}", f"{mut}/{f}") if False else None
    import shutil
    shutil.copytree(cand, mut, dirs_exist_ok=True)
    np.savez(mut + "/" + sorted(os.listdir(cand))[0], **z)
    m = R.c1_compare(mut, BANKED_S0, 64)
    assert m["pass"] is True and m["arrays"]["cl"]["exactly_equal"] is False and m["arrays"]["cl"]["max_abs_diff"] > 0 and m["n_windows_exactly_equal"] == 63    # AM2: float noise passes
    z2 = dict(z)
    z2["cl"] = z2["cl"].copy()
    z2["cl"][0, 3, 0] += 0.01
    m3 = str(tmp_path / "mut3")
    shutil.copytree(cand, m3)
    np.savez(m3 + "/" + sorted(os.listdir(cand))[0], **z2)
    r3 = R.c1_compare(m3, BANKED_S0, 64)
    assert r3["pass"] is False and r3["arrays"]["cl"]["equal"] is False                 # AM2: 1 cm is not noise
    z4 = dict(np.load(cand + "/" + sorted(os.listdir(cand))[0]))
    z4["eid"] = z4["eid"].copy() + 1
    m4 = str(tmp_path / "mut4")
    shutil.copytree(cand, m4)
    np.savez(m4 + "/" + sorted(os.listdir(cand))[0], **z4)
    assert R.c1_compare(m4, BANKED_S0, 64)["pass"] is False                         # AM2: eid exact
    assert R.c1_compare(cand, BANKED_S0, 65)["pass"] is False                      # the wrong window count
    assert R.c1_compare(cand, BANKED_S1, 64)["pass"] is False                      # another checkpoint's dump (T6_s1) is not T6_s0's
    assert R.c1_compare(str(tmp_path / "absent"), BANKED_S0, 64)["pass"] is False
    nan = dict(z)
    nan["g"] = nan["g"].copy()
    nan["g"][0, 0, 0] = np.nan
    n2 = str(tmp_path / "nan")
    shutil.copytree(cand, n2)
    np.savez(n2 + "/" + sorted(os.listdir(cand))[0], **nan)
    assert R.c1_compare(n2, BANKED_S0, 64)["pass"] is False


def test_c4_and_block_equality_on_t6_real_data():
    need_mem()
    c4 = R.c4_keys("T6", "T6", blind=False)
    assert c4["pass"] is True and all(v["n_arm"] == v["n_T6"] for v in c4["primary"].values())
    for k in (0, 1):
        a, b = R.seed_block_x("T6", "T6", k), R.S2.seed_block2("T6", k)
        for key in ("ra", "rc", "fa", "fc", "valid", "pair", "dv", "group", "S_eucl"):
            assert np.array_equal(a[key], b[key], equal_nan=True), key
    blk = [R.blk("T6", k) for k in (0, 1)]
    d0 = R.delta(blk, blk, "ex_a")
    assert d0["D"] == 0.0 and d0["ci95"] == [0.0, 0.0]
    assert R.c4_share(blk)["n_aged"] == R.N_AGED


def test_c4_keys_failure_cases(monkeypatch):
    ks = {("L2B", "aged", 0): {(1, 2), (3, 4)}, ("T6", "aged", 0): {(1, 2), (3, 4)}}
    monkeypatch.setattr(R, "window_keys", lambda kind, age, k: ks.get((kind, age, k), {(1, 2), (3, 4)}))
    assert R.c4_keys("L2B", "T6", blind=False)["pass"] is True
    ks[("L2B", "fresh", 1)] = {(1, 2)}
    c = R.c4_keys("L2B", "T6", blind=False)
    assert c["pass"] is False and c["primary"]["fresh_s1"]["n_only_T6"] == 1
    ks.pop(("L2B", "fresh", 1))
    ks[("L2B", "aged", 0)] = {(1, 2), (3, 4), (9, 9)}
    assert R.c4_keys("L2B", "T6", blind=False)["pass"] is False


def test_replay_fidelity_function(tmp_path):
    rng = np.random.default_rng(0)
    ci, t0 = np.arange(50), np.arange(50) * 3
    d = rng.uniform(0, 3, 50)
    os.makedirs(tmp_path / "ticks")
    np.savez(tmp_path / "ticks" / "preroll_offsets_x.npz", kind=np.array(["model"] * 50), ci=ci, t0=t0, dpos=d)
    np.savez(tmp_path / "rec.npz", ci=ci, t0=t0, dpos=d + 1e-4)
    assert R.replay_fidelity(str(tmp_path), str(tmp_path / "rec.npz"))["pass"] is True
    np.savez(tmp_path / "rec2.npz", ci=ci, t0=t0, dpos=rng.uniform(0, 3, 50))
    assert R.replay_fidelity(str(tmp_path), str(tmp_path / "rec2.npz"))["pass"] is False


# ------------------------------------------------------------------ C2
GOOD_PROBE = {"pass": True, "identity_max_abs": 0.0, "bias_x_err": 2e-6, "bias_x_at_6s": 6.0, "loss_grad_last_layer": 0.31, "control_y_head_grad": 0.0, "control_prior_grad": 0.0}


def test_c2_probe_numbers_recomputed():
    ok = R.c2_probe({"along_head_probe": dict(GOOD_PROBE), "levers": {"along_head": "on"}})
    assert ok["pass"] is True
    bad = lambda **kw: R.c2_probe({"along_head_probe": dict(GOOD_PROBE, **kw)})["pass"]
    assert bad(identity_max_abs=1e-12) is False
    assert bad(bias_x_err=1.01e-4) is False and bad(bias_x_err=1e-4) is True
    assert bad(loss_grad_last_layer=0.0) is False
    assert bad(control_y_head_grad=1e-9) is False
    assert bad(control_prior_grad=1e-9) is False
    assert bad(identity_max_abs=False) is False and bad(identity_max_abs=None) is False and bad(bias_x_err=float("nan")) is False
    assert bad(**{"pass": False}) is True                                         # the record's own pass is NOT used: numbers decide
    liar = R.c2_probe({"along_head_probe": dict(GOOD_PROBE, identity_max_abs=0.5, **{"pass": True})})
    assert liar["pass"] is False and liar["record_own_pass_field_NOT_USED"] is True
    assert R.c2_probe({})["pass"] is False and R.c2_probe(None)["pass"] is False


def test_c2_on_a_real_selfcheck_without_the_probe_fails():
    sc = json.load(open("C:/Users/Admin/lever3/runs/T6_s0/train/selfcheck.json", encoding="utf-8"))
    assert R.c2_probe(sc)["pass"] is False


def test_c2_check_paths(tmp_path):
    for a in ("L2B_s0", "L2B_s1"):
        (tmp_path / a / "gpu_smoke" / "x").mkdir(parents=True)
        (tmp_path / a / "gpu_smoke" / "x" / "selfcheck.json").write_text(json.dumps({"along_head_probe": GOOD_PROBE}))
    assert R.c2_check(str(tmp_path))["pass"] is True
    (tmp_path / "L2B_s1" / "gpu_smoke" / "x" / "selfcheck.json").write_text(json.dumps({"along_head_probe": dict(GOOD_PROBE, control_prior_grad=0.1)}))
    assert R.c2_check(str(tmp_path))["pass"] is False
    assert R.c2_check(str(tmp_path / "absent"))["pass"] is False


# ------------------------------------------------------------------ C3 on synthetic checkpoints built from read_tree_l2b's model
def make_ckpt(path, head="on", zero_last=False, drop_state=None, step=True):
    import dataclasses
    import torch
    for p_ in (R.READ_TREE + "/stack", R.READ_TREE + "/taniteval"):
        if p_ not in sys.path:
            sys.path.insert(0, p_)
    from tanitad.models import v8f_mini as M
    cfg = M.V8FMiniConfig(d=32, ff=64, heads=4, n_q=2, depth_s=1, depth_t=1, depth_o=1, nb=6, along_head=head)
    torch.manual_seed(0)
    model = M.V8FMini(cfg, M.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * M.K30)))
    named = list(model.named_parameters())
    decay = [p for n, p in named if p.requires_grad and p.ndim >= 2]
    nodecay = [p for n, p in named if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": nodecay, "weight_decay": 0.0}], lr=1e-3)
    if step:
        for p in model.parameters():
            p.grad = torch.ones_like(p) * 0.01
        opt.step()
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    if head == "on" and not zero_last:
        pass
    if head == "on" and zero_last:
        sd["along_head.2.weight"] = torch.zeros_like(sd["along_head.2.weight"])
    elif head == "on":
        sd["along_head.2.weight"] = sd["along_head.2.weight"] + 0.01
    ost = opt.state_dict()
    if drop_state:
        names = [n for n, p in named if p.requires_grad and p.ndim >= 2] + [n for n, p in named if p.requires_grad and p.ndim < 2]
        ost["state"].pop(names.index(drop_state))
    torch.save({"model": sd, "opt": ost, "cfg": dataclasses.asdict(cfg), "step": 3000}, path)


def test_c3_green_and_failing_cases(tmp_path):
    need_mem()
    p = str(tmp_path / "g.pt")
    make_ckpt(p)
    # the strict load of the synthetic checkpoint: the modified last weight is a value change only
    r = R.c3_ckpt(p)
    assert r["pass"] is True and set(r["head_params"]) == {"along_head.0.weight", "along_head.0.bias", "along_head.2.weight", "along_head.2.bias"} and r["map_verified"] is True, r
    z = str(tmp_path / "z.pt")
    make_ckpt(z, zero_last=True)
    rz = R.c3_ckpt(z)
    assert rz["pass"] is False and any("all zero" in x for x in rz["problems"])
    for dropped in ("along_head.0.bias", "along_head.2.weight"):
        d = str(tmp_path / f"d_{dropped}.pt")
        make_ckpt(d, drop_state=dropped)
        rd = R.c3_ckpt(d)
        assert rd["pass"] is False and rd["head_params_without_state"] == [dropped], rd
    n = str(tmp_path / "n.pt")
    make_ckpt(n, step=False)                                                       # nothing stepped: no optimiser state at all
    assert R.c3_ckpt(n)["pass"] is False
    off = str(tmp_path / "off.pt")
    make_ckpt(off, head="off")
    ro = R.c3_ckpt(off)
    assert ro["pass"] is False and any("no trainable along_head." in x for x in ro["problems"])
    assert R.c3_check(str(tmp_path / "absent"))["pass"] is False


def test_c3_map_check_on_t6_real_checkpoint():
    """the index -> name map is verified on a REAL trainer checkpoint (T6_s0): another prefix stands in for the head, and the map must verify (group sizes, state shapes)"""
    need_mem()
    r = R.c3_ckpt("C:/Users/Admin/lever3/runs/T6_s0/train/ckpt_last.pt", prefix="head_o.", weight_key="head_o.2.weight")
    json.dump(r, open(HERE + "/C3_map_check_T6_s0.json", "w"), indent=1)
    assert r["map_verified"] is True and r["strict_load_ok"] is True and r["head_params"] and not r["head_params_without_state"], r


# ------------------------------------------------------------------ fresh guard
def _cell(D_, lo, hi, per, F, verdict, straddle=None):
    return {"D": D_, "interval": [lo, hi], "per_seed": per, "F": F, "verdict": verdict, "straddle_sign_verdict": straddle}


def _beside(cells, strat_family="NOT-SEPARATED", strat_cells=None):
    return {"frozen_decide": {R.FRESH_PAIR: {"cells": cells, "families": {"LONGITUDINAL": "NOT-SEPARATED"}}},
            "aged_engine": {"fresh_strategic_families": {R.FRESH_PAIR: strat_family}, "fresh_strategic_cells": {R.FRESH_PAIR: strat_cells}}}


def test_fresh_guard_lists_every_separated_worse_cell_with_value_and_interval():
    ok = _cell(0.0, -0.1, 0.1, [0.0, 0.0], 0.05, "NOT-SEPARATED")
    g0 = R.fresh_guard(_beside({"LONGITUDINAL:speed_mae_mps": ok}))
    assert g0["status"] == "NONE-SEPARATED-WORSE" and g0["worse_cells"] == []
    w1, w2 = _cell(0.30, 0.10, 0.50, [0.2, 0.4], 0.05, "WORSE"), _cell(0.9, 0.5, 1.3, [0.8, 1.0], 0.2, "WORSE")
    g = R.fresh_guard(_beside({"LONGITUDINAL:speed_mae_mps": ok, "LATERAL:heading_mae_deg": w1, "TACTICAL:ade_tac_m": w2, "HEADWAY:U": _cell(-0.3, -0.5, -0.1, [-0.2, -0.4], 0.05, "BETTER")}))
    assert g["status"] == "WORSE-CELLS-LISTED" and [c["cell"] for c in g["worse_cells"]] == ["LATERAL:heading_mae_deg", "TACTICAL:ade_tac_m"]
    assert g["worse_cells"][0]["D"] == 0.30 and g["worse_cells"][0]["interval"] == [0.10, 0.50] and g["n_cells_read"] == 4
    st = _cell(0.02, 0.01, 0.03, [0.02, 0.02], 0.05, "NOT-SEPARATED", straddle="WORSE")
    g = R.fresh_guard(_beside({"LONGITUDINAL:along_mae_m": st}))
    assert g["worse_cells"] == [] and [c["cell"] for c in g["straddle_or_uncomputable_listed_apart"]] == ["LONGITUDINAL:along_mae_m"]
    g = R.fresh_guard(_beside({"HEADWAY:U": {"verdict": "NOT-COMPUTABLE", "why": "cell missing"}}))
    assert g["straddle_or_uncomputable_listed_apart"] and "NOT-COMPUTABLE" in g["straddle_or_uncomputable_listed_apart"][0]["note"]


def test_fresh_guard_strategic_cells_and_missing_engine():
    sc = [{"arc_m": 30, "verdict": "WORSE", "D": 2.0, "interval": [1.0, 3.0], "per_seed": [2.0, 2.0], "F": 0.5}, {"arc_m": 50, "verdict": "NOT-SEPARATED", "D": 0.1, "interval": [-1, 1], "per_seed": [0, 0.2], "F": 0.5}]
    g = R.fresh_guard(_beside({}, strat_family="MIXED", strat_cells=sc))
    assert [c["cell"] for c in g["worse_cells"]] == ["STRATEGIC:pos_30m"] and g["worse_cells"][0]["interval"] == [1.0, 3.0]
    g = R.fresh_guard(_beside({}, strat_family="WORSE", strat_cells=None))
    assert g["status"] == "WORSE-CELLS-LISTED" and "family only" in g["worse_cells"][0]["cell"]
    assert R.fresh_guard(_beside({}, strat_family=None, strat_cells=None))["status"] == "NOT-COMPUTABLE-PART"
    for bad in (None, {}, {"frozen_decide": {"error": "x"}}):
        assert R.fresh_guard(bad)["status"] == "NOT-COMPUTABLE"


def test_fresh_guard_on_the_banked_dose_beside_reads_none_worse():
    b = json.load(open(R.NR + "/dose/BESIDE_FAMILIES.json", encoding="utf-8"))
    if "fresh:T9_minus_T6" not in (b.get("frozen_decide") or {}):
        pytest.skip("the dose BESIDE_FAMILIES.json has no fresh pair")
    fd = {R.FRESH_PAIR: b["frozen_decide"]["fresh:T9_minus_T6"]}
    ae = {"fresh_strategic_families": {R.FRESH_PAIR: (b["aged_engine"].get("fresh_strategic_families") or {}).get("fresh:T9_minus_T6")}}
    g = R.fresh_guard({"frozen_decide": fd, "aged_engine": ae})
    assert g["n_cells_read"] >= 6 and g["status"] in ("NONE-SEPARATED-WORSE", "WORSE-CELLS-LISTED", "NOT-COMPUTABLE-PART"), g
    cell = fd[R.FRESH_PAIR]["cells"]["LATERAL:yaw_rate_mae_degps"]
    fd[R.FRESH_PAIR]["cells"]["LATERAL:yaw_rate_mae_degps"] = dict(cell, verdict="WORSE")
    g = R.fresh_guard({"frozen_decide": fd, "aged_engine": ae})
    assert "LATERAL:yaw_rate_mae_degps" in [c["cell"] for c in g["worse_cells"]]


# ------------------------------------------------------------------ the read tree, the engine port, the driver
def test_read_tree_record():
    rec = json.load(open(HERE + "/READ_TREE_L2B.json", encoding="utf-8"))
    assert rec["pass"] is True and rec["files_that_differ"] == ["stack/tanitad/models/v8f_mini.py"] and not rec["only_in_src"] and not rec["only_in_dst"]
    s = rec["v8f_mini_sha256"]
    assert s["read_tree"] == s["tree_recov"] and s["read_tree_l2b"] == s["tree_l2b"] and s["read_tree"] != s["tree_l2b"]
    import hashlib
    h = hashlib.sha256(open(R.READ_TREE + "/stack/tanitad/models/v8f_mini.py", "rb").read()).hexdigest()
    assert h == s["tree_l2b"]
    assert hashlib.sha256(open(R.READ_TREE + "/stack/scripts/v8f_t1_eval.py", "rb").read()).hexdigest() == "61e140edb9da01acbbba4eef81e74bbb68b57e2ff31842e05958759446d97397"


def test_engine_is_the_dose_engine_with_the_arm_renamed():
    a = open(HERE + "/../dose/dose_engine.py", encoding="utf-8").read().replace("T9", "L2B").replace("dose_engine.py", "l2b_engine.py").replace("dose/out/t1", "l2b/out/t1")
    b = open(HERE + "/l2b_engine.py", encoding="utf-8").read()
    assert a == b


def test_driver_refuses_to_roll_l2b_without_both_arm_done(tmp_path):
    runs, out_root = tmp_path / "runs", tmp_path / "out"
    for a in ("L2B_s0", "L2B_s1"):
        (runs / a / "train").mkdir(parents=True)
    (runs / "L2B_s0" / "ARM_DONE").write_text("x")
    (runs / "L2B_s0" / "train" / "ckpt_last.pt").write_text("x")             # s1 has neither
    (tmp_path / "C1FULL_L2B.json").write_text(json.dumps({"pass": True}))
    for k in (0, 1):
        for mode in ("cam", "off"):
            d = out_root / f"I10T6{mode}_RR50E1P30_s{k}"
            d.mkdir(parents=True)
            (d / "T1_DONE").write_text("ok\n")
    args = ["--runs", str(runs), "--wait-arm-s", "1", "--wait-mem-s", "5", "--poll-s", "0.2", "--rec-dir", str(tmp_path), "--out-root", str(out_root)]
    rc = RUN.main(args)
    assert rc == 1
    assert "STOP_WAITED_OUT_ARMS" in (tmp_path / "L2B.done").read_text() and "L2B_s1/ARM_DONE" in (tmp_path / "L2B.done").read_text().replace("\\", "/")
    seq = json.loads((tmp_path / "L2B_SEQ.json").read_text())
    assert not [s for s in seq["steps"] if s["step"].startswith(("roll_", "replay_", "blind_L2B", "engine", "read"))]
    assert [s for s in seq["steps"] if s["step"] == "argv_diff_start" and s["pass"]]
    assert not os.path.exists(HERE + "/out/t1/I10L2B_RR50E1P30_s0")
    (tmp_path / "L2B.done").unlink()                                          # ARM_DONE alone without the checkpoint is also a wait
    (runs / "L2B_s1" / "ARM_DONE").write_text("x")
    assert RUN.main(args) == 1 and "ckpt_last.pt" in (tmp_path / "L2B.done").read_text()


def test_driver_order_and_paths():
    p = RUN.awaited("C:/Users/Admin/lever3/runs")
    assert "C:/Users/Admin/lever3/runs/L2B_s0/ARM_DONE" in p and "C:/Users/Admin/lever3/runs/L2B_s1/train/ckpt_last.pt" in p
    src = open(HERE + "/run_l2b_read.py", encoding="utf-8").read()
    i = {k: src.index(k) for k in ("argv_diff(\"argv_diff_start\")", '"--c1"', "kind != \"T6\"", "waiting for ARM_DONE", "argv_diff_arms_ready", "roll_{arm}_{age}", "kind != \"L2B\"", "replay_{arm}", "\"/l2b_engine.py", "l2b_read.py\"], lf")}
    order = ["argv_diff(\"argv_diff_start\")", '"--c1"', "kind != \"T6\"", "waiting for ARM_DONE", "argv_diff_arms_ready", "roll_{arm}_{age}", "kind != \"L2B\"", "replay_{arm}", "\"/l2b_engine.py", "l2b_read.py\"], lf"]
    assert [i[k] for k in order] == sorted(i[k] for k in order)
    assert 'default=11.0' in src and 'default=1.0' in src and 'default=60' in src and "72 * 3600" in src
    assert 'for age in ("aged", "fresh")' in src


def test_am3_c1_reported_c1full_gates():
    ok = {"pass": True}
    base = {"P0": ok, "C1": {"pass": False}, "C1_full": ok, "C2": ok, "C3": ok, "C4": ok}
    assert R.controls_ok(base) is True                                              # C1 failed as registered: reported, not gating
    assert R.controls_ok(dict(base, C1_full={"pass": False})) is False              # C1_full gates
    assert R.controls_ok({k: v for k, v in base.items() if k != "C1_full"}) is False  # C1_full absent is not a pass
    assert R.controls_ok(dict(base, C3={"pass": False})) is False
    assert "c04f0eccfb60dc7a0ccd1b5e5c7d98b16c3db5e0aed750827f7365bdadee890c" in R.PREREG.values()


def test_am3_c1full_on_real_dumps():
    if not os.path.isdir(R.C1FULL_DUMP):
        pytest.skip("no C1-full dump")
    r = R.c1_compare(R.C1FULL_DUMP, R.BANKED_T6_S0_AGED, R.N_WIN_SEED)
    assert r["pass"] is True and r["n_windows_exactly_equal"] == 1271
    assert R.c1_compare(R.C1FULL_DUMP, R.BANKED_T6_S0_AGED, 64)["pass"] is False      # the window count is checked


def test_driver_blind_set_is_eight_aged_runs():
    assert len(RUN.BLIND) == 8 and {(k, m) for k, m, _ in RUN.BLIND} == {("T6", "cam"), ("T6", "off"), ("L2B", "cam"), ("L2B", "off")}
