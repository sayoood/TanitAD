"""test_bhd_read.py -- CPU tests of the PREREG_L2_BHD read (synthetic data, plus the port check on the banked L2B vs T6 inputs and real-data block / key checks).  Run the WHOLE file:
  python -I -m pytest -q -p no:cacheprovider --basetemp F:/TanitAD-scratch/rollhist/deepbank/next_recov/bhd/tmp/bt test_bhd_read.py        (TMP / TEMP on F:)"""
import hashlib
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = (os.environ.get("BHD_NR") or os.path.dirname(HERE)).replace("\\", "/")
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import bhd_read as R  # noqa: E402
import bhd_roll as RL  # noqa: E402
import run_bhd_read as RUN  # noqa: E402

LOW = 6.0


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


# ------------------------------------------------------------------ names, head names, D, S
def test_names_every_name_reachable_and_boundaries():
    n = R.name_of
    assert n(D(-1.5, -2.0, -1.2, [-1.4, -1.6]), True) == "HD-LOWERS"
    assert n(D(-0.2, -0.5, 0.3, [-0.1, -0.3]), True) == "HD-NO-EFFECT"
    assert n(D(1.6, 1.2, 2.0, [1.5, 1.7]), True) == "HD-RAISES"
    assert n(D(-0.8, -1.6, 0.1, [-0.8, -0.8]), True) == "UNRESOLVED"
    assert n(D(-1.5, -2.0, -1.2, [-1.4, -1.6]), False) == "BLOCKED"
    assert n(D(-1.5, -2.0, -1.0, [-1.4, -1.6]), True) == "UNRESOLVED"            # upper CI exactly -1.0 is not below
    assert n(D(-1.5, -2.0, -1.0001, [-1.4, -1.6]), True) == "HD-LOWERS"
    assert n(D(-0.2, -2.0, -1.2, [-0.1, -0.3]), True) == "UNRESOLVED"             # D must be below -F
    assert n(D(-0.248, -2.0, -1.2, [-0.1, -0.3]), True) == "UNRESOLVED"           # exactly -F is not below -F
    assert n(D(-0.2481, -2.0, -1.2, [-0.1, -0.3]), True) == "HD-LOWERS"
    assert n(D(-1.5, -2.0, -1.2, [-3.0, 0.0]), True) == "UNRESOLVED"              # both seeds below 0
    assert n(D(-1.5, -2.0, -1.2, [-3.0, 0.1]), True) == "UNRESOLVED"
    assert n(D(1.6, 1.0, 2.0, [1.5, 1.7]), True) == "UNRESOLVED"                  # lower CI exactly +1.0 is not above
    assert n(D(1.6, 1.0001, 2.0, [1.5, 1.7]), True) == "HD-RAISES"
    assert n(D(0.0, -1.0, 0.5, [0.0, 0.0]), True) == "UNRESOLVED"
    assert n(D(0.0, -0.5, 1.0, [0.0, 0.0]), True) == "UNRESOLVED"
    assert n(D(0.0, -0.9999, 0.9999, [0.0, 0.0]), True) == "HD-NO-EFFECT"
    assert R.BAR == 1.0 and R.F_CARD == 0.248


def test_head_names_at_the_edges():
    h = R.head_name
    assert h([0.25, 0.25]) == "HEAD-SPEAKS" and h([0.30, 0.9]) == "HEAD-SPEAKS"
    assert h([0.2499, 0.30]) == "HEAD-PARTIAL" and h([0.22, 0.22]) == "HEAD-PARTIAL"
    assert h([0.0499, 0.0499]) == "HEAD-SILENT" and h([0.0143, 0.0101]) == "HEAD-SILENT"
    assert h([0.05, 0.01]) == "HEAD-PARTIAL"                                    # exactly 0.05 is not below 0.05
    assert h([0.055, 0.055]) == "HEAD-PARTIAL" and h([0.01, 0.30]) == "HEAD-PARTIAL" and h([0.04, 0.26]) == "HEAD-PARTIAL"
    assert h([float("nan"), 0.1]) == "NOT-READ" and h([0.1]) == "NOT-READ"
    assert R.SPEAKS == 0.25 and R.SILENT == 0.05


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
    ctl, arm = with_arm(bl, 0.0, 1), with_arm(bl, -1.5, 2)
    d = R.delta(arm, ctl, "ex_a")
    assert abs(d["D"] - (-1.5)) < 0.05 and d["ci95"][1] < -1.0 and all(x < 0 for x in d["per_seed_D"])
    assert R.name_of(d, True) == "HD-LOWERS"
    d0 = R.delta(ctl, ctl, "ex_a")
    assert d0["D"] == 0.0 and d0["ci95"] == [0.0, 0.0]


def test_D_sign_mutant_goes_red():
    bl = synth_blocks()
    ctl, arm = with_arm(bl, 0.0, 1), with_arm(bl, -1.5, 2)
    assert R.name_of(R.delta(arm, ctl, "ex_a"), True) == "HD-LOWERS"
    assert R.name_of(R.delta(ctl, arm, "ex_a"), True) == "HD-RAISES"           # the mutated sign reads the opposite name
    assert R.delta(arm, ctl, "ex_a")["D"] < 0 < R.delta(ctl, arm, "ex_a")["D"]


def test_paired_uses_window_keys_and_validity():
    bl = synth_blocks()
    ctl, arm = with_arm(bl, 0.0, 1), with_arm(bl, -1.0, 2)
    arm[0]["valid"][:5] = False
    d, g, per, ns = R.paired(arm, ctl, "ex_a")
    assert ns[0] == len(bl[0]["keys"]) - 5 and ns[1] == len(bl[1]["keys"])


def test_primary_control_side_is_T9r_not_T6(monkeypatch):
    """the primary reads BHD (arm) against T9r (control): the blocks asked for are exactly those kinds; with explicit kinds the function follows them"""
    asked = []
    bl = synth_blocks()
    blocks = {"BHD": with_arm(bl, -1.5, 2), "T9r": with_arm(bl, 0.0, 1), "T6": with_arm(bl, -0.8, 3)}

    def fake(kind, k):
        asked.append((kind, k))
        return blocks[kind][k]
    D_, bA, bC = R.primary(blk_fn=fake)
    assert sorted(asked) == [("BHD", 0), ("BHD", 1), ("T9r", 0), ("T9r", 1)] and abs(D_["D"] + 1.5) < 0.05
    assert (R.ARM_KIND, R.CTL_KIND) == ("BHD", "T9r")
    D6 = R.primary(ctl_kind="T6", blk_fn=fake)[0]
    assert abs(D6["D"] - D_["D"]) > 0.5                                         # a T6 control reads another number: the swap is visible


def planted_pair(shift_b, shift_x, n_ep=40, per_ep=8, seed=7):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_ep), per_ep)
    common = rng.normal(0, 0.1, len(g))
    return shift_b + common + rng.normal(0, 0.05, len(g)), g, shift_x + common + rng.normal(0, 0.05, len(g)), g.copy()


def test_S_X_on_planted_data_and_shared_draws():
    dB, gB, dX, gX = planted_pair(-2.0, -1.0)
    s = R.s_stat(dB, gB, dX, gX)
    assert abs(s["S"] - 0.5) < 0.03 and s["ci95"][0] < s["S"] < s["ci95"][1] and s["ci95"][0] > 0.4
    s1 = R.s_stat(dB, gB, np.zeros_like(dX), gX)
    assert abs(s1["S"] - 1.0) < 1e-12 and s1["ci95"][0] > 0.9
    s0 = R.s_stat(dB, gB, dB.copy(), gB)
    assert s0["S"] == 0.0 and s0["ci95"] == [0.0, 0.0]
    sn = R.s_stat(dB, gB, 1.5 * dB, gB)
    assert abs(sn["S"] - (-0.5)) < 1e-9
    assert np.allclose(s["D_B_ci_same_draws"], R.SP.boot_mean(dB, gB))
    assert np.allclose(s["D_X_ci_same_draws"], R.SP.boot_mean(dX, gX))
    z = R.s_stat(np.array([1.0, -1.0, 1.0, -1.0]), np.array([0, 0, 1, 1]), np.array([1.0, 1.0, 1.0, 1.0]), np.array([0, 0, 1, 1]))
    assert np.isnan(z["S"]) and z["n_unstable"] >= 0


def test_S_sign_mutant_is_caught():
    dB, gB, dX, gX = planted_pair(-2.0, -1.0)
    good = R.s_stat(dB, gB, dX, gX)["S"]
    mut = 1.0 + dX.mean() / dB.mean()
    assert abs(good - 0.5) < 0.03 and abs(mut - 0.5) > 0.5


def test_wording_rule():
    cam = lambda lo: {"S": 0.7, "ci95": [lo, 0.9]}
    off = lambda lo: {"S": 0.7, "ci95": [lo, 0.9]}
    w = R.wording("HD-LOWERS", cam(0.6), off(0.2), D(-1.0, -1.5, -0.8, [-1, -1]))
    assert any("TRAINED with the logged (future-derived) band and route" in x for x in w)
    assert any(x.startswith("camera-carried") for x in w) and not any("needs the band channel" in x for x in w)
    w = R.wording("HD-LOWERS", cam(0.5), off(0.6), None)
    assert any("NOT reported as camera-carried" in x for x in w) and any("needs the band channel (causal at evaluation)" in x for x in w)
    w = R.wording("HD-LOWERS", None, None, None)
    assert any("BLOCKED" in x and "NOT reported as camera-carried" in x for x in w)
    w = R.wording("HD-LOWERS", cam(0.1), off(0.1), D(-1.0, -1.5, -0.8, [-1, -1]))
    assert any("a separated gain remains with the band zeroed" in x for x in w)
    w = R.wording("HD-LOWERS", cam(0.1), off(0.1), D(-0.3, -1.5, 0.8, [-1, 1]))
    assert any("no separated gain remains" in x for x in w)
    for nm in ("HD-NO-EFFECT", "HD-RAISES", "UNRESOLVED", "BLOCKED"):
        assert R.wording(nm, cam(0.9), off(0.9), None) == ["no wording rule applies: the name is not HD-LOWERS"]


def test_blind_reads_run_only_after_HD_LOWERS():
    bl = synth_blocks()
    ctl, arm = with_arm(bl, 0.0, 1), with_arm(bl, -1.5, 2)
    calls = []

    def fake(mode):
        calls.append(mode)
        cx = with_arm(bl, -0.7 if mode == "cam" else -1.4, 5 if mode == "cam" else 6)
        dX, gX, _, _ = R.paired(cx, ctl, "ex_a")
        return {"status": "READ", "D": R.delta(cx, ctl, "ex_a"), "_pooled": (dX, gX)}
    kb = {f"{kd}_s{k}": {"equal_to_ctl_aged": True} for kd in R.BLIND_KINDS for k in (0, 1)}
    for nm in ("HD-NO-EFFECT", "HD-RAISES", "UNRESOLVED", "BLOCKED"):
        calls.clear()
        blind, w = R.blind_section(nm, arm, ctl, kb, blind_fn=fake)
        assert calls == [] and blind == "not run (primary is not HD-LOWERS)" and w == ["no wording rule applies: the name is not HD-LOWERS"], nm
    blind, w = R.blind_section("HD-LOWERS", arm, ctl, kb, blind_fn=fake)
    assert calls == ["cam", "off"] and blind["cam"]["status"] == "READ" and "S" in blind["cam"] and blind["off"]["S"]["S"] is not None
    assert any("TRAINED with the logged" in x for x in w) and len(w) >= 3
    kb_bad = dict(kb, **{"BHDcam_s0": {"equal_to_ctl_aged": False}})
    blind, w = R.blind_section("HD-LOWERS", arm, ctl, kb_bad, blind_fn=fake)
    assert blind["cam"]["status"] == "BLOCKED" and any("BLOCKED" in x for x in w)
    blind, w = R.blind_section("HD-LOWERS", arm, ctl, kb, blind_fn=lambda m: {"status": "BLOCKED", "why": "x"})
    assert blind["cam"]["status"] == "BLOCKED" and any("NOT reported as camera-carried" in x for x in w)


def test_meaning_table_is_the_prereg_table():
    txt = open(R.PREREG_FILE, encoding="utf-8").read()
    for r in R.MEANING_TABLE:
        assert f"| {r['primary']} | {r['head']} | {r['next']} |" in txt, r
    assert len(R.MEANING_TABLE) == 6
    assert R.meaning_of("HD-NO-EFFECT", "HEAD-SILENT") == [R.MEANING_TABLE[1]["next"]]
    assert R.meaning_of("HD-NO-EFFECT", "HEAD-PARTIAL") == [R.MEANING_TABLE[2]["next"]] and R.meaning_of("HD-NO-EFFECT", "HEAD-SPEAKS") == [R.MEANING_TABLE[2]["next"]]
    assert len(R.meaning_of("HD-NO-EFFECT", "NOT-READ")) == 2 and len(R.meaning_of("HD-LOWERS", "HEAD-SILENT")) == 1
    assert R.STATED_GUESS.startswith("HEAD-PARTIAL") and "HD-NO-EFFECT is the most likely name" in txt and "D_HD between -0.1 and -0.6 m" in txt


# ------------------------------------------------------------------ P0
def test_p0_prereg_pin():
    assert R.prereg_pins()["pass"] is True
    assert R.prereg_pins({R.PREREG_FILE: "0" * 64})["pass"] is False                 # a changed expected sha
    p = R.prereg_pins()
    assert p["files"][R.PREREG_FILE]["found"].startswith("7705a553") and p["files"][R.PREREG_FILE]["sha_file_value"] == p["files"][R.PREREG_FILE]["found"]
    ok, h, filed = RUN.p0()
    assert ok is True and h == filed and h.startswith("7705a553")
    assert RUN.p0(want="0" * 64)[0] is False                                         # the frozen value changed
    assert RUN.p0(sha_file=HERE + "/ARGV_DIFF_absent.sha256")[0] is False


def test_p0_sha_file_mismatch(tmp_path):
    f = tmp_path / "x.sha256"
    f.write_text("0" * 64 + " *PREREG_L2_BHD.md\n")
    assert R.prereg_pins(sha_file=str(f))["pass"] is False
    assert RUN.p0(sha_file=str(f))[0] is False
    f.write_text(R.PREREG[R.PREREG_FILE] + " *PREREG_L2_BHD.md\n")
    assert R.prereg_pins(sha_file=str(f))["pass"] is True and RUN.p0(sha_file=str(f))[0] is True


# ------------------------------------------------------------------ C1
def test_c1_eval_pass_and_fail():
    dose = [-0.54724779, -0.53634605]
    ok = R.c1_eval(D(-0.54, -0.8, -0.3, [dose[0] + 0.0499, dose[1] - 0.0499]), dose)
    assert ok["pass"] is True and ok["tol_m"] == 0.05 and ok["dose_numbers_equal_prereg_to_4dp"] is True
    assert R.c1_eval(D(-0.54, -0.8, -0.3, [dose[0] + 0.0501, dose[1]]), dose)["pass"] is False          # seed 0 just outside
    assert R.c1_eval(D(-0.54, -0.8, -0.3, [dose[0], dose[1] - 0.0501]), dose)["pass"] is False          # seed 1 just outside
    assert R.c1_eval(D(-0.54, -0.8, -0.3, [dose[0], dose[1] + 0.3]), dose)["pass"] is False
    assert R.c1_eval(D(-0.54, -0.8, -0.3, [0.0, 0.0]), dose)["pass"] is False
    assert R.c1_eval(D(-0.5, -0.8, -0.3, [-0.6, -0.6]), [-0.6, -0.6])["pass"] is False                 # the dose numbers are not the prereg's (-0.5472, -0.5363)
    r = R.c1_eval(D(-0.5, -0.8, -0.3, [-0.5, -0.5]), dose)
    assert r["per_seed_diff_m"] == pytest.approx([dose[0] * -1 - 0.5, dose[1] * -1 - 0.5]) and r["D_T9r"]["ci95"] == [-0.8, -0.3]


def test_c1_t9r_uses_the_dose_code_path_with_T9r_against_T6(tmp_path):
    bl = synth_blocks()
    t6 = with_arm(bl, 0.0, 1)
    shift = -0.54
    blocks = {"T9r": with_arm(bl, shift, 2), "T6": t6}
    dose = {"D_T9": {"D": -0.54, "ci95": [-0.8, -0.3], "per_seed_D": [-0.5472, -0.5363]}}
    f = tmp_path / "dose.json"
    f.write_text(json.dumps(dose))
    asked = []

    def fake(kind, k):
        asked.append(kind)
        return blocks[kind][k]
    r = R.c1_t9r(dose_result=str(f), blk_fn=fake)
    assert sorted(set(asked)) == ["T6", "T9r"] and r["pass"] is True and "D_T9r" in r and r["dose_D_T9"]["D"] == -0.54
    blocks["T9r"] = with_arm(bl, -0.9, 2)                                        # a T9r that does not reproduce
    assert R.c1_t9r(dose_result=str(f), blk_fn=fake)["pass"] is False


def test_controls_gate_the_name():
    ok = {"pass": True}
    base = {k: ok for k in R.REQUIRED_CONTROLS}
    assert R.controls_ok(base) is True and R.REQUIRED_CONTROLS == ("P0", "C1", "C2", "C3", "C4", "C5")
    for k in R.REQUIRED_CONTROLS:
        assert R.controls_ok(dict(base, **{k: {"pass": False}})) is False, k
        assert R.controls_ok({a: b for a, b in base.items() if a != k}) is False, k
    assert R.controls_ok(dict(base, C1={"pass": "yes"})) is False


# ------------------------------------------------------------------ port check on real banked data
def test_port_check_reproduces_RESULT_L2B():
    """the ported read applied to the banked L2B vs T6 inputs reproduces RESULT_L2B.json D_B, its CI and the per-seed D exactly (1e-9)"""
    need_mem()
    ref = json.load(open(R.NR + "/l2b/RESULT_L2B.json", encoding="utf-8"))["D_B"]
    d, bA, bC = R.primary("L2B", "T6")
    assert abs(d["D"] - ref["D"]) <= 1e-9 and abs(d["D"] - (-0.03502560026483726)) <= 1e-9
    assert all(abs(a - b) <= 1e-9 for a, b in zip(d["ci95"], ref["ci95"])) and all(abs(a - b) <= 1e-9 for a, b in zip(d["per_seed_D"], ref["per_seed_D"]))
    assert d["n_windows_per_seed"] == ref["n_windows_per_seed"] and d["n_episodes"] == ref["n_episodes"] == 141
    assert R.name_of(d, True) == "HD-NO-EFFECT"                                  # the L2B numbers under this prereg's table
    dswap, _, _ = R.primary("T6", "L2B")
    assert abs(dswap["D"] + d["D"]) <= 1e-9                                      # the swapped sides read the opposite sign
    json.dump({"D_hd_port": d, "RESULT_L2B_D_B": ref, "max_abs_diff": max(abs(d["D"] - ref["D"]), *[abs(a - b) for a, b in zip(d["ci95"], ref["ci95"])], *[abs(a - b) for a, b in zip(d["per_seed_D"], ref["per_seed_D"])])},
              open(HERE + "/PORT_CHECK_L2B.json", "w"), indent=1)


def test_secondary_ratio_reproduces_the_L2B_diagnostic():
    """r_K on the banked L2B dv_hat runs and replay records reads the diagnostic's 0.0143 / 0.0101 (HEAD-SILENT under this rule)"""
    rs = []
    for k in (0, 1):
        d = json.load(open(f"{R.NR}/l2b/diag/DVHAT_L2B_s{k}.json", encoding="utf-8"))
        dv = np.load(f"{R.NR}/l2b/replay/REC_L2B_s{k}.npz")["dv"]
        rs.append(R.ratio_of(d["abs_p50"], dv))
    assert [round(x, 4) for x in rs] == [0.0143, 0.0101] and R.head_name(rs) == "HEAD-SILENT"
    assert R.ratio_of(1.0, np.zeros(5)) != R.ratio_of(1.0, np.zeros(5))           # NaN: the median gap is 0


def test_secondary_read_on_files(tmp_path):
    diag, rep = tmp_path / "diag", tmp_path / "replay"
    diag.mkdir()
    rep.mkdir()
    for k, p50 in ((0, 0.4), (1, 0.5)):
        np.savez(rep / f"REC_BHD_s{k}.npz", dv=np.full(11, 1.0 + 0.0 * k), ci=np.arange(11))
        (diag / f"DVHAT_BHD_s{k}.json").write_text(json.dumps({"rc": 0, "n_calls": 36, "n_values": 1080, "max_windows_clips": 20, "abs_p50": p50, "mean": 0.2, "abs_p90": 0.9}))
    s = R.secondary_read(str(diag), str(rep))
    assert s["r"] == [0.4, 0.5] and s["head_name"] == "HEAD-SPEAKS"
    (diag / "DVHAT_BHD_s1.json").write_text(json.dumps({"rc": 3, "n_calls": 0, "max_windows_clips": 20, "abs_p50": 0.5}))
    assert R.secondary_read(str(diag), str(rep))["head_name"] == "NOT-READ"           # a failed dv_hat run is not read as a head name
    (diag / "DVHAT_BHD_s1.json").write_text(json.dumps({"rc": 0, "n_calls": 36, "max_windows_clips": 7, "abs_p50": 0.5}))
    assert R.secondary_read(str(diag), str(rep))["head_name"] == "NOT-READ"           # not the 20 clips of the prereg
    assert R.secondary_read(str(tmp_path / "nope"), str(rep))["head_name"] == "NOT-READ"
    sg = R.dvhat_sign_beside({"arms": {"BHD_s0": {"mean_dv_hat": 0.1, "mean_dv": -0.5}, "BHD_s1": {"mean_dv_hat": 0.1, "mean_dv": 0.5}}})
    assert sg["BHD_s0"]["same_sign"] is True and sg["BHD_s1"]["same_sign"] is False


def test_t9r_seed_spread_beside():
    bl = synth_blocks()
    t = with_arm(bl, -0.5, 4)
    r = R.t9r_seed_spread(t, D(-0.5, -0.8, -0.2, [-0.6, -0.4]))
    assert r["abs_diff_between_seeds_m"] == abs(r["per_seed_mean_along_excess_m"][0] - r["per_seed_mean_along_excess_m"][1]) and abs(r["abs_diff_per_seed_D_m"] - 0.2) < 1e-12


# ------------------------------------------------------------------ the argv rule
def test_argv_rule_green_on_every_rollout():
    res = RL.verify()
    assert len(res) == 16 and all(v["PASS"] for v in res.values()), {k: v["violations"] for k, v in res.items() if not v["PASS"]}
    for k in (0, 1):
        for age in ("aged", "fresh"):
            t9r, bhd = RL.primary_argv(f"T9r_s{k}", age), RL.primary_argv(f"BHD_s{k}", age)
            ch = {t9r[i - 1] for i in range(len(t9r)) if t9r[i] != bhd[i]}
            assert ch == {"--ckpt", "--tag", "--out-dir", "--dump-ticks", "--readout-log", "--rule-log"}, ch
            assert t9r[t9r.index("--ckpt") + 1].endswith(f"/T9_s{k}/train/ckpt_last.pt") and bhd[bhd.index("--ckpt") + 1].endswith(f"/BHD_s{k}/train/ckpt_last.pt")
            assert t9r[t9r.index("--tree") + 1] == bhd[bhd.index("--tree") + 1] == RL.READ_TREE


def test_dose_t9_argv_is_reconstructed_from_the_dose_record():
    for k in (0, 1):
        for age in ("aged", "fresh"):
            a, t6 = RL.dose_t9_argv(age, k), RL.t6_banked_argv(age, k)
            ch = {a[i - 1] for i in range(len(a)) if a[i] != t6[i]}
            assert ch == {"--readout-log", "--rule-log", "--ckpt", "--tag", "--out-dir", "--dump-ticks"}, ch
            assert a[a.index("--ckpt") + 1].endswith(f"/T9_s{k}/train/ckpt_last.pt")
    d = json.load(open(RL.DOSE_DIFF, encoding="utf-8"))
    d["rollouts"]["T9_s0|aged"]["diffs_vs_T6_banked_argv"][0]["t6"] = "not-the-banked-token"
    with pytest.raises(AssertionError):
        RL.dose_t9_argv("aged", 0, d)                                             # a recorded T6 token that is not the banked one is refused


def test_argv_rule_mutants_are_refused():
    ok = RL.primary_argv("BHD_s0", "aged")
    assert RL.diff_primary("BHD_s0", "aged", ok)["PASS"] is True
    mut = list(ok)
    mut[mut.index("--kappa-max") + 1] = "0.3"
    assert RL.diff_primary("BHD_s0", "aged", mut)["PASS"] is False
    assert RL.diff_primary("BHD_s0", "aged", ok + ["--along-head", "on"])["PASS"] is False           # an extra flag
    assert RL.diff_primary("BHD_s0", "aged", ok[:-1])["PASS"] is False                                 # a dropped token
    mut = list(ok)
    mut[mut.index("--tree") + 1] = "F:/TanitAD-scratch/rollhist/read/tree"                             # the old read tree is not the B-hd tree
    assert RL.diff_primary("BHD_s0", "aged", mut)["PASS"] is False
    mut = list(ok)
    mut[mut.index("--scene") + 1] = "frozen"
    assert RL.diff_primary("BHD_s0", "aged", mut)["PASS"] is False
    mut = list(ok)
    mut[mut.index("--replan-steps") + 1] = "5"
    assert RL.diff_primary("BHD_s0", "aged", mut)["PASS"] is False
    mut = list(ok)
    mut[mut.index("--ckpt") + 1] = RL.RUNS + "/T6_s0/train/ckpt_last.pt"                              # BHD arm run on T6's checkpoint: allowed against T9r (ckpt may differ)
    assert RL.diff_primary("BHD_s0", "aged", mut)["PASS"] is True
    # T9r: the checkpoint must be T9's
    t9 = RL.primary_argv("T9r_s0", "aged")
    assert RL.diff_primary("T9r_s0", "aged", t9)["PASS"] is True
    mut = list(t9)
    mut[mut.index("--ckpt") + 1] = RL.RUNS + "/T6_s0/train/ckpt_last.pt"
    assert RL.diff_primary("T9r_s0", "aged", mut)["PASS"] is False
    mut = list(t9)
    mut[mut.index("--ckpt") + 1] = RL.RUNS + "/BHD_s0/train/ckpt_last.pt"
    assert RL.diff_primary("T9r_s0", "aged", mut)["PASS"] is False
    mut = list(t9)
    mut[mut.index("--tree") + 1] = "F:/TanitAD-scratch/rollhist/read/tree"
    assert RL.diff_primary("T9r_s0", "aged", mut)["PASS"] is False
    # blind
    cam = RL.blind_argv("BHD", "cam", 0)
    assert RL.diff_blind("BHD", "cam", 0, cam)["PASS"] is True
    two = list(cam)
    two[two.index("--limit") + 1] = "off"
    assert RL.diff_blind("BHD", "cam", 0, two)["PASS"] is False
    wrong = list(cam)
    wrong[wrong.index("--scene") + 1] = "logged"
    assert RL.diff_blind("BHD", "cam", 0, wrong)["PASS"] is False
    off = RL.blind_argv("T9r", "off", 1)
    assert RL.diff_blind("T9r", "off", 1, off)["PASS"] is True
    swapped = list(off)
    swapped[swapped.index("--limit") + 1] = "causal_all"
    assert RL.diff_blind("T9r", "off", 1, swapped)["PASS"] is False
    third = list(off)
    third[third.index("--nav") + 1] = "logged"
    assert RL.diff_blind("T9r", "off", 1, third)["PASS"] is False
    assert RL.blind_argv("T9r", "cam", 0)[RL.blind_argv("T9r", "cam", 0).index("--ckpt") + 1].endswith("/T9_s0/train/ckpt_last.pt")


def test_blind_argv_modes_exist_in_the_pinned_tool():
    src = open(RL.READ_TREE + "/stack/scripts/v8f_t1_eval.py", encoding="utf-8").read()
    assert 'SCENE_MODES = ("logged", "frozen")' in src and '"off"' in src.split("LIMIT_MODES =")[1].split("\n")[0]


def _write_argv_tree(root, mutate_bhd=None, drop=None):
    for k in (0, 1):
        for age in ("aged", "fresh"):
            for kind in ("T9r", "BHD"):
                if drop == (kind, age, k):
                    continue
                a = RL.primary_argv(f"{kind}_s{k}", age)
                if kind == "BHD" and mutate_bhd and mutate_bhd[0] == (age, k):
                    a = mutate_bhd[1](list(a))
                d = f"{root}/{RL.run_key(kind, age, k)}"
                os.makedirs(d, exist_ok=True)
                open(d + "/argv.txt", "w", encoding="utf-8").write("\n".join(a) + "\n")


def test_c5_from_the_argv_files_on_disk(tmp_path):
    root = str(tmp_path / "t1")
    _write_argv_tree(root)
    r = RL.c5_from_disk(root)
    assert r["pass"] is True and len(r["rollouts"]) == 4

    def bad_kappa(a):
        a[a.index("--kappa-max") + 1] = "0.3"
        return a
    root2 = str(tmp_path / "t2")
    _write_argv_tree(root2, mutate_bhd=(("aged", 1), bad_kappa))
    r2 = RL.c5_from_disk(root2)
    assert r2["pass"] is False and r2["rollouts"]["aged_s1"]["PASS"] is False and r2["rollouts"]["aged_s0"]["PASS"] is True
    root3 = str(tmp_path / "t3")
    _write_argv_tree(root3, drop=("BHD", "fresh", 0))
    assert RL.c5_from_disk(root3)["pass"] is False                                # a missing argv file is a failure
    assert RL.c5_from_disk(str(tmp_path / "absent"))["pass"] is False

    def extra(a):
        return a + ["--along-head", "on"]
    root4 = str(tmp_path / "t4")
    _write_argv_tree(root4, mutate_bhd=(("fresh", 0), extra))
    assert RL.c5_from_disk(root4)["pass"] is False


# ------------------------------------------------------------------ real-data block / key checks (T6 and the banked L2B)
def test_block_equality_and_keys_on_real_banked_data():
    need_mem()
    for k in (0, 1):
        a, b = R.seed_block_x("T6", "T6", k), R.S2.seed_block2("T6", k)
        for key in ("ra", "rc", "fa", "fc", "valid", "pair", "dv", "group", "S_eucl"):
            assert np.array_equal(a[key], b[key], equal_nan=True), key
    c4 = R.c4_keys("L2B", "T6", "T6", blind=False)
    assert c4["pass"] is True and all(v["n_arm"] == v["n_T6"] == v["n_ctl"] for v in c4["primary"].values())
    blk6 = [R.blk("T6", k) for k in (0, 1)]
    d0 = R.delta(blk6, blk6, "ex_a")
    assert d0["D"] == 0.0 and d0["ci95"] == [0.0, 0.0] and R.c4_share(blk6)["n_aged"] == R.N_AGED


def test_c4_keys_failure_cases(monkeypatch):
    ks = {}
    base = {(1, 2), (3, 4)}
    monkeypatch.setattr(R, "window_keys", lambda kind, age, k: ks.get((kind, age, k), base))
    assert R.c4_keys("BHD", "T9r", "T6", blind=False)["pass"] is True
    ks[("BHD", "fresh", 1)] = {(1, 2)}
    c = R.c4_keys("BHD", "T9r", "T6", blind=False)
    assert c["pass"] is False and c["primary"]["fresh_s1"]["n_only_ctl"] == 1
    ks.pop(("BHD", "fresh", 1))
    ks[("BHD", "aged", 0)] = {(1, 2), (3, 4), (9, 9)}
    assert R.c4_keys("BHD", "T9r", "T6", blind=False)["pass"] is False
    ks.pop(("BHD", "aged", 0))
    ks[("T6", "aged", 0)] = {(1, 2), (5, 6)}                                      # equal to T9r but not to T6: also a failure
    c = R.c4_keys("BHD", "T9r", "T6", blind=False)
    assert c["pass"] is False and c["primary"]["aged_s0"]["equal_to_ctl"] is True and c["primary"]["aged_s0"]["equal_to_T6"] is False
    ks.pop(("T6", "aged", 0))
    ks[("T9rcam", "aged", 1)] = {(1, 2)}
    cb = R.c4_keys("BHD", "T9r", "T6", blind=True)
    assert cb["pass"] is True and cb["blind_reported"]["T9rcam_s1"]["equal_to_ctl_aged"] is False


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
    assert bad(**{"pass": False}) is True
    liar = R.c2_probe({"along_head_probe": dict(GOOD_PROBE, identity_max_abs=0.5, **{"pass": True})})
    assert liar["pass"] is False and liar["record_own_pass_field_NOT_USED"] is True
    assert R.c2_probe({})["pass"] is False and R.c2_probe(None)["pass"] is False


def test_c2_on_a_real_selfcheck_without_the_probe_fails():
    sc = json.load(open("C:/Users/Admin/lever3/runs/T9_s0/train/selfcheck.json", encoding="utf-8"))
    assert R.c2_probe(sc)["pass"] is False


def test_c2_check_paths(tmp_path):
    for a in ("BHD_s0", "BHD_s1"):
        (tmp_path / a / "gpu_smoke" / "x").mkdir(parents=True)
        (tmp_path / a / "gpu_smoke" / "x" / "selfcheck.json").write_text(json.dumps({"along_head_probe": GOOD_PROBE}))
    assert R.c2_check(str(tmp_path))["pass"] is True
    (tmp_path / "BHD_s1" / "gpu_smoke" / "x" / "selfcheck.json").write_text(json.dumps({"along_head_probe": dict(GOOD_PROBE, control_prior_grad=0.1)}))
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
    make_ckpt(n, step=False)
    assert R.c3_ckpt(n)["pass"] is False
    off = str(tmp_path / "off.pt")
    make_ckpt(off, head="off")
    ro = R.c3_ckpt(off)
    assert ro["pass"] is False and any("no trainable along_head." in x for x in ro["problems"])
    assert R.c3_check(str(tmp_path / "absent"))["pass"] is False


def test_c3_map_check_on_t9_real_checkpoint():
    """the index -> name map is verified on a REAL trainer checkpoint (T9_s0): another prefix stands in for the head"""
    need_mem()
    r = R.c3_ckpt("C:/Users/Admin/lever3/runs/T9_s0/train/ckpt_last.pt", prefix="head_o.", weight_key="head_o.2.weight")
    json.dump(r, open(HERE + "/C3_map_check_T9_s0.json", "w"), indent=1)
    assert r["map_verified"] is True and r["strict_load_ok"] is True and r["head_params"] and not r["head_params_without_state"], r


# ------------------------------------------------------------------ fresh guard
def _cell(D_, lo, hi, per, F, verdict, straddle=None):
    return {"D": D_, "interval": [lo, hi], "per_seed": per, "F": F, "verdict": verdict, "straddle_sign_verdict": straddle}


def _beside(cells, strat_family="NOT-SEPARATED", strat_cells=None):
    return {"frozen_decide": {R.FRESH_PAIR: {"cells": cells, "families": {"LONGITUDINAL": "NOT-SEPARATED"}}},
            "aged_engine": {"fresh_strategic_families": {R.FRESH_PAIR: strat_family}, "fresh_strategic_cells": {R.FRESH_PAIR: strat_cells}}}


def test_fresh_guard_lists_every_separated_worse_cell_with_value_and_interval():
    assert R.FRESH_PAIR == "fresh:BHD_minus_T9r"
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


def test_fresh_guard_on_the_banked_dose_beside_reads_cells():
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


# ------------------------------------------------------------------ the read tree, the engine port, the diag copy, the driver
def test_read_tree_is_the_l2b_read_tree():
    rec = json.load(open(R.NR + "/l2b/READ_TREE_L2B.json", encoding="utf-8"))
    assert rec["pass"] is True and rec["files_that_differ"] == ["stack/tanitad/models/v8f_mini.py"]
    h = hashlib.sha256(open(R.READ_TREE + "/stack/tanitad/models/v8f_mini.py", "rb").read()).hexdigest()
    assert h == rec["v8f_mini_sha256"]["tree_l2b"] and h.startswith("976803ae")
    assert hashlib.sha256(open(R.READ_TREE + "/stack/scripts/v8f_t1_eval.py", "rb").read()).hexdigest() == "61e140edb9da01acbbba4eef81e74bbb68b57e2ff31842e05958759446d97397"
    assert RL.READ_TREE == R.READ_TREE


def test_engine_is_the_l2b_engine_with_the_arms_renamed():
    a = open(R.NR + "/l2b/l2b_engine.py", encoding="utf-8").read().splitlines()
    b = open(HERE + "/bhd_engine.py", encoding="utf-8").read().replace("BHD", "L2B").replace("bhd_engine", "l2b_engine").replace("T9r", "T6").splitlines()
    assert len(a) == len(b)
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    for x, y in diff:                                                              # every difference is documentation or the one path / environment line
        assert x.startswith(("T6 dumps", "T6 (re-rolled", "headway and q3", "usage", '"""')) or y.startswith(("T6 dumps", "T6 (re-rolled", "T6 and L2B dumps", "headway and q3", '"""')) or "ROOT = {" in x or "junctions (no copies)" in x or x.startswith("NR = ") or "STG =" in x, (x, y)
    assert len(diff) <= 6, diff
    src = open(HERE + "/bhd_engine.py", encoding="utf-8").read()
    assert 'KINDS = ("T9r", "BHD")' in src and 'f"{age}:BHD_minus_T9r", LR.run("BHD", age), LR.run("T9r", age)' in src
    assert "sp = f\"I10{LR.run('T9r', age)}\"" in src and 'ROOT = {"T9r": HERE + "/out/t1", "BHD": HERE + "/out/t1"}' in src and 'C.ARMS = ("T9r_s0", "T9r_s1", "BHD_s0", "BHD_s1")' in src


def test_dvhat_replay_is_the_l2b_diagnostic_unchanged():
    h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
    assert h(R.NR + "/bhd/diag/dvhat_replay.py") == h(R.NR + "/l2b/diag/dvhat_replay.py") == "d4e3b819d60d6030d68421752a205a94cf5130330c6c975fd6ba8cd73476fb9d"


@pytest.fixture(autouse=True)
def fast_gate(monkeypatch):
    """the driver's commit gate sleeps 60 s between two readings: the tests replace the wait (the gate itself is read7/r7_gate.py, tested there)"""
    monkeypatch.setattr(RUN.G, "wait_free", lambda *a, **k: (99.0, 0))


def _seq_args(tmp_path, runs, chain, extra=()):
    out_root, rep = tmp_path / "out", tmp_path / "replay"
    out_root.mkdir(exist_ok=True)
    rep.mkdir(exist_ok=True)
    for k in (0, 1):                                                          # the no-BHD-data steps are already done (skipped by the driver)
        for age in ("aged", "fresh"):
            d = out_root / f"I10T9r_{'RR50E1P30' if age == 'aged' else 'RR50E1'}_s{k}"
            d.mkdir(exist_ok=True)
            (d / "T1_DONE").write_text("ok\n")
        np.savez(rep / f"REC_T9r_s{k}.npz", ci=np.arange(RUN.N_WIN_AGED))
    (tmp_path / "C1_T9R.json").write_text(json.dumps({"pass": True}))
    return ["--runs", str(runs), "--wait-arm-s", "1", "--wait-mem-s", "5", "--poll-s", "0.2", "--rec-dir", str(tmp_path), "--out-root", str(out_root), "--replay-dir", str(rep), "--chain-rc", str(chain)] + list(extra)


def test_driver_refuses_to_roll_bhd_without_both_arm_done_and_the_chain(tmp_path):
    runs, chain = tmp_path / "runs", tmp_path / "bhd_chain.rc"
    for a in ("BHD_s0", "BHD_s1"):
        (runs / a / "train").mkdir(parents=True)
    (runs / "BHD_s0" / "ARM_DONE").write_text("x")
    (runs / "BHD_s0" / "train" / "ckpt_last.pt").write_text("x")             # s1 has neither
    args = _seq_args(tmp_path, runs, chain)
    rc = RUN.main(args)
    done = (tmp_path / "BHD.done").read_text().replace("\\", "/")
    assert rc == 1 and "STOP_WAITED_OUT_ARMS" in done and "BHD_s1/ARM_DONE" in done and "bhd_chain.rc" in done
    seq = json.loads((tmp_path / "BHD_SEQ.json").read_text())
    assert not [s for s in seq["steps"] if s["step"].startswith(("roll_BHD", "replay_BHD", "dvhat", "blind", "engine", "read"))]
    assert [s for s in seq["steps"] if s["step"] == "P0" and s["pass"]] and [s for s in seq["steps"] if s["step"] == "argv_diff_start" and s["pass"]]
    assert [s for s in seq["steps"] if s["step"].startswith("roll_T9r") and s.get("skipped")]          # the T9r side needs no BHD data: it ran (here: skipped as done) BEFORE the wait
    assert not os.path.exists(RL.T1 + "/I10BHD_RR50E1P30_s0")
    # both ARM_DONE and the checkpoints but the chain file is missing: still a wait; the chain reads RC 1: stop at once
    (runs / "BHD_s1" / "ARM_DONE").write_text("x")
    (runs / "BHD_s1" / "train" / "ckpt_last.pt").write_text("x")
    assert RUN.main(args) == 1 and "bhd_chain.rc" in (tmp_path / "BHD.done").read_text().replace("\\", "/") and "STOP_WAITED_OUT_ARMS" in (tmp_path / "BHD.done").read_text()
    chain.write_text("RC 1\n")
    assert RUN.main(args) == 1 and "STOP_CHAIN_RC" in (tmp_path / "BHD.done").read_text()
    # the history: three launches, steps appended, earlier ones kept; failed .done files moved aside
    seq2 = json.loads((tmp_path / "BHD_SEQ.json").read_text())
    assert len(seq2["launches"]) == 3 and len(seq2["steps"]) > len(seq["steps"]) and seq2["steps"][:len(seq["steps"])] == seq["steps"]
    assert len([f for f in os.listdir(tmp_path) if f.startswith("BHD.done.")]) == 2
    assert not os.path.exists(RL.T1 + "/I10BHD_RR50E1P30_s0")


def test_driver_chain_state_and_awaited_paths():
    assert RUN.chain_state("F:/nope/none.rc") == "missing"
    p = RUN.awaited("C:/Users/Admin/lever3/runs")
    assert "C:/Users/Admin/lever3/runs/BHD_s0/ARM_DONE" in p and "C:/Users/Admin/lever3/runs/BHD_s1/train/ckpt_last.pt" in p and len(p) == 4
    assert RUN.CHAIN_RC == "C:/Users/Admin/deepbank/bhd_chain.rc"


def test_chain_state_reads(tmp_path):
    f = tmp_path / "c.rc"
    for txt, want in (("RC 0\n", "ok"), ("RC 0 \r\n", "ok"), ("RC 1\n", "bad"), ("RC 0\nextra", "bad"), ("", "bad"), ("rc 0", "bad")):
        f.write_text(txt)
        assert RUN.chain_state(str(f)).startswith(want), txt


def test_driver_p0_mismatch_stops_before_any_step(tmp_path, monkeypatch):
    monkeypatch.setattr(RUN, "PREREG_SHA", "0" * 64)
    rc = RUN.main(["--rec-dir", str(tmp_path), "--out-root", str(tmp_path / "o"), "--replay-dir", str(tmp_path / "r")])
    assert rc == 1 and "STOP_P0" in (tmp_path / "BHD.done").read_text()
    seq = json.loads((tmp_path / "BHD_SEQ.json").read_text())
    assert [s["step"] for s in seq["steps"]] == ["P0"] and seq["steps"][0]["pass"] is False


def test_driver_stops_on_low_f_disk_with_a_named_marker(tmp_path, monkeypatch):
    out_root = tmp_path / "out"
    out_root.mkdir()
    monkeypatch.setattr(RUN, "f_free_gib", lambda path=None: 1.5)
    rc = RUN.main(["--rec-dir", str(tmp_path), "--out-root", str(out_root), "--replay-dir", str(tmp_path / "r"), "--wait-mem-s", "5"])
    done = (tmp_path / "BHD.done").read_text()
    assert rc == 1 and "STOP_F_DISK_LOW" in done and "1.50" in done
    assert not os.path.exists(str(out_root / "I10T9r_RR50E1P30_s0"))


def test_driver_relaunch_refuses_a_finished_sequence(tmp_path):
    (tmp_path / "BHD.done").write_text("2026-12-10T00:00:00Z READS_DONE\n")
    with pytest.raises(AssertionError):
        RUN.main(["--rec-dir", str(tmp_path)])
    assert (tmp_path / "BHD.done").read_text().strip().endswith("READS_DONE")


def test_driver_order_and_pins():
    src = open(HERE + "/run_bhd_read.py", encoding="utf-8").read()
    marks = ["p0()\n    rec[\"steps\"].append({\"step\": \"P0\"", "argv_diff(\"argv_diff_start\")", "rolls(CTL_ARMS)", "replays(CTL_ARMS)", '"--c1-only"', "waiting for ARM_DONE", "argv_diff_arms_ready", "rolls(ARMS)", "replays(ARMS)", "dvhat_{arm}", '/bhd_engine.py"', 'read_step("read")',
             'if nm == "HD-LOWERS":', "res = blind_job(kind, mode, k)", 'read_step("read_with_blind")']
    idx = [src.index(m) for m in marks]
    assert idx == sorted(idx), dict(zip(marks, idx))
    assert src.count('if nm == "HD-LOWERS":') == 1 and "not run (primary is not HD-LOWERS)" in src
    assert 'default=11.0' in src and 'default=1.0' in src and 'default=60' in src and "72 * 3600" in src and 'for age in ("aged", "fresh")' in src
    assert '"--max-windows", "20"' in src and "F_FLOOR_GIB = 3.0" in src and len(RUN.BLIND) == 8
    assert {(k, m) for k, m, _ in RUN.BLIND} == {("BHD", "cam"), ("BHD", "off"), ("T9r", "cam"), ("T9r", "off")}


def test_the_prereg_numbers_are_the_code_numbers():
    txt = open(R.PREREG_FILE, encoding="utf-8").read()
    assert "upper CI < -1.0 m, AND D_HD < -F" in txt and "F = 0.248 m" in txt and "r >= 0.25 on both seeds" in txt and "r < 0.05 on both seeds" in txt and "--max-windows 20" in txt
    assert "|diff| <= 0.05 m" in txt and "(-0.5472, -0.5363)" in txt and "B 2000, rng 0" in txt and "141" in txt
    assert (R.BAR, R.F_CARD, R.SPEAKS, R.SILENT, R.C1_TOL, R.B_BOOT) == (1.0, 0.248, 0.25, 0.05, 0.05, 2000)
    assert R.DOSE_D_T9_PRE == [-0.5472, -0.5363]


def test_driver_stops_when_c1_fails_and_never_waits_for_the_arms(tmp_path, monkeypatch):
    runs, chain = tmp_path / "runs", tmp_path / "bhd_chain.rc"
    for a in ("BHD_s0", "BHD_s1"):
        (runs / a / "train").mkdir(parents=True)
        (runs / a / "ARM_DONE").write_text("x")
        (runs / a / "train" / "ckpt_last.pt").write_text("x")
    chain.write_text("RC 0\n")
    args = _seq_args(tmp_path, runs, chain)
    (tmp_path / "C1_T9R.json").write_text(json.dumps({"pass": False, "per_seed_diff_m": [0.3, 0.1]}))
    orig = RUN.G.run_guarded

    def fake(cmd, *a, **k):
        if "--c1-only" in cmd:
            return {"rc": 2, "killed": None, "wall_s": 0.0, "min_free_gib": 99.0, "start_free_gib": 99.0, "waited_s": 0}
        return orig(cmd, *a, **k)
    monkeypatch.setattr(RUN.G, "run_guarded", fake)
    rc = RUN.main(args)
    assert rc == 1 and "STOP_C1_FAILED" in (tmp_path / "BHD.done").read_text()
    seq = json.loads((tmp_path / "BHD_SEQ.json").read_text())
    assert [s for s in seq["steps"] if s["step"] == "c1" and s.get("pass") is False]
    assert not [s for s in seq["steps"] if s["step"].startswith(("roll_BHD", "replay_BHD", "dvhat", "engine", "read", "argv_diff_arms_ready"))]
