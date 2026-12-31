"""test_bsm_read.py -- CPU tests of the PREREG_L2_BSM read (synthetic data, the PORT CHECK on real banked data: the ported read applied to BHD vs T9r reproduces RESULT_BHD.json, plus real-data block / key / C3 checks).  Run the WHOLE file:
  python -I -m pytest -q -p no:cacheprovider --basetemp C:/Users/Admin/deepbank/bsmr_bt test_bsm_read.py        (CUDA_VISIBLE_DEVICES=-1)"""
import hashlib
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = (os.environ.get("BSM_NR") or os.path.dirname(HERE)).replace("\\", "/")
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import bsm_read as R  # noqa: E402
import bsm_roll as RL  # noqa: E402
import run_bsm_read as RUN  # noqa: E402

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


DF_OK = {"D": 0.0, "ci95": [-0.2, 0.2], "per_seed_D": [0.0, 0.0]}      # a fresh clause that is non-inferior (upper end below +F = 0.248)
BS_OK = {"equal": True}                                                  # BS's block check, EQUAL
GOOD_LEVERS = {"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own"}


def NAME(d, ok, **kw):
    """R.name_of with a non-inferior fresh clause unless the test passes its own: the ported tests of the three aged conditions read M-CLEARS / M-NO-EFFECT / M-RAISES as S-LOWERS / S-NO-EFFECT / S-RAISES"""
    kw.setdefault("DF", DF_OK)
    return R.name_of(d, ok, **kw)


def GOOD_LOG(n=60, tf=4):
    """a train log of n lines with the mask counter positive on every line (3,000 steps, one line per 50)"""
    return [{"step": 50 * (i + 1), "ade": 3.0, "along_sup": 0.5, "along_sup_n": 20, "along_sup_tf": tf} for i in range(n)]


# ------------------------------------------------------------------ names, head names, D, S
def test_names_every_name_reachable_and_boundaries():
    n = NAME
    assert n(D(-1.5, -2.0, -1.2, [-1.4, -1.6]), True) == "M-CLEARS"
    assert n(D(-0.2, -0.5, 0.3, [-0.1, -0.3]), True) == "M-NO-EFFECT"
    assert n(D(1.6, 1.2, 2.0, [1.5, 1.7]), True) == "M-RAISES"
    assert n(D(-0.8, -1.6, 0.1, [-0.8, -0.8]), True) == "UNRESOLVED"
    assert n(D(-1.5, -2.0, -1.2, [-1.4, -1.6]), False) == "BLOCKED"
    assert n(D(-1.5, -2.0, -1.0, [-1.4, -1.6]), True) == "UNRESOLVED"            # upper CI exactly -1.0 is not below
    assert n(D(-1.5, -2.0, -1.0001, [-1.4, -1.6]), True) == "M-CLEARS"
    assert n(D(-0.2, -2.0, -1.2, [-0.1, -0.3]), True) == "UNRESOLVED"             # D must be below -F
    assert n(D(-0.248, -2.0, -1.2, [-0.1, -0.3]), True) == "UNRESOLVED"           # exactly -F is not below -F
    assert n(D(-0.2481, -2.0, -1.2, [-0.1, -0.3]), True) == "M-CLEARS"
    assert n(D(-1.5, -2.0, -1.2, [-3.0, 0.0]), True) == "UNRESOLVED"              # both seeds below 0
    assert n(D(-1.5, -2.0, -1.2, [-3.0, 0.1]), True) == "UNRESOLVED"
    assert n(D(1.6, 1.0, 2.0, [1.5, 1.7]), True) == "UNRESOLVED"                  # lower CI exactly +1.0 is not above
    assert n(D(1.6, 1.0001, 2.0, [1.5, 1.7]), True) == "M-RAISES"
    assert n(D(0.0, -1.0, 0.5, [0.0, 0.0]), True) == "UNRESOLVED"
    assert n(D(0.0, -0.5, 1.0, [0.0, 0.0]), True) == "UNRESOLVED"
    assert n(D(0.0, -0.9999, 0.9999, [0.0, 0.0]), True) == "M-NO-EFFECT"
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
    assert NAME(d, True) == "M-CLEARS"
    d0 = R.delta(ctl, ctl, "ex_a")
    assert d0["D"] == 0.0 and d0["ci95"] == [0.0, 0.0]


def test_D_sign_mutant_goes_red():
    bl = synth_blocks()
    ctl, arm = with_arm(bl, 0.0, 1), with_arm(bl, -1.5, 2)
    assert NAME(R.delta(arm, ctl, "ex_a"), True) == "M-CLEARS"
    assert NAME(R.delta(ctl, arm, "ex_a"), True) == "M-RAISES"           # the mutated sign reads the opposite name
    assert R.delta(arm, ctl, "ex_a")["D"] < 0 < R.delta(ctl, arm, "ex_a")["D"]


def test_paired_uses_window_keys_and_validity():
    bl = synth_blocks()
    ctl, arm = with_arm(bl, 0.0, 1), with_arm(bl, -1.0, 2)
    arm[0]["valid"][:5] = False
    d, g, per, ns = R.paired(arm, ctl, "ex_a")
    assert ns[0] == len(bl[0]["keys"]) - 5 and ns[1] == len(bl[1]["keys"])


def test_primary_control_side_is_T9r_not_T6_and_not_BHD(monkeypatch):
    """the primary reads BSM (arm) against T9r (control): the blocks asked for are exactly those kinds; with explicit kinds the function follows them (T6 and BHD swapped in read differently)"""
    asked = []
    bl = synth_blocks()
    blocks = {"BSM": with_arm(bl, -1.5, 2), "T9r": with_arm(bl, 0.0, 1), "T6": with_arm(bl, -0.8, 3), "BHD": with_arm(bl, -0.2, 4)}

    def fake(kind, k):
        asked.append((kind, k))
        return blocks[kind][k]
    D_, bA, bC = R.primary(blk_fn=fake)
    assert sorted(asked) == [("BSM", 0), ("BSM", 1), ("T9r", 0), ("T9r", 1)] and abs(D_["D"] + 1.5) < 0.05
    assert (R.ARM_KIND, R.CTL_KIND) == ("BSM", "T9r")
    D6 = R.primary(ctl_kind="T6", blk_fn=fake)[0]
    assert abs(D6["D"] - D_["D"]) > 0.5                                         # a T6 control reads another number: the swap is visible
    DH = R.primary(ctl_kind="BHD", blk_fn=fake)[0]
    assert abs(DH["D"] - D_["D"]) > 0.1                                         # and so does a BHD control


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
    w = R.wording("M-CLEARS", cam(0.6), off(0.2), D(-1.0, -1.5, -0.8, [-1, -1]))
    assert any("TRAINED with the logged (future-derived) band and route" in x for x in w)
    assert any(x.startswith("camera-carried") for x in w) and not any("needs the band channel" in x for x in w)
    w = R.wording("M-CLEARS", cam(0.5), off(0.6), None)
    assert any("NOT reported as camera-carried" in x for x in w) and any("needs the band channel (causal at evaluation)" in x for x in w)
    w = R.wording("M-CLEARS", None, None, None)
    assert any("BLOCKED" in x and "NOT reported as camera-carried" in x for x in w)
    w = R.wording("M-CLEARS", cam(0.1), off(0.1), D(-1.0, -1.5, -0.8, [-1, -1]))
    assert any("a separated gain remains with the band zeroed" in x for x in w)
    w = R.wording("M-CLEARS", cam(0.1), off(0.1), D(-0.3, -1.5, 0.8, [-1, 1]))
    assert any("no separated gain remains" in x for x in w)
    for nm in ("M-NO-EFFECT", "M-RAISES", "UNRESOLVED", "BLOCKED"):
        assert R.wording(nm, cam(0.9), off(0.9), None) == ["no wording rule applies: the name is not M-CLEARS"]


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
    for nm in ("M-NO-EFFECT", "M-RAISES", "UNRESOLVED", "BLOCKED"):
        calls.clear()
        blind, w = R.blind_section(nm, arm, ctl, kb, blind_fn=fake)
        assert calls == [] and blind == "not run (primary is not M-CLEARS)" and w == ["no wording rule applies: the name is not M-CLEARS"], nm
    blind, w = R.blind_section("M-CLEARS", arm, ctl, kb, blind_fn=fake)
    assert calls == ["cam", "off"] and blind["cam"]["status"] == "READ" and "S" in blind["cam"] and blind["off"]["S"]["S"] is not None
    assert any("TRAINED with the logged" in x for x in w) and len(w) >= 3
    kb_bad = dict(kb, **{"BSMcam_s0": {"equal_to_ctl_aged": False}})
    blind, w = R.blind_section("M-CLEARS", arm, ctl, kb_bad, blind_fn=fake)
    assert blind["cam"]["status"] == "BLOCKED" and any("BLOCKED" in x for x in w)
    blind, w = R.blind_section("M-CLEARS", arm, ctl, kb, blind_fn=lambda m: {"status": "BLOCKED", "why": "x"})
    assert blind["cam"]["status"] == "BLOCKED" and any("NOT reported as camera-carried" in x for x in w)


# ------------------------------------------------------------------ P0
def test_p0_prereg_pin():
    assert R.prereg_pins()["pass"] is True
    assert R.prereg_pins({R.PREREG_FILE: "0" * 64})["pass"] is False                 # a changed expected sha
    p = R.prereg_pins()
    assert p["files"][R.PREREG_FILE]["found"].startswith("8d24c57c") and p["files"][R.PREREG_FILE]["sha_file_value"] == p["files"][R.PREREG_FILE]["found"]
    ok, h, filed = RUN.p0()
    assert ok is True and h == filed and h.startswith("8d24c57c")
    assert RUN.p0(want="0" * 64)[0] is False                                         # the frozen value changed
    assert RUN.p0(sha_file=HERE + "/ARGV_DIFF_absent.sha256")[0] is False


def test_p0_am1_is_pinned_too():
    assert R.PREREG[R.PREREG_AM1_FILE] == "22fa0c27409e37c2e516d00d2dc70104bff7b9363a805af775ecaf40bcfc938d" and R.TREE_BS_MANIFEST.startswith("b9ea2046")
    p = R.prereg_pins()
    assert p["pass"] is True and len(p["files"]) == 3 and p["files"][R.PREREG_AM1_FILE]["found"].startswith("22fa0c27") and p["files"][R.PREREG_BASE_FILE]["found"].startswith("da9f8c0d")
    assert R.prereg_pins({R.PREREG_FILE: R.PREREG[R.PREREG_FILE], R.PREREG_AM1_FILE: "0" * 64})["pass"] is False             # the AM1 frozen value changed
    assert R.prereg_pins(pins=dict(R.PREREG), sha_files={R.PREREG_FILE: R.PREREG_SHA_FILE, R.PREREG_AM1_FILE: HERE + "/absent.sha256"})["pass"] is False
    assert RUN.p0(am1_want="0" * 64)[0] is False and RUN.p0(am1_sha_file=HERE + "/absent.sha256")[0] is False and RUN.p0(am1=HERE + "/absent.md")[0] is False
    assert "b9ea204628c3ad5717d477239295115efafc8c1cecb9c52138400e7aae72f525" in open(R.PREREG_AM1_FILE, encoding="utf-8").read()


def test_p0_base_design_is_pinned_too():
    """PREREG_L2_BSM changes nothing it does not list: the base file (da9f8c0d...) is pinned beside it, in the library and in the driver"""
    assert R.PREREG[R.PREREG_BASE_FILE] == "da9f8c0d5c5e46ad48cca512edff9fbe3849c0947b6d3c7f4153baf43a73652b" and R.PREREG[R.PREREG_FILE] == "8d24c57c06650a5724f262bca35fca5575d417220282527b91c17d1d8187417f"
    assert R.PREREG_BASE_FILE.endswith("/l2/PREREG_L2_BS.md") and R.PREREG_FILE.endswith("/l2/PREREG_L2_BSM.md") and set(R.PREREG_SHA_FILES) == set(R.PREREG)
    assert R.prereg_pins({R.PREREG_FILE: R.PREREG[R.PREREG_FILE], R.PREREG_BASE_FILE: "0" * 64, R.PREREG_AM1_FILE: R.PREREG[R.PREREG_AM1_FILE]})["pass"] is False      # the base's frozen value changed
    bad_sf = dict(R.PREREG_SHA_FILES, **{R.PREREG_BASE_FILE: HERE + "/absent.sha256"})
    assert R.prereg_pins(pins=dict(R.PREREG), sha_files=bad_sf)["pass"] is False                                                 # the base's .sha256 is missing
    assert RUN.p0(base_want="0" * 64)[0] is False and RUN.p0(base_sha_file=HERE + "/absent.sha256")[0] is False and RUN.p0(base=HERE + "/absent.md")[0] is False
    assert RUN.BASE_SHA == R.PREREG[R.PREREG_BASE_FILE] and RUN.PREREG_SHA == R.PREREG[R.PREREG_FILE] and RUN.AM1_SHA == R.PREREG[R.PREREG_AM1_FILE]
    assert "da9f8c0d" in open(R.PREREG_FILE, encoding="utf-8").read() and "22fa0c27" in open(R.PREREG_FILE, encoding="utf-8").read()


def test_p0_sha_file_mismatch(tmp_path):
    f = tmp_path / "x.sha256"
    f.write_text("0" * 64 + " *PREREG_L2_BSM.md\n")
    assert R.prereg_pins(sha_file=str(f))["pass"] is False
    assert RUN.p0(sha_file=str(f))[0] is False
    f.write_text(R.PREREG[R.PREREG_FILE] + " *PREREG_L2_BSM.md\n")
    assert R.prereg_pins(sha_file=str(f))["pass"] is True and RUN.p0(sha_file=str(f))[0] is True


REF = {"pass": True, "D_T9r": {"D": -0.5417969197489176, "ci95": [-0.8278, -0.2846], "per_seed_D": [-0.5472477913848965, -0.536346048112939]}}
MAN_OK, MAN_BAD = {"pass": True, "rc": 0}, {"pass": False, "rc": 1}


def test_c1_eval_pass_and_fail():
    ps, d0 = REF["D_T9r"]["per_seed_D"], REF["D_T9r"]["D"]
    ok = R.c1_eval(D(d0, -0.8, -0.3, list(ps)), REF, MAN_OK, bs=BS_OK)
    assert ok["pass"] is True and ok["tol_m"] == 5e-5 and ok["ref_numbers_equal_prereg_to_4dp"] is True and ok["manifest_equal"] is True and ok["reproduced_to_4dp"] is True
    assert R.c1_eval(D(d0, -0.8, -0.3, list(ps)), REF, MAN_BAD, bs=BS_OK)["pass"] is False                              # the manifest differs: control identity fails
    assert R.c1_eval(D(d0, -0.8, -0.3, list(ps)), REF, None, bs=BS_OK)["pass"] is False                                   # no manifest result is not a pass
    assert R.c1_eval(D(d0, -0.8, -0.3, [ps[0] + 1e-3, ps[1]]), REF, MAN_OK, bs=BS_OK)["pass"] is False                   # D off by 1e-3 on seed 0
    assert R.c1_eval(D(d0, -0.8, -0.3, [ps[0], ps[1] - 1e-3]), REF, MAN_OK, bs=BS_OK)["pass"] is False                   # ... on seed 1
    assert R.c1_eval(D(d0 + 1e-3, -0.8, -0.3, list(ps)), REF, MAN_OK, bs=BS_OK)["pass"] is False                         # ... on the pooled D alone
    assert R.c1_eval(D(d0, -0.8, -0.3, [ps[0] + 4e-5, ps[1] - 4e-5]), REF, MAN_OK, bs=BS_OK)["pass"] is True              # inside 4 decimals
    assert R.c1_eval(D(d0, -0.8, -0.3, [ps[0] + 6e-5, ps[1]]), REF, MAN_OK, bs=BS_OK)["pass"] is False
    assert R.c1_eval(D(-0.5, -0.8, -0.3, [-0.5, -0.5]), REF, MAN_OK, bs=BS_OK)["pass"] is False
    bad_ref = {"pass": True, "D_T9r": {"D": -0.5, "per_seed_D": [-0.6, -0.6]}}
    assert R.c1_eval(D(-0.5, -0.8, -0.3, [-0.6, -0.6]), bad_ref, MAN_OK, bs=BS_OK)["pass"] is False                        # the reference is not the prereg's quoted -0.5472 / -0.5363 / -0.5418
    assert R.c1_eval(D(d0, -0.8, -0.3, list(ps)), dict(REF, **{"pass": False}), MAN_OK, bs=BS_OK)["pass"] is False        # the reference file itself failed
    assert R.c1_eval(D(d0, -0.8, -0.3, [ps[0]]), REF, MAN_OK, bs=BS_OK)["pass"] is False                                  # one seed only
    r = R.c1_eval(D(-0.5, -0.8, -0.3, [-0.5, -0.5]), REF, MAN_OK, bs=BS_OK)
    assert r["per_seed_diff_m"] == pytest.approx([ps[0] * -1 - 0.5, ps[1] * -1 - 0.5]) and r["D_T9r"]["ci95"] == [-0.8, -0.3]
    assert (R.C1_PRE_PER_SEED, R.C1_PRE_D) == ([-0.5472, -0.5363], -0.5418)


def test_c1_t9r_uses_the_read_code_path_with_T9r_against_T6(tmp_path):
    bl = synth_blocks()
    t6 = with_arm(bl, 0.0, 1)
    ps = REF["D_T9r"]["per_seed_D"]
    blocks = {"T9r": with_arm(bl, -0.54, 2), "T6": t6}
    asked = []

    def fake(kind, k):
        asked.append(kind)
        return blocks[kind][k]
    f = tmp_path / "c1ref.json"
    f.write_text(json.dumps(REF))
    r = R.c1_t9r(ref_file=str(f), blk_fn=fake, man=MAN_OK, bs=BS_OK)
    assert sorted(set(asked)) == ["T6", "T9r"] and "D_T9r" in r and r["ref_D_T9r"] == REF["D_T9r"]["D"]
    assert r["pass"] is False                                                     # synthetic blocks do not reproduce the banked -0.5418: the comparison is live
    assert R.c1_t9r(ref_file=str(f), blk_fn=fake, man=MAN_BAD, bs=BS_OK)["pass"] is False
    assert R.C1_REF_FILE.endswith("/bhd/C1_T9R.json") and R.MANIFEST_SCRIPT.endswith("/bs/t9r_manifest.py")


def test_c1_t9r_default_runs_the_manifest_check(monkeypatch):
    """c1_t9r without a supplied manifest result runs the manifest check itself; a failing check makes C1 fail even when D reproduces exactly"""
    Dref = {"D": REF["D_T9r"]["D"], "ci95": [-0.8, -0.3], "per_seed_D": list(REF["D_T9r"]["per_seed_D"])}
    monkeypatch.setattr(R, "primary", lambda *a, **k: (Dref, None, None))
    monkeypatch.setattr(R, "bs_block_check", lambda *a, **k: {"equal": True})
    asked = []
    monkeypatch.setattr(R, "manifest_check", lambda *a, **k: (asked.append(1), MAN_BAD)[1])
    r = R.c1_t9r()
    assert asked == [1] and r["pass"] is False and r["manifest_equal"] is False and r["reproduced_to_4dp"] is True
    monkeypatch.setattr(R, "manifest_check", lambda *a, **k: (asked.append(1), MAN_OK)[1])
    r = R.c1_t9r()
    assert r["pass"] is True and len(asked) == 2


def test_manifest_check_is_a_subprocess_and_rc_zero_only():
    seen = []

    def runner(rc, out="x"):
        def f(cmd):
            seen.append(cmd)
            return rc, out
        return f
    ok = R.manifest_check(runner=runner(0, "T9r EQUAL"))
    assert ok["pass"] is True and ok["rc"] == 0 and seen[0][1] == "-I" and seen[0][-1] == "check" and seen[0][2].endswith("/bs/t9r_manifest.py")
    assert R.manifest_check(runner=runner(1, "T9r DIFFER"))["pass"] is False and R.manifest_check(runner=runner(2))["pass"] is False
    assert R.manifest_check(runner=lambda cmd: (_ for _ in ()).throw(OSError("no python")))["pass"] is False      # a crashed run is a failure
    assert R.manifest_check(script=HERE + "/absent_manifest.py")["pass"] is False                                  # a missing script exits non-zero


def test_manifest_check_on_the_real_frozen_control():
    r = R.manifest_check()
    assert r["pass"] is True and r["rc"] == 0 and "EQUAL" in r["stdout_tail"], r


def test_c1_on_the_real_banked_data_reproduces_the_bhd_c1():
    """the read's own code path (T9r vs T6's banked dumps) against next_recov/bhd/C1_T9R.json to 4 decimals (the manifest is stubbed here; the real check is its own test)"""
    need_mem()
    r = R.c1_t9r(man=MAN_OK, bs=BS_OK)
    assert r["pass"] is True and r["reproduced_to_4dp"] is True and max(abs(x) for x in r["per_seed_diff_m"]) < 5e-5 and abs(r["pooled_D_diff_m"]) < 5e-5, r
    assert [round(x, 4) for x in r["D_T9r"]["per_seed_D"]] == [-0.5472, -0.5363] and round(r["D_T9r"]["D"], 4) == -0.5418


def test_controls_gate_the_name():
    ok = {"pass": True}
    base = {k: ok for k in R.REQUIRED_CONTROLS}
    assert R.controls_ok(base) is True and R.REQUIRED_CONTROLS == ("P0", "C1", "C2", "C3", "C4", "C5")
    for k in R.REQUIRED_CONTROLS:
        assert R.controls_ok(dict(base, **{k: {"pass": False}})) is False, k
        assert R.controls_ok({a: b for a, b in base.items() if a != k}) is False, k
    assert R.controls_ok(dict(base, C1={"pass": "yes"})) is False


def test_port_check_reproduces_RESULT_BHD():
    """the ported read applied to BHD (arm) vs T9r (control), read in place from next_recov/bhd, reproduces RESULT_BHD.json D_HD, its CI and the per-seed D exactly (1e-9)"""
    need_mem()
    ref = json.load(open(R.BHD_DIR + "/RESULT_BHD.json", encoding="utf-8"))["D_HD"]
    d, bA, bC = R.primary("BHD", "T9r")
    assert abs(d["D"] - ref["D"]) <= 1e-9 and abs(d["D"] - 0.014619296509236346) <= 1e-9
    assert all(abs(a - b) <= 1e-9 for a, b in zip(d["ci95"], ref["ci95"])) and all(abs(a - b) <= 1e-9 for a, b in zip(d["per_seed_D"], ref["per_seed_D"]))
    assert d["n_windows_per_seed"] == ref["n_windows_per_seed"] and d["n_episodes"] == ref["n_episodes"] == 141
    assert NAME(d, True) == "M-NO-EFFECT"                                    # B-hd's numbers under this prereg's table
    dswap, _, _ = R.primary("T9r", "BHD")
    assert abs(dswap["D"] + d["D"]) <= 1e-9                                      # the swapped sides read the opposite sign
    json.dump({"D_hd_port": d, "RESULT_BHD_D_HD": ref, "max_abs_diff": max(abs(d["D"] - ref["D"]), *[abs(a - b) for a, b in zip(d["ci95"], ref["ci95"])], *[abs(a - b) for a, b in zip(d["per_seed_D"], ref["per_seed_D"])])},
              open(HERE + "/PORT_CHECK_BHD.json", "w"), indent=1)


def test_port_check_cross_track_and_beside_on_bhd():
    need_mem()
    ref = json.load(open(R.BHD_DIR + "/RESULT_BHD.json", encoding="utf-8"))["beside_names_nothing"]
    _, bA, bC = R.primary("BHD", "T9r")
    x = R.delta(bA, bC, "ex_c")
    r = ref["cross_track_delta_BHD_minus_T9r"]
    assert abs(x["D"] - r["D"]) <= 1e-9 and all(abs(a - b) <= 1e-9 for a, b in zip(x["ci95"], r["ci95"]))
    t6 = R.delta(bA, [R.blk("T6", k) for k in (0, 1)], "ex_a")
    assert abs(t6["D"] - ref["BHD_minus_T6_along_excess"]["D"]) <= 1e-9
    sp = R.t9r_seed_spread(bC, None)
    assert abs(sp["abs_diff_between_seeds_m"] - ref["T9r_seed_spread"]["abs_diff_between_seeds_m"]) <= 1e-9
    c4 = R.c4_keys("BHD", "T9r", "T6", blind=False)                              # the same key check on the real banked dumps
    assert c4["pass"] is True


def test_secondary_ratio_reproduces_the_L2B_diagnostic_and_the_BHD_read():
    """r_K on the banked L2B dv_hat runs reads 0.0143 / 0.0101; the ported secondary_read(kind=BHD) on next_recov/bhd reproduces RESULT_BHD's r"""
    rs = []
    for k in (0, 1):
        d = json.load(open(f"{R.NR}/l2b/diag/DVHAT_L2B_s{k}.json", encoding="utf-8"))
        dv = np.load(f"{R.NR}/l2b/replay/REC_L2B_s{k}.npz")["dv"]
        rs.append(R.ratio_of(d["abs_p50"], dv))
    assert [round(x, 4) for x in rs] == [0.0143, 0.0101] and R.head_name(rs) == "HEAD-SILENT"
    assert R.ratio_of(1.0, np.zeros(5)) != R.ratio_of(1.0, np.zeros(5))           # NaN: the median gap is 0
    ref = json.load(open(R.BHD_DIR + "/RESULT_BHD.json", encoding="utf-8"))["secondary"]
    s = R.secondary_read(R.BHD_DIR + "/diag", R.BHD_REPLAY, kind="BHD")
    assert s["head_name"] == ref["head_name"] == "HEAD-SILENT" and all(abs(a - b) <= 1e-12 for a, b in zip(s["r"], ref["r"])) and [round(x, 4) for x in s["r"]] == [0.0187, 0.0213]


def test_secondary_read_on_files(tmp_path):
    diag, rep = tmp_path / "diag", tmp_path / "replay"
    diag.mkdir()
    rep.mkdir()
    for k, p50 in ((0, 0.4), (1, 0.5)):
        np.savez(rep / f"REC_BSM_s{k}.npz", dv=np.full(11, 1.0 + 0.0 * k), ci=np.arange(11))
        (diag / f"DVHAT_BSM_s{k}.json").write_text(json.dumps({"rc": 0, "n_calls": 36, "n_values": 1080, "max_windows_clips": 20, "abs_p50": p50, "mean": 0.2, "abs_p90": 0.9}))
    s = R.secondary_read(str(diag), str(rep))
    assert s["r"] == [0.4, 0.5] and s["head_name"] == "HEAD-SPEAKS"
    (diag / "DVHAT_BSM_s1.json").write_text(json.dumps({"rc": 3, "n_calls": 0, "max_windows_clips": 20, "abs_p50": 0.5}))
    assert R.secondary_read(str(diag), str(rep))["head_name"] == "NOT-READ"           # a failed dv_hat run is not read as a head name
    (diag / "DVHAT_BSM_s1.json").write_text(json.dumps({"rc": 0, "n_calls": 36, "max_windows_clips": 7, "abs_p50": 0.5}))
    assert R.secondary_read(str(diag), str(rep))["head_name"] == "NOT-READ"           # not the 20 clips of the prereg
    assert R.secondary_read(str(tmp_path / "nope"), str(rep))["head_name"] == "NOT-READ"
    sg = R.dvhat_sign_beside({"arms": {"BSM_s0": {"mean_dv_hat": 0.1, "mean_dv": -0.5}, "BSM_s1": {"mean_dv_hat": 0.1, "mean_dv": 0.5}}})
    assert sg["BSM_s0"]["same_sign"] is True and sg["BSM_s1"]["same_sign"] is False


def test_t9r_seed_spread_beside():
    bl = synth_blocks()
    t = with_arm(bl, -0.5, 4)
    r = R.t9r_seed_spread(t, D(-0.5, -0.8, -0.2, [-0.6, -0.4]))
    assert r["abs_diff_between_seeds_m"] == abs(r["per_seed_mean_along_excess_m"][0] - r["per_seed_mean_along_excess_m"][1]) and abs(r["abs_diff_per_seed_D_m"] - 0.2) < 1e-12


def test_trunk_cost_beside_on_synthetic_logs(tmp_path):
    for arm, base in (("BSM", 3.0), ("BHD", 2.0)):
        for k in (0, 1):
            d = tmp_path / f"{arm}_s{k}" / "train"
            d.mkdir(parents=True)
            rows = [{"step": s, "ade": 100.0, "lon": 100.0, "total": 100.0} for s in range(10, 60 * 10, 10)]
            rows[-50:] = [{"step": 1000 + i, "ade": base + k, "lon": base * 2, "total": base * 3, **({"along_sup": 0.25 + i * 0.0} if arm == "BSM" else {})} for i in range(50)]
            write_log(str(d / "train_log.jsonl"), rows)
    r = R.trunk_cost(str(tmp_path))
    s1 = r["per_seed"]["s1"]
    assert s1["BSM"]["ade"] == 4.0 and s1["BHD"]["ade"] == 3.0 and s1["diff_BSM_minus_BHD"]["ade"] == 1.0 and s1["diff_BSM_minus_BHD"]["total"] == 3.0
    assert s1["n_lines"] == {"BSM": 50, "BHD": 50} and s1["along_sup_last_step"] == 0.25 and r["n_last"] == 50 and r["per_seed"]["s0"]["BHD"]["lon"] == 4.0
    r2 = R.trunk_cost(R.RUNS, arm="BHD", ref="T9")                                   # on real logs: BHD vs T9 (no along_sup in either)
    assert r2["per_seed"]["s0"]["n_lines"] == {"BHD": 50, "T9": 50} and r2["per_seed"]["s0"]["along_sup_last_step"] is None and r2["per_seed"]["s0"]["BHD"]["ade"] > 0


def test_argv_rule_green_on_every_rollout():
    res = RL.verify()
    assert len(res) == 16 and all(v["PASS"] for v in res.values()), {k: v["violations"] for k, v in res.items() if not v["PASS"]}
    for k in (0, 1):
        for age in ("aged", "fresh"):
            t9r, bs = RL.t9r_disk_argv(age, k), RL.primary_argv(f"BSM_s{k}", age)                    # the reused control's argv ON DISK
            assert len(t9r) == len(bs)
            ch = {t9r[i - 1] for i in range(len(t9r)) if t9r[i] != bs[i]}
            assert ch == {"--ckpt", "--tag", "--out-dir", "--dump-ticks", "--readout-log", "--rule-log"}, ch
            assert t9r[t9r.index("--ckpt") + 1].endswith(f"/T9_s{k}/train/ckpt_last.pt") and bs[bs.index("--ckpt") + 1].endswith(f"/BSM_s{k}/train/ckpt_last.pt")
            assert t9r[t9r.index("--tree") + 1] == bs[bs.index("--tree") + 1] == RL.READ_TREE
            assert "I10BSM_" in bs[bs.index("--tag") + 1]
            assert bs[bs.index("--out-dir") + 1].startswith(HERE + "/out/t1/I10BSM_") and t9r[t9r.index("--out-dir") + 1].startswith(R.BHD_T1 + "/I10T9r_")


def test_run_primary_never_rolls_the_reused_control(monkeypatch):
    import subprocess

    def no_roll(*a, **k):
        raise AssertionError("a rollout subprocess was started for the reused control")
    monkeypatch.setattr(subprocess, "run", no_roll)                                # a mutant that lost the refusal must fail here, not start a rollout
    for arm in ("T9r_s0", "T9r_s1"):
        with pytest.raises(SystemExit) as e:
            RL.run_primary(arm, "aged")
        assert "REFUSED" in str(e.value) and "reused" in str(e.value)
    assert not os.path.exists(HERE + "/out/t1/I10T9r_RR50E1P30_s0")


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
    ok = RL.primary_argv("BSM_s0", "aged")
    assert RL.diff_primary("BSM_s0", "aged", ok)["PASS"] is True
    mut = list(ok)
    mut[mut.index("--kappa-max") + 1] = "0.3"
    assert RL.diff_primary("BSM_s0", "aged", mut)["PASS"] is False
    assert RL.diff_primary("BSM_s0", "aged", ok + ["--along-head", "on"])["PASS"] is False           # an extra flag
    assert RL.diff_primary("BSM_s0", "aged", ok[:-1])["PASS"] is False                                 # a dropped token
    mut = list(ok)
    mut[mut.index("--tree") + 1] = "F:/TanitAD-scratch/rollhist/read/tree"                             # the old read tree is not the B-hd tree
    assert RL.diff_primary("BSM_s0", "aged", mut)["PASS"] is False
    mut = list(ok)
    mut[mut.index("--scene") + 1] = "frozen"
    assert RL.diff_primary("BSM_s0", "aged", mut)["PASS"] is False
    mut = list(ok)
    mut[mut.index("--replan-steps") + 1] = "5"
    assert RL.diff_primary("BSM_s0", "aged", mut)["PASS"] is False
    mut = list(ok)
    mut[mut.index("--ckpt") + 1] = RL.RUNS + "/T6_s0/train/ckpt_last.pt"                              # BSM arm run on T6's checkpoint: allowed against T9r (ckpt may differ)
    assert RL.diff_primary("BSM_s0", "aged", mut)["PASS"] is True
    # T9r: the checkpoint must be T9's
    t9 = RL.primary_argv("T9r_s0", "aged")
    assert RL.diff_primary("T9r_s0", "aged", t9)["PASS"] is True
    mut = list(t9)
    mut[mut.index("--ckpt") + 1] = RL.RUNS + "/T6_s0/train/ckpt_last.pt"
    assert RL.diff_primary("T9r_s0", "aged", mut)["PASS"] is False
    mut = list(t9)
    mut[mut.index("--ckpt") + 1] = RL.RUNS + "/BSM_s0/train/ckpt_last.pt"
    assert RL.diff_primary("T9r_s0", "aged", mut)["PASS"] is False
    mut = list(t9)
    mut[mut.index("--tree") + 1] = "F:/TanitAD-scratch/rollhist/read/tree"
    assert RL.diff_primary("T9r_s0", "aged", mut)["PASS"] is False
    # blind
    cam = RL.blind_argv("BSM", "cam", 0)
    assert RL.diff_blind("BSM", "cam", 0, cam)["PASS"] is True
    two = list(cam)
    two[two.index("--limit") + 1] = "off"
    assert RL.diff_blind("BSM", "cam", 0, two)["PASS"] is False
    wrong = list(cam)
    wrong[wrong.index("--scene") + 1] = "logged"
    assert RL.diff_blind("BSM", "cam", 0, wrong)["PASS"] is False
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


def _write_argv_tree(root, mutate_bs=None, drop=None, t9r_root=None):
    for k in (0, 1):
        for age in ("aged", "fresh"):
            for kind in ("T9r", "BSM"):
                if drop == (kind, age, k):
                    continue
                a = RL.primary_argv(f"{kind}_s{k}", age)
                if kind == "BSM" and mutate_bs and mutate_bs[0] == (age, k):
                    a = mutate_bs[1](list(a))
                d = f"{(t9r_root or root) if kind == 'T9r' else root}/{RL.run_key(kind, age, k)}"
                os.makedirs(d, exist_ok=True)
                open(d + "/argv.txt", "w", encoding="utf-8").write("\n".join(a) + "\n")


def test_c5_from_the_argv_files_on_disk(tmp_path):
    root, troot = str(tmp_path / "t1"), str(tmp_path / "t9r")
    _write_argv_tree(root, t9r_root=troot)
    r = RL.c5_from_disk(root, troot)
    assert r["pass"] is True and len(r["rollouts"]) == 4

    def bad_kappa(a):
        a[a.index("--kappa-max") + 1] = "0.3"
        return a
    root2, troot2 = str(tmp_path / "t2"), str(tmp_path / "t2r")
    _write_argv_tree(root2, mutate_bs=(("aged", 1), bad_kappa), t9r_root=troot2)
    r2 = RL.c5_from_disk(root2, troot2)
    assert r2["pass"] is False and r2["rollouts"]["aged_s1"]["PASS"] is False and r2["rollouts"]["aged_s0"]["PASS"] is True
    root3, troot3 = str(tmp_path / "t3"), str(tmp_path / "t3r")
    _write_argv_tree(root3, drop=("BSM", "fresh", 0), t9r_root=troot3)
    assert RL.c5_from_disk(root3, troot3)["pass"] is False                                # a missing argv file is a failure
    assert RL.c5_from_disk(str(tmp_path / "absent"), troot)["pass"] is False
    assert RL.c5_from_disk(root, str(tmp_path / "absent"))["pass"] is False                # ... also on the control side

    def extra(a):
        return a + ["--along-head", "on"]
    root4, troot4 = str(tmp_path / "t4"), str(tmp_path / "t4r")
    _write_argv_tree(root4, mutate_bs=(("fresh", 0), extra), t9r_root=troot4)
    assert RL.c5_from_disk(root4, troot4)["pass"] is False
    assert RL.c5_from_disk.__defaults__[1] is None and RL.T9R_T1 == R.BHD_T1                # the default control root is the reused T9r folder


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
    assert R.c4_keys("BSM", "T9r", "T6", blind=False)["pass"] is True
    ks[("BSM", "fresh", 1)] = {(1, 2)}
    c = R.c4_keys("BSM", "T9r", "T6", blind=False)
    assert c["pass"] is False and c["primary"]["fresh_s1"]["n_only_ctl"] == 1
    ks.pop(("BSM", "fresh", 1))
    ks[("BSM", "aged", 0)] = {(1, 2), (3, 4), (9, 9)}
    assert R.c4_keys("BSM", "T9r", "T6", blind=False)["pass"] is False
    ks.pop(("BSM", "aged", 0))
    ks[("T6", "aged", 0)] = {(1, 2), (5, 6)}                                      # equal to T9r but not to T6: also a failure
    c = R.c4_keys("BSM", "T9r", "T6", blind=False)
    assert c["pass"] is False and c["primary"]["aged_s0"]["equal_to_ctl"] is True and c["primary"]["aged_s0"]["equal_to_T6"] is False
    ks.pop(("T6", "aged", 0))
    ks[("T9rcam", "aged", 1)] = {(1, 2)}
    cb = R.c4_keys("BSM", "T9r", "T6", blind=True)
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


def good_asup(arm="BSM_s0", sha="abc123"):
    return {"schema": "bs-asup-v1", "arm": arm, "selfcheck_sha256": sha, "mode": "real", "w": 1.0, "windows": "swap",
            "probe": {"n_rows": 64, "n_swapped": 26, "n_ok_rows": 26, "term": 0.9, "term_logged": True, "total_minus_total_without": 0.9, "n_swapped_dv_tgt_nonzero": 26,
                      "head_grad_term_only": 3.1, "n_head_params_zero_grad": 0, "control_prior_grad": 0.0, "control_head_o2_grad": 0.0, "zero_mask_term": 0.0, "zero_mask_head_grad": 0.0},
            "label_check": {"source": R.ASUP_LABEL_SOURCE, "n": 520, "max_abs_diff": 3e-7, "mean_dv_tgt": 0.4, "median_abs_dv_tgt": 0.3}}


def test_c2_asup_probe_recomputed_every_bar():
    assert R.asup_problems(good_asup(), "BSM_s0", "abc123") == []
    P = lambda **kw: R.asup_problems(dict(good_asup(), probe=dict(good_asup()["probe"], **kw)), "BSM_s0", "abc123")  # noqa: E731
    L = lambda **kw: R.asup_problems(dict(good_asup(), label_check=dict(good_asup()["label_check"], **kw)), "BSM_s0", "abc123")  # noqa: E731
    assert R.asup_problems(None, "BSM_s0", "abc123") and R.asup_problems({}, "BSM_s0", "abc123")
    assert R.asup_problems(good_asup(), "BSM_s1", "abc123") and R.asup_problems(good_asup(), "BSM_s0", "other")           # arm / selfcheck binding
    assert R.asup_problems(good_asup(), "BSM_s0", None)
    assert R.asup_problems(dict(good_asup(), schema="x"), "BSM_s0", "abc123") and R.asup_problems(dict(good_asup(), mode="synthetic"), "BSM_s0", "abc123")
    assert R.asup_problems(dict(good_asup(), w=0.5), "BSM_s0", "abc123") and R.asup_problems(dict(good_asup(), windows="all"), "BSM_s0", "abc123")
    assert P(term=0.0) and P(term=float("nan")) and P(term=-1.0) and P(term_logged=False) and P(n_swapped=0) and P(n_ok_rows=27) and P(n_swapped_dv_tgt_nonzero=0)
    assert P(total_minus_total_without=0.5) and P(head_grad_term_only=0.0) and P(n_head_params_zero_grad=1)
    for key in ("control_prior_grad", "control_head_o2_grad", "zero_mask_term", "zero_mask_head_grad"):
        assert P(**{key: 1e-12}), key                                           # the zero controls must read EXACTLY 0.0
        assert P(**{key: None}), key
    assert L(n=0) and L(max_abs_diff=1.1e-5) and not L(max_abs_diff=1e-5) and L(mean_dv_tgt=float("nan")) and L(source="x")
    assert R.asup_problems(dict(good_asup(), probe=None), "BSM_s0", "abc123") and R.asup_problems({k: v for k, v in good_asup().items() if k != "label_check"}, "BSM_s0", "abc123")
    assert (R.BSM_W, R.BSM_K, R.BSM_CODE, R.ASUP_LABEL_TOL) == (1.0, "swap", "own", 1e-5)
    assert R.asup_problems(dict(good_asup(), w=4.0), "BSM_s0", "abc123")                 # an arm probed at W 1.0 (B-s) is not a BSM arm


def test_c2_on_a_real_selfcheck_without_the_probe_fails():
    sc = json.load(open("C:/Users/Admin/lever3/runs/T9_s0/train/selfcheck.json", encoding="utf-8"))
    assert R.c2_probe(sc)["pass"] is False


def test_c2_check_paths(tmp_path):
    import hashlib as hl
    for a in ("BSM_s0", "BSM_s1"):
        d = tmp_path / a / "selfcheck"
        d.mkdir(parents=True)
        (d / "selfcheck.json").write_text(json.dumps(GOOD_SC))
        sha = hl.sha256((d / "selfcheck.json").read_bytes()).hexdigest()
        (d / "asup_bs.json").write_text(json.dumps(good_asup(a, sha)))
    assert R.c2_check(str(tmp_path))["pass"] is True
    (tmp_path / "BSM_s1" / "selfcheck" / "selfcheck.json").write_text(json.dumps(dict(GOOD_SC, along_head_probe=dict(GOOD_PROBE, control_prior_grad=0.1))))
    assert R.c2_check(str(tmp_path))["pass"] is False                               # a bad head probe (and the asup record no longer bound to the changed selfcheck)
    (tmp_path / "BSM_s1" / "selfcheck" / "selfcheck.json").write_text(json.dumps(dict(GOOD_SC, rewritten=1)))
    r = R.c2_check(str(tmp_path))
    assert r["pass"] is False and any("selfcheck_sha256" in x for x in r["arms"]["BSM_s1"]["problems"])        # the asup record must be bound to THIS selfcheck by sha256
    import hashlib
    d = tmp_path / "BSM_s1" / "selfcheck"
    sha = hashlib.sha256((d / "selfcheck.json").read_bytes()).hexdigest()
    (d / "asup_bs.json").write_text(json.dumps(good_asup("BSM_s1", sha)))
    assert R.c2_check(str(tmp_path))["pass"] is True
    (d / "asup_bs.json").unlink()
    r = R.c2_check(str(tmp_path))
    assert r["pass"] is False and any("no along_sup probe record" in x for x in r["arms"]["BSM_s1"]["problems"])   # head probe alone is not C2 for B-s
    assert R.c2_check(str(tmp_path / "absent"))["pass"] is False


def test_c2_on_the_banked_BHD_selfcheck_fails_for_the_missing_asup_probe():
    """built-in negative control: B-hd's real selfcheck carries a PASSING along_head_probe but no along_sup probe: the B-s C2 must fail on it"""
    r = R.c2_check(R.RUNS, arms=("BHD_s0", "BHD_s1"))
    assert r["pass"] is False
    for a, row in r["arms"].items():
        assert row["asup_problems"] and any("no along_sup probe record" in x for x in row["problems"]), (a, row["problems"])
    assert R.c2_probe(json.load(open(R.selfcheck_path("BHD_s0"), encoding="utf-8")))["pass"] is True              # the head half alone passes on BHD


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


def write_log(path, lines):
    open(path, "w", encoding="utf-8").write("".join(json.dumps(x) + "\n" for x in lines))


def test_c3_along_sup_log_rules(tmp_path):
    f = str(tmp_path / "log.jsonl")
    good = GOOD_LOG()
    write_log(f, good)
    assert R.along_sup_log_problems(f) == []
    write_log(f, good + [{"step": 200, "ade": 3.0, "along_sup": 0.0, "along_sup_n": 0}])
    assert R.along_sup_log_problems(f) == []                                      # an interval with no swapped row reads exactly 0.0 and 0 rows: not a failure
    for bad in ({"step": 99, "along_sup": float("nan"), "along_sup_n": 5}, {"step": 99, "along_sup": float("inf"), "along_sup_n": 5}, {"step": 99, "along_sup": -0.1, "along_sup_n": 5},
                {"step": 99, "along_sup": "0.4", "along_sup_n": 5}, {"step": 99, "along_sup_n": 5}):
        write_log(f, good + [bad])
        assert R.along_sup_log_problems(f), bad
    write_log(f, [{"step": s, "along_sup": 0.5, "along_sup_n": 0} for s in (50, 100)])
    assert any("saw a row" in x for x in R.along_sup_log_problems(f))              # along_sup_n 0 on every line
    write_log(f, [{"step": s, "ade": 3.0} for s in (50, 100)])
    assert any("no `along_sup` value" in x for x in R.along_sup_log_problems(f))   # B-hd's log shape
    assert R.along_sup_log_problems(str(tmp_path / "absent.jsonl"))


def test_c3_run_green_on_a_synthetic_arm_and_red_on_each_missing_piece(tmp_path):
    need_mem()
    runs = tmp_path / "runs"
    for a in ("BSM_s0",):
        (runs / a / "train").mkdir(parents=True)
        make_ckpt(str(runs / a / "train" / "ckpt_last.pt"))
        write_log(str(runs / a / "train" / "train_log.jsonl"), GOOD_LOG())
        open(runs / a / "train" / "summary.json", "w").write(json.dumps({"levers": {"along_sup": GOOD_LEVERS}}))
    r = R.c3_run(str(runs), "BSM_s0")
    assert r["pass"] is True and not r["along_sup_log_problems"] and not r["along_sup_lever_problems"], r
    write_log(str(runs / "BSM_s0" / "train" / "train_log.jsonl"), [{"step": 50, "ade": 3.0}])
    r = R.c3_run(str(runs), "BSM_s0")
    assert r["pass"] is False and r["along_sup_log_problems"] and not r["along_sup_lever_problems"]               # ckpt fine, log fails
    write_log(str(runs / "BSM_s0" / "train" / "train_log.jsonl"), GOOD_LOG())
    open(runs / "BSM_s0" / "train" / "summary.json", "w").write(json.dumps({"levers": {}}))
    assert R.c3_run(str(runs), "BSM_s0")["pass"] is False
    assert R.c3_check(str(runs), arms=("BSM_s0", "BSM_s1"))["pass"] is False                                       # an absent arm is a failure


def test_c3_on_the_banked_BHD_run_folder_fails_for_the_missing_along_sup():
    """built-in negative control: B-hd's real run folder has a healthy head (strict load, non-zero weight, optimiser state) but no along_sup keys: the B-s C3 must FAIL on it"""
    need_mem()
    for arm in ("BHD_s0", "BHD_s1"):
        r = R.c3_run(R.RUNS, arm)
        assert r["strict_load_ok"] is True and r["map_verified"] is True and not r["head_params_without_state"], r         # the head half is green
        assert r["pass"] is False and r["along_sup_log_problems"] and r["along_sup_lever_problems"], (arm, r["problems"])
    assert R.c3_check(R.RUNS, arms=("BHD_s0", "BHD_s1"))["pass"] is False


# ------------------------------------------------------------------ fresh guard
def _cell(D_, lo, hi, per, F, verdict, straddle=None):
    return {"D": D_, "interval": [lo, hi], "per_seed": per, "F": F, "verdict": verdict, "straddle_sign_verdict": straddle}


def _beside(cells, strat_family="NOT-SEPARATED", strat_cells=None):
    return {"frozen_decide": {R.FRESH_PAIR: {"cells": cells, "families": {"LONGITUDINAL": "NOT-SEPARATED"}}},
            "aged_engine": {"fresh_strategic_families": {R.FRESH_PAIR: strat_family}, "fresh_strategic_cells": {R.FRESH_PAIR: strat_cells}}}


def test_fresh_guard_lists_every_separated_worse_cell_with_value_and_interval():
    assert R.FRESH_PAIR == "fresh:BSM_minus_T9r"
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


def test_engine_is_the_bhd_engine_with_the_arm_renamed_and_the_bs_pair_added():
    """the BSM - T9r part is the B-hd engine with the arm renamed; the BSM - BS pair is the only addition and is read only on an EQUAL block check"""
    src = open(HERE + "/bsm_engine.py", encoding="utf-8").read()
    assert 'KINDS = ("T9r", "BSM") + (("BS",) if BS_ON else ())' in src and 'f"{age}:BSM_minus_T9r", LR.run("BSM", age), LR.run("T9r", age)' in src
    assert 'f"{age}:BSM_minus_BS", LR.run("BSM", age), LR.run("BS", age)' in src and "if BS_ON:" in src
    assert "sp = f\"I10{LR.run('T9r', age)}\"" in src and 'ROOT = {"T9r": NR + "/bhd/out/t1", "BSM": HERE + "/out/t1", "BS": NR + "/bsr/out/t1"}' in src
    assert 'C.ARMS = ("T9r_s0", "T9r_s1", "BSM_s0", "BSM_s1") + (("BS_s0", "BS_s1") if BS_ON else ())' in src
    assert 'BS_ON = bool(bs_pair_on() and "--no-bs" not in sys.argv)' in src
    a = open(R.NR + "/bhd/bhd_engine.py", encoding="utf-8").read().splitlines()                 # every line of the B-hd engine survives with the arm renamed, or is one of the listed lines
    b = set(src.replace("BSM", "BHD").replace("bsm_engine", "bhd_engine").splitlines())
    gone = [x for x in a if x not in b]
    for x in gone:
        assert x.startswith(("T9r (re-rolled control)", "usage:", "KINDS = ", "C.ARMS = ", "ROOT = {", "NR = ", '    return [(f"{age}:BHD_minus_T9r"', "                        pa = {", "        pa = {", "        pf = {", "    out = {\"start_utc\"")) or "junctions (no copies)" in x, x
    assert len(gone) <= 14, gone


def test_engine_reads_the_bs_pair_only_when_the_block_check_is_equal(tmp_path):
    import importlib.util
    f = tmp_path / "BS_BLOCK_CHECK.json"
    spec = importlib.util.spec_from_file_location("bsm_engine_t", HERE + "/bsm_engine.py")
    src = open(HERE + "/bsm_engine.py", encoding="utf-8").read()
    ns = {}
    exec(compile(src[src.index("def bs_pair_on"):src.index("BS_ON = ")], "bs_pair_on", "exec"), {"json": json, "HERE": str(tmp_path)}, ns)
    on = ns["bs_pair_on"]
    assert on(str(f)) is False                                                                  # no record = off
    f.write_text(json.dumps({"equal": False}))
    assert on(str(f)) is False
    f.write_text("{not json")
    assert on(str(f)) is False
    f.write_text(json.dumps({"equal": "EQUAL"}))
    assert on(str(f)) is False                                                                  # only the boolean True
    f.write_text(json.dumps({"equal": True}))
    assert on(str(f)) is True
    assert spec is not None


def test_dvhat_replay_is_the_l2b_diagnostic_unchanged():
    h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
    assert h(HERE + "/diag/dvhat_replay.py") == h(R.NR + "/bhd/diag/dvhat_replay.py") == h(R.NR + "/l2b/diag/dvhat_replay.py") == "d4e3b819d60d6030d68421752a205a94cf5130330c6c975fd6ba8cd73476fb9d"


@pytest.fixture(autouse=True)
def fast_gate(monkeypatch):
    """the driver's commit gate sleeps 60 s between two readings: the tests replace the wait (the gate itself is read7/r7_gate.py, tested there)"""
    monkeypatch.setattr(RUN.G, "wait_free", lambda *a, **k: (99.0, 0))


def _seq_args(tmp_path, runs, chain, extra=()):
    out_root, rep = tmp_path / "out", tmp_path / "replay"
    out_root.mkdir(exist_ok=True)
    rep.mkdir(exist_ok=True)
    (tmp_path / "C1_BSM.json").write_text(json.dumps({"pass": True}))          # C1 needs no BSM data: already passing (skipped by the driver)
    return ["--runs", str(runs), "--wait-arm-s", "1", "--wait-mem-s", "5", "--poll-s", "0.2", "--rec-dir", str(tmp_path), "--out-root", str(out_root), "--replay-dir", str(rep), "--chain-rc", str(chain)] + list(extra)


def test_driver_refuses_to_roll_bs_without_both_arm_done_and_the_chain(tmp_path):
    def real_rollouts():
        return sorted((r, f, os.path.getmtime(os.path.join(r, f))) for r, _, fs in os.walk(RL.T1) for f in fs)
    before = real_rollouts()
    runs, chain = tmp_path / "runs", tmp_path / "bsm_chain.rc"
    for a in ("BSM_s0", "BSM_s1"):
        (runs / a / "train").mkdir(parents=True)
    (runs / "BSM_s0" / "ARM_DONE").write_text("x")
    (runs / "BSM_s0" / "train" / "ckpt_last.pt").write_text("x")             # s1 has neither
    args = _seq_args(tmp_path, runs, chain)
    rc = RUN.main(args)
    done = (tmp_path / "BSM.done").read_text().replace("\\", "/")
    assert rc == 1 and "STOP_WAITED_OUT_ARMS" in done and "BSM_s1/ARM_DONE" in done and "bsm_chain.rc" in done
    seq = json.loads((tmp_path / "BSM_SEQ.json").read_text())
    assert not [s for s in seq["steps"] if s["step"].startswith(("roll_BS", "replay_BS", "dvhat", "blind", "engine", "read"))]
    assert [s for s in seq["steps"] if s["step"] == "P0" and s["pass"]] and [s for s in seq["steps"] if s["step"] == "argv_diff_start" and s["pass"]]
    assert not [s for s in seq["steps"] if "T9r" in s["step"]]                                          # T9r is reused in place: the driver has no T9r rollout or replay step at all
    assert [s for s in seq["steps"] if s["step"] == "c1" and s.get("skipped")]                          # C1 (no BSM data needed) ran before the wait
    assert real_rollouts() == before                                                                     # the driver touched no real rollout folder
    # both ARM_DONE and the checkpoints but the chain file is missing: still a wait; the chain reads RC 1: stop at once
    (runs / "BSM_s1" / "ARM_DONE").write_text("x")
    (runs / "BSM_s1" / "train" / "ckpt_last.pt").write_text("x")
    assert RUN.main(args) == 1 and "bsm_chain.rc" in (tmp_path / "BSM.done").read_text().replace("\\", "/") and "STOP_WAITED_OUT_ARMS" in (tmp_path / "BSM.done").read_text()
    chain.write_text("RC 1\n")
    assert RUN.main(args) == 1 and "STOP_CHAIN_RC" in (tmp_path / "BSM.done").read_text()
    # the history: three launches, steps appended, earlier ones kept; failed .done files moved aside
    seq2 = json.loads((tmp_path / "BSM_SEQ.json").read_text())
    assert len(seq2["launches"]) == 3 and len(seq2["steps"]) > len(seq["steps"]) and seq2["steps"][:len(seq["steps"])] == seq["steps"]
    assert len([f for f in os.listdir(tmp_path) if f.startswith("BSM.done.")]) == 2
    assert real_rollouts() == before                                                                     # the driver touched no real rollout folder


def test_driver_chain_state_and_awaited_paths():
    assert RUN.chain_state("F:/nope/none.rc") == "missing"
    p = RUN.awaited("C:/Users/Admin/lever3/runs")
    assert "C:/Users/Admin/lever3/runs/BSM_s0/ARM_DONE" in p and "C:/Users/Admin/lever3/runs/BSM_s1/train/ckpt_last.pt" in p and len(p) == 4
    assert RUN.CHAIN_RC == "C:/Users/Admin/deepbank/bsm_chain.rc"


def test_chain_state_reads(tmp_path):
    f = tmp_path / "c.rc"
    for txt, want in (("RC 0\n", "ok"), ("RC 0 \r\n", "ok"), ("RC 1\n", "bad"), ("RC 0\nextra", "bad"), ("", "bad"), ("rc 0", "bad")):
        f.write_text(txt)
        assert RUN.chain_state(str(f)).startswith(want), txt


def test_driver_p0_mismatch_stops_before_any_step(tmp_path, monkeypatch):
    monkeypatch.setattr(RUN, "PREREG_SHA", "0" * 64)
    rc = RUN.main(["--rec-dir", str(tmp_path), "--out-root", str(tmp_path / "o"), "--replay-dir", str(tmp_path / "r")])
    assert rc == 1 and "STOP_P0" in (tmp_path / "BSM.done").read_text()
    seq = json.loads((tmp_path / "BSM_SEQ.json").read_text())
    assert [s["step"] for s in seq["steps"]] == ["P0"] and seq["steps"][0]["pass"] is False


def test_driver_stops_on_low_f_disk_with_a_named_marker(tmp_path, monkeypatch):
    runs, chain = tmp_path / "runs", tmp_path / "bsm_chain.rc"
    for a in ("BSM_s0", "BSM_s1"):
        (runs / a / "train").mkdir(parents=True)
        (runs / a / "ARM_DONE").write_text("x")
        (runs / a / "train" / "ckpt_last.pt").write_text("x")
    chain.write_text("RC 0\n")
    args = _seq_args(tmp_path, runs, chain)
    monkeypatch.setattr(RUN, "f_free_gib", lambda path=None: 1.5)
    rc = RUN.main(args)
    done = (tmp_path / "BSM.done").read_text()
    assert rc == 1 and "STOP_F_DISK_LOW" in done and "1.50" in done and RUN.F_FLOOR_GIB == 2.0
    assert not os.path.exists(str(tmp_path / "out" / "I10BSM_RR50E1P30_s0"))


def test_driver_relaunch_refuses_a_finished_sequence(tmp_path):
    (tmp_path / "BSM.done").write_text("2026-12-10T00:00:00Z READS_DONE\n")
    with pytest.raises(AssertionError):
        RUN.main(["--rec-dir", str(tmp_path)])
    assert (tmp_path / "BSM.done").read_text().strip().endswith("READS_DONE")


def test_driver_order_and_pins():
    src = open(HERE + "/run_bsm_read.py", encoding="utf-8").read()
    marks = ["p0()\n    rec[\"steps\"].append({\"step\": \"P0\"", "argv_diff(\"argv_diff_start\")", '"--c1-only"', "waiting for ARM_DONE", "argv_diff_arms_ready", "rolls(ARMS)", "replays(ARMS)", "dvhat_{arm}", 'run("codecarry_read"', '/bsm_engine.py"', 'read_step("read")',
             'if nm == "M-CLEARS":', "res = blind_job(kind, mode, k)", 'read_step("read_with_blind")']
    idx = [src.index(m) for m in marks]
    assert idx == sorted(idx), dict(zip(marks, idx))
    assert "CTL_ARMS" not in src and "rolls(CTL" not in src and "replays(CTL" not in src                           # T9r is never rolled or replayed by this driver
    assert src.count('if nm == "M-CLEARS":') == 1 and "not run (primary is not M-CLEARS)" in src
    assert 'default=None' in src and 'default=1.0' in src and 'default=60' in src and "72 * 3600" in src and 'for age in ("aged", "fresh")' in src
    assert '"--max-windows", "20"' in src and "F_FLOOR_GIB = 2.0" in src and len(RUN.BLIND) == 8
    assert {(k, m) for k, m, _ in RUN.BLIND} == {("BSM", "cam"), ("BSM", "off"), ("T9r", "cam"), ("T9r", "off")}


def test_the_prereg_numbers_are_the_code_numbers():
    txt = open(R.PREREG_FILE, encoding="utf-8").read()
    base = open(R.PREREG_BASE_FILE, encoding="utf-8").read()                       # PREREG_L2_BSM refers to its base for everything it does not list
    assert "upper CI < -1.0 m, AND D_M < -F" in txt and "Floor F = 0.248 m" in txt and "B 2000, rng 0" in txt and "141" in txt and "1.0 m" in txt
    assert "upper CI < -1.0 m, AND D_S < -F" in base and "F = 0.248 m" in base and "r >= 0.25 on both seeds" in base and "r < 0.05 on both seeds" in base and "--max-windows 20" in base
    assert "to 4 decimals" in base and "-0.5472 / -0.5363" in base and "-0.5418" in base
    assert (R.BAR, R.F_CARD, R.SPEAKS, R.SILENT, R.B_BOOT) == (1.0, 0.248, 0.25, 0.05, 2000)
    assert R.PREREG[R.PREREG_FILE] == "8d24c57c06650a5724f262bca35fca5575d417220282527b91c17d1d8187417f"


def test_driver_stops_when_c1_fails_and_never_waits_for_the_arms(tmp_path, monkeypatch):
    runs, chain = tmp_path / "runs", tmp_path / "bsm_chain.rc"
    for a in ("BSM_s0", "BSM_s1"):
        (runs / a / "train").mkdir(parents=True)
        (runs / a / "ARM_DONE").write_text("x")
        (runs / a / "train" / "ckpt_last.pt").write_text("x")
    chain.write_text("RC 0\n")
    args = _seq_args(tmp_path, runs, chain)
    (tmp_path / "C1_BSM.json").write_text(json.dumps({"pass": False, "per_seed_diff_m": [0.3, 0.1]}))
    orig = RUN.G.run_guarded

    def fake(cmd, *a, **k):
        if "--c1-only" in cmd:
            return {"rc": 2, "killed": None, "wall_s": 0.0, "min_free_gib": 99.0, "start_free_gib": 99.0, "waited_s": 0}
        return orig(cmd, *a, **k)
    monkeypatch.setattr(RUN.G, "run_guarded", fake)
    rc = RUN.main(args)
    assert rc == 1 and "STOP_C1_FAILED" in (tmp_path / "BSM.done").read_text()
    seq = json.loads((tmp_path / "BSM_SEQ.json").read_text())
    assert [s for s in seq["steps"] if s["step"] == "c1" and s.get("pass") is False]
    assert not [s for s in seq["steps"] if s["step"].startswith(("roll_BS", "replay_BS", "dvhat", "engine", "read", "argv_diff_arms_ready"))]


# ================================================================== NEW IN PREREG_L2_BSM: port check on the B-s files, the BSM - BS beside, the head fit, own-attempt log bytes
BSR = R.BS_DIR


def test_port_check_reproduces_RESULT_BS():
    """the ported read applied to BS (W 1.0, read in place from next_recov/bsr) vs T9r reproduces RESULT_BS.json: D_S -0.363429476373526, its CI, the per-seed values and the beside blocks, exactly (1e-9)"""
    need_mem()
    full = json.load(open(BSR + "/RESULT_BS.json", encoding="utf-8"))
    ref = full["D_S"]
    d, bA, bC = R.primary("BS", "T9r")
    assert abs(d["D"] - ref["D"]) <= 1e-9 and abs(d["D"] - (-0.363429476373526)) <= 1e-9
    assert all(abs(a - b) <= 1e-9 for a, b in zip(d["ci95"], ref["ci95"])) and all(abs(a - b) <= 1e-9 for a, b in zip(d["per_seed_D"], ref["per_seed_D"]))
    assert [round(x, 3) for x in d["per_seed_D"]] == [-0.467, -0.260] and d["n_windows_per_seed"] == ref["n_windows_per_seed"] and d["n_episodes"] == ref["n_episodes"] == 141
    assert NAME(d, True) == "M-NO-EFFECT" and full["name"] == "S-NO-EFFECT"
    b = full["beside_names_nothing"]
    x = R.delta(bA, bC, "ex_c")
    assert abs(x["D"] - b["cross_track_delta_BS_minus_T9r"]["D"]) <= 1e-9
    assert abs(R.delta(bA, [R.blk("T6", k) for k in (0, 1)], "ex_a")["D"] - b["BS_minus_T6_along_excess"]["D"]) <= 1e-9
    assert abs(R.delta(bA, [R.blk("BHD", k) for k in (0, 1)], "ex_a")["D"] - b["BS_minus_BHD_along_excess"]["D"]) <= 1e-9
    assert abs(R.t9r_seed_spread(bC, None)["abs_diff_between_seeds_m"] - b["T9r_seed_spread"]["abs_diff_between_seeds_m"]) <= 1e-9
    s = R.secondary_read(BSR + "/diag", BSR + "/replay", kind="BS")                     # the secondary on the B-s files (diag/DVHAT_BS_sK.json, replay/REC_BS_sK.npz)
    assert s["head_name"] == full["head_name"] == "HEAD-PARTIAL" and all(abs(p - q) <= 1e-12 for p, q in zip(s["r"], full["secondary"]["r"]))
    mx = max(abs(d["D"] - ref["D"]), *[abs(p - q) for p, q in zip(d["ci95"], ref["ci95"])], *[abs(p - q) for p, q in zip(d["per_seed_D"], ref["per_seed_D"])])
    json.dump({"D_S_port": d, "RESULT_BS_D_S": ref, "max_abs_diff": mx, "head_r_port": s["r"], "head_r_RESULT_BS": full["secondary"]["r"], "name_port": NAME(d, True), "name_RESULT_BS": full["name"]}, open(HERE + "/PORT_CHECK_BS.json", "w"), indent=1)


def test_the_beside_pair_BSM_minus_BS_pairs_by_window_and_has_the_opposite_sign_when_swapped():
    need_mem()
    bA, bB = [R.blk("BS", k) for k in (0, 1)], [R.blk("T9r", k) for k in (0, 1)]
    a, b = R.delta(bA, bB, "ex_a"), R.delta(bB, bA, "ex_a")
    assert abs(a["D"] + b["D"]) <= 1e-12 and a["n_windows_per_seed"] == b["n_windows_per_seed"]


def test_bs_block_check_is_a_subprocess_and_only_equal_passes(tmp_path):
    f = str(tmp_path / "BS_BLOCK_CHECK.json")
    r = R.bs_block_check(path=f, runner=lambda cmd: (0, "EQUAL abc\n"))
    assert r["equal"] is True and R.bs_block_equal(f) is True and r["cmd"][1] == "-I" and r["cmd"][-1] == "check" and r["cmd"][2].endswith("/mm_bs/bs_block_manifest.py")
    for rc, out in ((1, "DIFFERENT abc\n"), (0, "DIFFERENT abc\n"), (1, "EQUAL abc\n"), (0, ""), (2, "Traceback")):
        assert R.bs_block_check(path=f, runner=lambda cmd, rc=rc, out=out: (rc, out))["equal"] is False, (rc, out)
        assert R.bs_block_equal(f) is False
    def boom(cmd):
        raise OSError("no python")
    assert R.bs_block_check(path=f, runner=boom)["equal"] is False and R.bs_block_equal(f) is False
    assert R.bs_block_equal(str(tmp_path / "absent.json")) is False
    (tmp_path / "bad.json").write_text("{x")
    assert R.bs_block_equal(str(tmp_path / "bad.json")) is False
    (tmp_path / "str.json").write_text(json.dumps({"equal": "EQUAL"}))
    assert R.bs_block_equal(str(tmp_path / "str.json")) is False


def test_mm_every_read_of_the_bs_files_is_gated_by_the_block_check():                  # M72
    src = [ln.strip() for ln in open(R.__file__, encoding="utf-8").read().splitlines()]
    reads = [ln for ln in src if 'blk("BS", k)' in ln]
    assert len(reads) >= 2, reads
    for ln in reads:
        assert "if bs_ok else no_bs" in ln, "a read of the B-s files runs without the block check: " + ln
    i = src.index("bs_ok = bs_block_equal()")
    assert all(src.index(ln) > i for ln in reads), "a read of the B-s files comes before the block check"


def test_bs_block_manifest_real_check_prints_EQUAL():
    """the real B-s rollout files are the frozen ones (the beside gate of the BSM - BS reads); a subprocess, as the driver runs it"""
    import subprocess
    r = subprocess.run([R.PY, "-I", R.BS_MANIFEST_SCRIPT, "check"], capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL)
    assert r.returncode == 0 and r.stdout.strip().startswith("EQUAL"), (r.returncode, r.stdout[-200:], r.stderr[-200:])


def _fam(pair_names, verdict="WORSE"):
    cell = {"D": 0.3, "interval": [0.1, 0.5], "per_seed": [0.2, 0.4], "F": 0.05, "verdict": verdict}
    return {"aged_engine": {"pairs": {f"aged:{p}": {"families": {}} for p in pair_names}, "fresh_strategic_families": {f"fresh:{p}": verdict for p in pair_names}, "fresh_strategic_cells": {f"fresh:{p}": None for p in pair_names}},
            "frozen_decide": {f"fresh:{p}": {"cells": {"LON:x": dict(cell)}, "families": {"LON": verdict}} for p in pair_names}}


def test_families_view_filters_one_pair_and_never_reports_an_absent_pair_as_empty_pass():
    b = _fam(["BSM_minus_T9r", "BSM_minus_BS"])
    v = R.families_view(b, "BSM_minus_BS")
    assert list(v["aged_pairs"]) == ["aged:BSM_minus_BS"] and list(v["frozen_decide"]) == ["fresh:BSM_minus_BS"] and "floor" in v and "not_read" not in v
    assert list(R.families_view(b, "BSM_minus_T9r")["frozen_decide"]) == ["fresh:BSM_minus_T9r"]
    only = _fam(["BSM_minus_T9r"])
    assert "not_read" in R.families_view(only, "BSM_minus_BS") and "not_read" in R.families_view(None) and "not_read" in R.families_view({"aged_engine": {"error": "x"}}, "BSM_minus_BS")


def test_fresh_guard_reads_its_own_pair():
    b = _fam(["BSM_minus_T9r", "BSM_minus_BS"], "WORSE")
    g0, g1 = R.fresh_guard(b), R.fresh_guard(b, "fresh:BSM_minus_BS")
    assert g0["pair"] == "fresh:BSM_minus_T9r" and g1["pair"] == "fresh:BSM_minus_BS" and g0["worse_cells"] and g1["worse_cells"]
    only = _fam(["BSM_minus_T9r"], "WORSE")
    assert R.fresh_guard(only, "fresh:BSM_minus_BS")["status"] == "NOT-COMPUTABLE" and R.fresh_guard(only)["status"] == "WORSE-CELLS-LISTED"
    clean = _fam(["BSM_minus_T9r", "BSM_minus_BS"], "SAME")
    assert R.fresh_guard(clean)["worse_cells"] == [] and R.fresh_guard(clean, "fresh:BSM_minus_BS")["worse_cells"] == []


def test_main_gates_the_BS_reads_on_the_block_check_and_never_lets_them_block_the_name():
    src = open(HERE + "/bsm_read.py", encoding="utf-8").read()
    for key in ("BSM_minus_BS_along_excess", "BSM_minus_BS_cross_track", "four_families_BSM_minus_BS"):
        i = src.index(f'bs["{key}"]')
        assert "if bs_ok else no_bs" in src[i:i + 330], key
    assert "bs_ok = bs_block_equal()" in src and 'res["fresh_guard_vs_BS"]' in src and "if bs_ok and fam is not None" in src
    i, j = src.index('res["name"] = name_of(D, ok, F_CARD, DF)'), src.index("bs_ok = bs_block_equal()")
    assert i < j                                                                  # the name is set (and banked) before any BS read
    assert "never blocks the name" in src[j:j + 900]


# ------------------------------------------------------------------ head fit
import headfit as H  # noqa: E402


def test_headfit_smooth_l1_and_skill_by_hand():
    assert list(H.smooth_l1([0.0, 0.5, -0.5, 1.0, 1.5, 2.0, -3.0])) == [0.0, 0.125, 0.125, 0.5, 1.0, 1.5, 2.5]
    y = np.array([1.0, -2.0, 0.5, 4.0])
    h = np.array([0.5, -1.0, 0.25, 2.0])                                             # the head says half the gap
    num = np.mean(H.smooth_l1(h - y))
    den = np.mean(H.smooth_l1(y))
    assert abs(H.skill_of(h, y) - (1.0 - num / den)) <= 1e-15
    st = H.fit_stats(h, y)
    assert abs(st["g_fit"] - 0.5) <= 1e-15 and abs(st["pearson"] - 1.0) <= 1e-12 and st["n"] == 4 and st["median_abs_dv_tgt"] == 1.5 and st["median_abs_dv_hat"] == 0.75
    assert abs(st["mean_abs_dv_tgt"] - 1.875) <= 1e-15 and abs(st["mean_dv_hat"] - 0.4375) <= 1e-15
    assert H.skill_of(np.zeros(3), np.zeros(3)) != H.skill_of(np.zeros(3), np.zeros(3))      # NaN: a zero target has no skill


def test_headfit_controls_read_exactly_zero_and_one_and_a_wrong_control_is_seen():
    rng = np.random.default_rng(3)
    y = rng.normal(0.8, 1.2, 1500)
    c = H.controls_of(y)
    assert c["pass"] is True and c["zero"]["skill"] == 0.0 and c["tgt"]["skill"] == 1.0 and c["zero"]["g_fit"] == 0.0 and c["tgt"]["g_fit"] == 1.0
    assert H.skill_of(np.zeros_like(y), y) == 0.0 and H.skill_of(y, y) == 1.0
    assert H.controls_of(np.zeros(5))["pass"] is False                                  # a zero target has no skill to read: the controls cannot pass on it
    assert H.fit_stats(0.3 * y + 0.1 * rng.normal(size=y.size), y)["skill"] < 1.0
    assert H.skill_of(-y, y) < 0.0                                                      # a head with the wrong sign is worse than silent
    assert H.skill_of(np.full_like(y, 1e-3), y) != 0.0                                  # the zero control is exact only for exact zeros


def test_headfit_rows_hash_sees_one_changed_record_or_label():
    idx = [np.arange(5, dtype=np.int64), np.arange(7, dtype=np.int64)]
    ys = [np.linspace(0, 1, 5), np.linspace(1, 2, 7)]
    h0 = H.rows_hash(idx, ys)
    assert H.rows_hash([i.copy() for i in idx], [y.copy() for y in ys]) == h0
    j = [i.copy() for i in idx]
    j[1][3] += 1
    assert H.rows_hash(j, ys) != h0
    y2 = [y.copy() for y in ys]
    y2[0][2] += 1e-3
    assert H.rows_hash(idx, y2) != h0
    assert H.rows_hash(idx[::-1], ys[::-1]) != h0                                       # the order of applies is part of the rows


def _hf(path, arm, sha, n=1100, **kw):
    rec = {"arm": arm, "n": n, "g_fit": 0.2, "pearson": 0.3, "skill": 0.1, "mean_abs_dv_tgt": 1.0, "median_abs_dv_tgt": 0.6, "median_abs_dv_hat": 0.1, "rows_sha256": sha, "controls": {"pass": True}, "pass": True, "n_base_windows": 64}
    rec.update(kw)
    json.dump(rec, open(f"{path}/HEADFIT_{arm}.json", "w"))


def test_headfit_compare_asserts_the_same_rows_for_BS_and_BSM_of_a_seed(tmp_path):
    d = str(tmp_path)
    for k in (0, 1):
        _hf(d, f"BS_s{k}", f"h{k}")
        _hf(d, f"BSM_s{k}", f"h{k}")
    assert H.compare(d) == 0 and json.load(open(d + "/HEADFIT_PAIRS.json"))["all_same_rows"] is True
    _hf(d, "BSM_s1", "other")
    assert H.compare(d) == 1 and json.load(open(d + "/HEADFIT_PAIRS.json"))["pairs"]["BS_s1|BSM_s1"]["same_rows"] is False
    _hf(d, "BSM_s1", "h1", n=1000)
    assert H.compare(d) == 1                                                            # same hash but a different n is not the same rows
    os.remove(d + "/HEADFIT_BSM_s0.json")
    assert H.compare(d) == 1 and json.load(open(d + "/HEADFIT_PAIRS.json"))["pairs"]["BS_s0|BSM_s0"]["same_rows"] is None


def test_headfit_beside_reads_the_files_flags_different_rows_and_says_aged_is_not_computed(tmp_path):
    d = str(tmp_path)
    r0 = R.headfit_beside(d)
    assert all("not_read" in v for v in r0["arms"].values()) and r0["same_rows_BS_vs_BSM"]["s0"]["same_rows"] is None
    assert r0["aged_windows"]["status"] == "not computed" and "window key" in r0["aged_windows"]["reason"] and "offset_replay.py" in r0["aged_windows"]["reason"]
    _hf(d, "BS_s0", "aa")
    _hf(d, "BSM_s0", "aa", n=1200)
    _hf(d, "BS_s1", "bb")
    _hf(d, "BSM_s1", "cc")
    r = R.headfit_beside(d)
    assert r["same_rows_BS_vs_BSM"]["s0"] == {"same_rows": True, "n_BS": 1100, "n_BSM": 1200} and r["same_rows_BS_vs_BSM"]["s1"]["same_rows"] is False
    assert r["arms"]["BSM_s0"]["skill"] == 0.1 and r["arms"]["BS_s1"]["g_fit"] == 0.2 and set(r["arms"]["BS_s0"]) >= {"n", "g_fit", "pearson", "skill", "median_abs_dv_hat"}


def test_headfit_script_is_cpu_only_has_no_optimiser_step_and_aborts_the_selfcheck_after_the_capture():
    src = open(HERE + "/headfit.py", encoding="utf-8").read()
    assert "opt.step" not in src and ".backward(" not in src and "optim" not in src.replace("no optimiser step", "").replace("optimiser", "")
    assert '"--device", ["cpu"]' in src and "CUDA_VISIBLE_DEVICES" in src and "m.eval()" in src and "torch.no_grad()" in src and "dag.apply(bt, STEP0 + i, p=1.0)" in src and "T.along_sup_labels(v_log, b2" in src
    assert "strict=True" in src and "raise _Captured()" in src and "devbox_gpu.lock" not in src
    assert H.MIN_ROWS == 1000 and H.STEP0 == 2_000_000


# ------------------------------------------------------------------ own-attempt log bytes (the trap of the last run)
def test_log_since_reads_only_the_bytes_of_its_own_attempt(tmp_path):
    p = str(tmp_path / "x.log")
    assert RUN.log_size(p) == 0 and RUN.log_since(p, 0) == ""
    open(p, "wb").write(b"old attempt: memory guard refused to start\n")
    off = RUN.log_size(p)
    assert off > 0 and RUN.log_since(p, off) == ""                                      # nothing new yet
    open(p, "ab").write(b"new attempt: rc 1 boom\n")
    t = RUN.log_since(p, off)
    assert t == "new attempt: rc 1 boom\n" and "memory guard" not in t and "memory guard" in RUN.log_since(p, 0)
    assert len(RUN.log_since(p, 0, n=5)) == 5


def test_driver_reads_the_attempt_not_the_old_log_when_classifying_a_failed_rollout(tmp_path, monkeypatch):
    """an older attempt left `memory guard` in the appended roll log; this attempt fails for another reason: STOP_STEP, never the 300 s `refused: memory guard` retry"""
    runs, chain = tmp_path / "runs", tmp_path / "bsm_chain.rc"
    for a in ("BSM_s0", "BSM_s1"):
        (runs / a / "train").mkdir(parents=True)
        (runs / a / "ARM_DONE").write_text("x")
        (runs / a / "train" / "ckpt_last.pt").write_text("x")
    chain.write_text("RC 0\n")
    args = _seq_args(tmp_path, runs, chain)
    monkeypatch.setattr(RUN, "HERE", str(tmp_path))
    (tmp_path / "ARGV_DIFF.json").write_text(json.dumps({"all_pass": True, "n_runs": 12}))
    lf = tmp_path / "roll_BSM_s0_aged.log"
    lf.write_text("older attempt: memory guard: free commit 3.1 GiB < 11.0, not started\nSTOP_F_DISK_LOW old\n")

    def fake(cmd, logf, *a, **k):
        if "bsm_roll.py" in " ".join(cmd) and "--diff" in cmd:
            return {"rc": 0, "killed": None, "wall_s": 0.0, "min_free_gib": 99.0, "start_free_gib": 99.0, "waited_s": 0}
        open(logf, "a").write("this attempt: Traceback ... ValueError boom\n")
        return {"rc": 1, "killed": None, "wall_s": 0.1, "min_free_gib": 99.0, "start_free_gib": 99.0, "waited_s": 0}
    monkeypatch.setattr(RUN.G, "run_guarded", fake)
    monkeypatch.setattr(RUN, "f_free_gib", lambda path=None: 50.0)

    def no_sleep(s):
        raise AssertionError(f"slept {s} s: the old log's text was read as this attempt's")
    monkeypatch.setattr(RUN.time, "sleep", no_sleep)
    rc = RUN.main(args)
    done = (tmp_path / "BSM.done").read_text()
    assert rc == 1 and "STOP_STEP roll_BSM_s0_aged rc 1" in done, done


def test_driver_pins_the_own_bytes_read_in_both_heavy_paths_and_the_new_steps():
    src = open(HERE + "/run_bsm_read.py", encoding="utf-8").read()
    assert "G.tail(" not in src                                                         # no whole-file tail of an appended log anywhere
    assert src.count("log_since(") >= 3 and src.count("off = log_size(") == 2
    i = src.index("off = log_size(lf)")
    assert i < src.index("r = run(step, cmd, lf", i) < src.index("t = log_since(lf, off)", i)
    j = src.index('off = log_size(HERE + f"/blind_')
    assert j < src.index('r = run(f"blind_{nm}_s{k}"', j) < src.index("t = log_since(HERE", j)
    marks = ["dvhat_{arm}", "headfit_{arm}", "bs_block_check", '/bsm_engine.py"', 'read_step("read")']
    idx = [src.index(m) for m in marks]
    assert idx == sorted(idx) and RUN.HEADFIT_ARMS == ["BSM_s0", "BSM_s1"]
    assert "never blocks" in src[src.index("headfit_{arm}"):src.index("headfit_{arm}") + 900]
    assert '[PY, "-I", HERE + "/headfit.py", arm]' in src and '[PY, "-I", HERE + "/bsm_read.py", "--bs-check-only"]' in src
    assert 't = log_since(HERE + f"/blind_{nm}_s{k}.log", off)' in src and "            t = log_since(lf, off)" in src


# ------------------------------------------------------------------ 2026-12-13: the replay keeps the batches a stopped run finished (offset_replay_resume.py; the bitwise proof is build/resume_proof.py)
def _resume_tool():
    import importlib.util as iu
    sp = iu.spec_from_file_location("offset_replay_resume", NR + "/offset_replay_resume.py")
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def _toy_record(tmp_path, n, ckpt="C:/x/ckpt.pt", keyed=None, bad=0):
    av = str(tmp_path / "argv.txt")
    open(av, "w").write("py\nbuild.py\nrun\n--ckpt\nC:/x/ckpt.pt\n")
    rec = str(tmp_path / "REC.npz")
    np.savez(rec, ci=np.arange(n) // 9, t0=np.arange(n) % 9, own=np.zeros((n, 31, 4)), logged=np.zeros((n, 31, 4)), gt=np.zeros((n, 30, 2)), dpos=np.arange(n) * 1.0, dpsi_deg=np.zeros(n), dv=np.zeros(n), argv_txt=av, ckpt=ckpt, build="b")
    part = str(tmp_path / "REC_part_key.npz")
    if keyed is not None:
        np.savez(part, n_bad=bad, calls_after_batch=np.arange(keyed // 32) + 1, **{k: np.arange(keyed) * 1.0 for k in ("k_ci", "k_t0", "k_dv", "k_own_v", "k_dv_hat", "k_base_err", "k_base_err_next")})
    return av, rec, part


def test_mm13_resumed_replay_keeps_whole_batches_of_the_same_run_only(tmp_path):
    T = _resume_tool()
    av, rec, part = _toy_record(tmp_path, 100)
    rows, kr, n = T.load_rows(rec, av)
    assert n == 96 and kr is None and len(rows["dpos"]) == 96 and rows["dpos"][-1] == 95.0
    assert T.load_rows(str(tmp_path / "none.npz"), av)[2] == 0
    assert T.load_rows(rec, av, part)[2] == 0                                           # a record without its keyed rows starts over
    av, rec, part = _toy_record(tmp_path, 100, keyed=64)
    rows, kr, n = T.load_rows(rec, av, part)
    assert n == 64 and len(kr["k_dv"]) == 64 and len(kr["calls_after_batch"]) == 2 and len(rows["own"]) == 64
    av, rec, part = _toy_record(tmp_path, 100, keyed=64, bad=1)
    with pytest.raises(SystemExit, match="REFUSED"):
        T.load_rows(rec, av, part)
    av, rec, _ = _toy_record(tmp_path, 100, ckpt="C:/other.pt")
    with pytest.raises(SystemExit, match="REFUSED"):
        T.load_rows(rec, av)


def test_mm13_resumed_replay_drops_exactly_the_finished_windows():
    T = _resume_tool()
    wins = [(1, 5, 0, 0), (1, 9, 0, 0), (2, 5, 0, 0)]

    def mod():
        return type("D", (), {"eval_grid_windows": staticmethod(lambda g, J: list(wins))})
    d = mod()
    T.skip_windows(d, {"ci": [1, 1], "t0": [5, 9]}, 2, say=lambda *a, **k: None)
    assert d.eval_grid_windows("g", {}) == wins[2:]
    d = mod()
    T.skip_windows(d, None, 0, say=lambda *a, **k: None)
    assert d.eval_grid_windows("g", {}) == wins
    for rows, n in (({"ci": [1, 1], "t0": [9, 5]}, 2), ({"ci": [1, 1, 2], "t0": [5, 9, 5]}, 3)):
        d = mod()
        T.skip_windows(d, rows, n, say=lambda *a, **k: None)
        with pytest.raises(SystemExit, match="REFUSED"):
            d.eval_grid_windows("g", {})


def test_mm13_driver_replays_resume_and_memory_stops_do_not_end_the_sequence_after_six():
    src = open(HERE + "/run_bsm_read.py", encoding="utf-8").read()
    i = src.index("def replays(arms):")
    body = src[i:src.index("# ---- 0. P0", i)]
    assert body.count('[PY, "-I", NR + "/offset_replay_resume.py"') == 1 and '"/offset_replay.py"' not in body
    assert "tries=MEM_TRIES, cool_s=MEM_COOL_S" in src and RUN.MEM_TRIES == 40 and RUN.MEM_COOL_S == 120
    dv = open(NR + "/dvkey/run_dvkey.py", encoding="utf-8").read()
    assert '[H + "/offset_replay_resume.py"]' in dv and '["--key"]' in dv


@pytest.mark.parametrize("adds, calls_s0, status", [([320, 1271], 2, "STOP_REPLAY BSM_s1"), ([320, 320], 2, "STOP_REPLAY BSM_s0"), ([0], 1, "STOP_REPLAY BSM_s0")])
def test_mm13_a_broken_replay_goes_on_only_while_it_adds_batches(tmp_path, monkeypatch, adds, calls_s0, status):
    """rc 120 (the log handle broke when F: dropped out, 2026-12-13 14:53Z): the record grew -> another try; it did not -> STOP_REPLAY.  adds = the windows in s0's record after each try; s1 never adds any"""
    runs, chain = tmp_path / "runs", tmp_path / "bsm_chain.rc"
    for a in ("BSM_s0", "BSM_s1"):
        (runs / a / "train").mkdir(parents=True)
        (runs / a / "ARM_DONE").write_text("x")
        (runs / a / "train" / "ckpt_last.pt").write_text("x")
        for form in RUN.FORM.values():
            d = tmp_path / "out" / f"I10{a.split('_s')[0]}_{form}_s{a[-1]}"
            d.mkdir(parents=True)
            (d / "T1_DONE").write_text("ok")
    chain.write_text("RC 0\n")
    args = _seq_args(tmp_path, runs, chain)
    monkeypatch.setattr(RUN, "HERE", str(tmp_path))
    (tmp_path / "ARGV_DIFF.json").write_text(json.dumps({"all_pass": True, "n_runs": 12}))
    seen = {"s0": 0, "s1": 0}
    res = {"killed": None, "wall_s": 0.1, "min_free_gib": 99.0, "start_free_gib": 99.0, "waited_s": 0}

    def fake(cmd, logf, *a, **k):
        if "offset_replay_resume.py" not in " ".join(cmd):
            return dict(res, rc=0)
        recf = cmd[-1]
        k = "s0" if "BSM_s0" in recf else "s1"
        n = adds[seen[k]] if k == "s0" else 0
        seen[k] += 1
        if n:
            np.savez(recf, ci=np.zeros(n))
        return dict(res, rc=0 if n == 1271 else 120)
    monkeypatch.setattr(RUN.G, "run_guarded", fake)
    monkeypatch.setattr(RUN.G, "run_mem", lambda cmd, lf, cwd, floor, kill, wait, **k: (fake(cmd, lf), []))
    monkeypatch.setattr(RUN, "f_free_gib", lambda path=None: 50.0)
    rc = RUN.main(args)
    done = (tmp_path / "BSM.done").read_text()
    assert rc == 1 and status in done and seen["s0"] == calls_s0 and seen["s1"] == (1 if status.endswith("s1") else 0), (done, seen)


# ================================================================== NEW IN PREREG_L2_BSM: the fresh clause, the three name tables, C1 with BS's block, C2 / C3 additions, g_head, the BS4 / RW beside, the head fit split
def with_arm2(blocks, ra_shift, fa_shift, seed):
    """synthetic blocks with the aged part `ra` and the fresh part `fa` apart (ex_a = ra - fa), as blk() builds them"""
    rng = np.random.default_rng(seed)
    res = []
    for b in blocks:
        n = len(b["base"])
        ra = b["base"] + ra_shift + rng.normal(0, 0.05, n)
        fa = 0.3 * b["base"] + fa_shift + rng.normal(0, 0.05, n)
        res.append({"keys": b["keys"], "valid": b["valid"].copy(), "group": b["group"], "ra": ra, "fa": fa, "ex_a": ra - fa, "ex_c": ra * 0.0})
    return res


def test_primary_names_with_the_fresh_clause_every_row_reachable_and_boundaries():
    n = R.name_of
    lo_d = D(-1.5, -2.0, -1.2, [-1.4, -1.6])
    fresh = lambda up: {"D": 0.0, "ci95": [-0.5, up], "per_seed_D": [0.0, 0.0]}  # noqa: E731
    assert n(lo_d, True, DF=fresh(0.2)) == "M-CLEARS" and n(lo_d, True, DF=fresh(0.2479)) == "M-CLEARS"
    assert n(lo_d, True, DF=fresh(0.248)) == "M-TRADES"                                    # the upper end must be BELOW +F: exactly F is not non-inferior
    assert n(lo_d, True, DF=fresh(0.3)) == "M-TRADES" and n(lo_d, True, DF=fresh(2.0)) == "M-TRADES"
    assert n(D(-0.2, -0.5, 0.3, [-0.1, -0.3]), True, DF=fresh(2.0)) == "M-NO-EFFECT"        # the fresh clause only separates M-CLEARS from M-TRADES
    assert n(D(1.6, 1.2, 2.0, [1.5, 1.7]), True, DF=fresh(2.0)) == "M-RAISES"
    assert n(D(-0.8, -1.6, 0.1, [-0.8, -0.8]), True, DF=fresh(0.0)) == "UNRESOLVED"
    assert n(lo_d, False, DF=fresh(0.0)) == "BLOCKED" and n(lo_d, False) == "BLOCKED"        # a failed control: BLOCKED, whatever the data say
    assert n(D(-1.5, -2.0, -1.0, [-1.4, -1.6]), True, DF=fresh(0.0)) == "UNRESOLVED"        # upper CI exactly -1.0 is not below
    assert n(D(-0.248, -2.0, -1.2, [-0.1, -0.3]), True, DF=fresh(0.0)) == "UNRESOLVED"       # exactly -F is not below -F
    assert n(D(-1.5, -2.0, -1.2, [-3.0, 0.0]), True, DF=fresh(0.0)) == "UNRESOLVED"          # both seeds below 0
    assert n(D(1.6, 1.0, 2.0, [1.5, 1.7]), True, DF=fresh(0.0)) == "UNRESOLVED" and n(D(0.0, -1.0, 0.5, [0.0, 0.0]), True, DF=fresh(0.0)) == "UNRESOLVED"
    assert n(lo_d, True, F=0.5, DF=fresh(0.4)) == "M-CLEARS" and n(lo_d, True, F=0.3, DF=fresh(0.4)) == "M-TRADES"      # the floor is the F of the call
    assert R.fresh_non_inferior(fresh(0.2)) is True and R.fresh_non_inferior(fresh(0.248)) is False


def test_primary_name_without_the_fresh_clause_raises_only_where_it_is_needed():
    n = R.name_of
    lo_d = D(-1.5, -2.0, -1.2, [-1.4, -1.6])
    for bad in (None, {}, {"D": 0.0}):
        with pytest.raises(ValueError):
            n(lo_d, True, DF=bad)                                                              # a missing clause is never read as non-inferior
    assert n(D(-0.2, -0.5, 0.3, [-0.1, -0.3]), True) == "M-NO-EFFECT" and n(D(1.6, 1.2, 2.0, [1.5, 1.7]), True) == "M-RAISES" and n(D(-0.8, -1.6, 0.1, [-0.8, -0.8]), True) == "UNRESOLVED" and n(lo_d, False) == "BLOCKED"


def test_primary_names_are_evaluated_in_the_prereg_order():
    import inspect
    src = inspect.getsource(R.name_of)
    marks = ['return "BLOCKED"', 'return "M-CLEARS" if', 'return "M-NO-EFFECT"', 'return "M-RAISES"', 'return "UNRESOLVED"']
    idx = [src.index(m) for m in marks]
    assert idx == sorted(idx), dict(zip(marks, idx))
    assert '"M-TRADES"' in src and src.index('"M-TRADES"') < src.index('return "M-NO-EFFECT"')
    txt = " ".join(open(R.PREREG_FILE, encoding="utf-8").read().split())
    order = [txt.index(f"| {nm} |") for nm in ("M-CLEARS", "M-TRADES", "M-NO-EFFECT", "M-RAISES", "UNRESOLVED", "BLOCKED")]
    assert order == sorted(order)                                                              # the prereg's table lists them in this order


def test_fresh_part_delta_on_synthetic_blocks_names_clears_and_trades():
    bl = synth_blocks()
    ctl = with_arm2(bl, 0.0, 0.0, 1)
    arm_ok = with_arm2(bl, -2.0, -0.5, 2)                                                      # excess -1.5, the fresh part improves
    arm_tr = with_arm2(bl, -1.0, 0.5, 3)                                                       # excess -1.5, the fresh part gets worse by 0.5 m
    for arm, want in ((arm_ok, "M-CLEARS"), (arm_tr, "M-TRADES")):
        d, df = R.delta(arm, ctl, "ex_a"), R.delta(arm, ctl, "fa")
        assert abs(d["D"] + 1.5) < 0.05 and d["ci95"][1] < -1.0 and all(x < 0 for x in d["per_seed_D"])
        assert R.name_of(d, True, DF=df) == want, (want, df)
    assert R.delta(arm_ok, ctl, "fa")["D"] < 0 < R.delta(arm_tr, ctl, "fa")["D"]
    assert abs(R.delta(arm_tr, ctl, "ra")["D"] + 1.0) < 0.05                                   # the aged part alone reads its own shift
    dF, dA = R.delta(arm_tr, ctl, "fa"), R.delta(arm_tr, ctl, "ra")
    d = R.delta(arm_tr, ctl, "ex_a")
    assert abs(d["D"] - (dA["D"] - dF["D"])) < 1e-9                                            # ex_a = ra - fa: the two parts add up to the primary


def test_primary_ignores_a_seed_with_no_valid_pair_for_the_fresh_part_and_pairs_by_key():
    bl = synth_blocks()
    ctl, arm = with_arm2(bl, 0.0, 0.0, 1), with_arm2(bl, -1.0, 0.0, 2)
    arm[0]["valid"][:5] = False
    d, g, per, ns = R.paired(arm, ctl, "fa")
    assert ns[0] == len(bl[0]["keys"]) - 5 and ns[1] == len(bl[1]["keys"])                    # the fresh part uses the same validity as the primary


# ------------------------------------------------------------------ secondary 1
def test_mask_names_every_row_reachable_and_boundaries():
    m = R.mask_name
    dma = lambda d, lo, hi, per: D(d, lo, hi, per)  # noqa: E731
    up = lambda u: {"D": 0.0, "ci95": [-0.3, u], "per_seed_D": [0.0, 0.0]}  # noqa: E731
    helps = dma(-0.5, -0.9, -0.1, [-0.4, -0.6])
    assert m(helps, up(0.2)) == "MASK-HELPS" and m(helps, up(0.2479)) == "MASK-HELPS"
    assert m(helps, up(0.248)) == "MASK-TRADES" and m(helps, up(1.0)) == "MASK-TRADES"          # D_MAF's upper end not below +F
    assert m(dma(-0.248, -0.5, -0.1, [-0.2, -0.3]), up(0.0)) == "MASK-HELPS"                    # D_MA <= -F: exactly -F counts
    assert m(dma(-0.2479, -0.9, -0.1, [-0.2, -0.3]), up(0.0)) == "UNRESOLVED"
    assert m(dma(-0.5, -0.9, 0.0, [-0.4, -0.6]), up(0.0)) == "UNRESOLVED"                       # the interval must be below 0: an upper end of exactly 0 is not
    assert m(dma(-0.5, -0.9, -0.1, [-0.4, 0.1]), up(0.0)) == "UNRESOLVED"                       # both seeds below 0
    assert m(dma(0.0, -0.2, 0.2, [0.0, 0.0]), up(5.0)) == "MASK-NONE"                           # the fresh part does not matter for MASK-NONE
    assert m(dma(0.0, -0.248, 0.1, [0.0, 0.0]), up(0.0)) == "UNRESOLVED" and m(dma(0.0, -0.1, 0.248, [0.0, 0.0]), up(0.0)) == "UNRESOLVED"      # the whole interval must be INSIDE +/- F
    assert m(dma(0.5, 0.1, 0.9, [0.4, 0.6]), up(0.0)) == "MASK-HURTS" and m(dma(0.248, 0.1, 0.4, [0.2, 0.3]), up(0.0)) == "MASK-HURTS"
    assert m(dma(0.2479, 0.1, 0.4, [0.2, 0.3]), up(0.0)) == "UNRESOLVED"
    assert m(dma(0.5, 0.0, 0.9, [0.4, 0.6]), up(0.0)) == "UNRESOLVED" and m(dma(0.5, 0.1, 0.9, [0.4, -0.1]), up(0.0)) == "UNRESOLVED"
    assert m(dma(-0.5, -1.5, 0.6, [-0.4, -0.6]), up(0.0)) == "UNRESOLVED"
    for bad in (None, {}, {"D": 0.0}):
        with pytest.raises(ValueError):
            m(helps, bad)
        with pytest.raises(ValueError):
            m(bad, up(0.0))


def test_secondary_1_on_synthetic_blocks():
    bl = synth_blocks()
    bs = with_arm2(bl, 0.0, 0.0, 1)
    helps = with_arm2(bl, -0.6, -0.3, 2)                                                         # the aged part falls 0.6, the fresh part falls too
    trades = with_arm2(bl, -0.6, 0.6, 3)                                                         # the aged part falls 0.6, the fresh part rises 0.6
    hurts = with_arm2(bl, 0.6, 0.0, 4)
    none = with_arm2(bl, 0.02, 0.0, 5)
    for arm, want in ((helps, "MASK-HELPS"), (trades, "MASK-TRADES"), (hurts, "MASK-HURTS"), (none, "MASK-NONE")):
        s = R.secondary_1(arm, bs)
        assert s["name"] == want, (want, s["D_MA"], s["D_MAF"])
        assert s["D_MA"]["D"] == R.delta(arm, bs, "ra")["D"] and s["D_MAF"]["D"] == R.delta(arm, bs, "fa")["D"]


# ------------------------------------------------------------------ secondary 2
def test_head_g_names_at_the_edges():
    h = R.head_g_name
    assert h([0.10, 0.10]) == "HEAD-READS" and h([0.3, 0.12]) == "HEAD-READS"
    assert h([0.0999, 0.2]) == "HEAD-PARTIAL" and h([0.06, 0.03]) == "HEAD-PARTIAL" and h([0.07, 0.07]) == "HEAD-PARTIAL" and h([0.5, 0.02]) == "HEAD-PARTIAL"
    assert h([0.0363, 0.032]) == "HEAD-FLAT" and h([0.0599, 0.0599]) == "HEAD-FLAT"              # BS reads 0.036 / 0.032 on this path (codecarry/RESULT_CODECARRY_BS.json)
    assert h([float("nan"), 0.1]) == "NOT-READ" and h([0.1]) == "NOT-READ" and h([True, 0.2]) == "NOT-READ" and h([]) == "NOT-READ"
    assert (R.HEAD_READS, R.HEAD_FLAT) == (0.10, 0.06)


def _cc_result(tmp_path, g, c=None, name="x.json", p0=True):
    c = c or {"C0": True, "C1": True, "C2": True, "C3": False}
    res = {"controls": {"P0": p0}, "arms": {}}
    for a, x in zip(("BSM_s0", "BSM_s1"), g):
        res["controls"][a] = dict(c)
        res["arms"][a] = {"n_windows": 1271, "conditions": {"OWN": {"g": x, "pearson": 0.2, "skill": 0.03, "g_ci95": [x - 0.01, x + 0.01]}}}
    p = tmp_path / name
    p.write_text(json.dumps(res))
    return str(p)


def test_g_head_read_names_and_controls(tmp_path):
    assert R.g_head_read(_cc_result(tmp_path, [0.12, 0.11]))["head_name"] == "HEAD-READS"
    assert R.g_head_read(_cc_result(tmp_path, [0.04, 0.03]))["head_name"] == "HEAD-FLAT"
    r = R.g_head_read(_cc_result(tmp_path, [0.12, 0.03]))
    assert r["head_name"] == "HEAD-PARTIAL" and r["g_head"] == [0.12, 0.03] and r["arms"]["BSM_s0"]["pearson"] == 0.2 and r["arms"]["BSM_s0"]["skill"] == 0.03
    for bad in ({"C0": False, "C1": True, "C2": True}, {"C0": True, "C1": False, "C2": True}, {"C0": True, "C1": True, "C2": False}):
        r = R.g_head_read(_cc_result(tmp_path, [0.12, 0.11], bad, "bad.json"))
        assert r["head_name"] == "NOT-READ" and r["problems"], bad
    assert R.g_head_read(_cc_result(tmp_path, [0.12, 0.11], p0=False, name="p0.json"))["head_name"] == "NOT-READ"
    assert R.g_head_read(str(tmp_path / "absent.json"))["head_name"] == "NOT-READ"
    (tmp_path / "bad.txt").write_text("{x")
    assert R.g_head_read(str(tmp_path / "bad.txt"))["head_name"] == "NOT-READ"
    assert R.g_head_read(_cc_result(tmp_path, [0.12, float("nan")], name="nan.json"))["head_name"] == "NOT-READ"


def test_g_head_read_on_the_real_BS_codecarry_file_reproduces_0_036_and_0_032():
    r = R.g_head_read(R.CODECARRY_DIR + "/RESULT_CODECARRY_BS.json", arms=("BS_s0", "BS_s1"))
    assert [round(x, 4) for x in r["g_head"]] == [0.0363, 0.0324] and r["head_name"] == "HEAD-FLAT", r       # the controls C0, C1, C2 and P0 pass there; C3 (wrong premise) is not used


def _cc_arm(rng, share_code, share_own):
    E, K = 60, 9
    ci = np.repeat(np.arange(E), K).astype(float)
    n = ci.size
    v = 10 + np.repeat(rng.normal(0, 3, E), K)
    dv = np.repeat(rng.normal(0, 1.5, E), K) + rng.normal(0, .5, n)
    y = -dv
    o = share_own * y + rng.normal(0, .2, n)
    g = share_code * y + rng.normal(0, .2, n)
    z = {"ci": ci, "t0": np.tile(np.arange(K), E).astype(float), "dv": dv, "logged_v": v, "own_v": v + dv, "has": np.ones(n), "v_a": v + rng.normal(0, .01, n), "n_bad": 0, "OWN": o, "OWN2": o.copy(), "GTALL": g,
         "GTSPEED": g.copy(), "GTVA": g.copy(), "GTREST": o.copy(), "SHUF": rng.permutation(g), "LABELS": g.copy()}
    return z, {"k_ci": z["ci"], "k_t0": z["t0"], "k_dv": z["dv"], "k_dv_hat": o}


def test_bsm_codecarry_wrapper_reads_the_two_codecarry_files_unchanged(tmp_path):
    import bsm_codecarry as CCW
    rng = np.random.default_rng(5)
    for a, so in (("BSM_s0", 0.30), ("BSM_s1", 0.35)):
        z, key = _cc_arm(rng, 0.8, so)
        np.savez(tmp_path / f"{a}_code.npz", **z)
        np.savez(tmp_path / f"KEY_{a}_key.npz", **key)
    out = str(tmp_path / "RESULT_CODECARRY_BSM.json")
    res = CCW.read(out_dir=str(tmp_path), result=out)
    assert res["controls"]["P0"] is True and res["controls_own_pass"] is True and res["controls_all_pass"] is True
    g = [res["arms"][a]["conditions"]["OWN"]["g"] for a in ("BSM_s0", "BSM_s1")]
    assert 0.2 < g[0] < 0.4 and 0.25 < g[1] < 0.45                                              # the planted OWN share is read back
    assert R.g_head_read(out)["head_name"] == "HEAD-READS"
    z, key = _cc_arm(rng, 0.8, 0.30)
    key["k_dv_hat"] = key["k_dv_hat"] + 1.0                                                      # the key rows differ from the OWN condition: C0 fails and the head is NOT-READ
    np.savez(tmp_path / "KEY_BSM_s1_key.npz", **key)
    np.savez(tmp_path / "BSM_s1_code.npz", **z)
    res = CCW.read(out_dir=str(tmp_path), result=out)
    assert res["controls"]["BSM_s1"]["C0"] is False and res["controls_own_pass"] is False and R.g_head_read(out)["head_name"] == "NOT-READ"
    src = open(HERE + "/bsm_codecarry.py", encoding="utf-8").read()
    assert "codecarry_read.py" in src and "NR + \"/codecarry\"" in src and "import codecarry" not in src
    for p in ("codecarry.py", "codecarry_read.py"):
        assert hashlib.sha256(open(R.CODECARRY_DIR + "/" + p, "rb").read()).hexdigest()               # the two files are read-only inputs, present


def test_along_sup_counts_per_arm_and_the_ratio_to_bs(tmp_path):
    for a, n, tf in (("BS_s0", 20, None), ("BS_s1", 20, None), ("BSM_s0", 16, 4), ("BSM_s1", 15, 5)):
        d = tmp_path / a / "train"
        d.mkdir(parents=True)
        write_log(str(d / "train_log.jsonl"), [dict({"step": 50 * (i + 1), "along_sup": 0.5, "along_sup_n": n}, **({"along_sup_tf": tf} if tf is not None else {})) for i in range(60)])
    r = R.along_sup_counts(str(tmp_path))
    assert r["arms"]["BSM_s0"]["along_sup_n_mean"] == 16 and r["arms"]["BSM_s0"]["along_sup_tf_positive_lines"] == 60 and r["arms"]["BSM_s0"]["along_sup_tf_sum"] == 240
    assert r["arms"]["BS_s0"]["along_sup_tf_lines"] == 0 and r["arms"]["BS_s0"]["along_sup_tf_mean"] is None
    assert abs(r["BSM_vs_BS_along_sup_n_mean_ratio_s0"] - 0.8) < 1e-12 and abs(r["BSM_vs_BS_along_sup_n_mean_ratio_s1"] - 0.75) < 1e-12
    assert "not_read" in R.along_sup_counts(str(tmp_path / "none"))["arms"]["BSM_s0"]


# ------------------------------------------------------------------ the meaning table, written verbatim
def test_meaning_table_is_the_prereg_table_verbatim_and_routes_as_written():
    txt = open(R.PREREG_FILE, encoding="utf-8").read()
    for r in R.MEANING_TABLE:
        assert f"| {r['primary']} | {r['secondary']} | {r['next']} |" in txt, r
    assert len(R.MEANING_TABLE) == 6
    flat = " ".join(txt.split())
    for f in R.MEANING_FOOTNOTES:
        assert f in flat, f
    T = {(r["primary"], r["secondary"]): r["next"] for r in R.MEANING_TABLE}
    c, t, r3, r4, ra, bl = [r["next"] for r in R.MEANING_TABLE][0], [r["next"] for r in R.MEANING_TABLE][1], [r["next"] for r in R.MEANING_TABLE][2], [r["next"] for r in R.MEANING_TABLE][3], [r["next"] for r in R.MEANING_TABLE][4], [r["next"] for r in R.MEANING_TABLE][5]
    M = R.meaning_of
    assert M("M-CLEARS", "MASK-HURTS", "HEAD-FLAT") == [c] and M("M-TRADES", "MASK-HELPS", "HEAD-READS") == [t] and M("M-RAISES", "MASK-HELPS", "HEAD-READS") == [ra] and M("BLOCKED", "-", "-") == [bl]
    for nm in ("M-NO-EFFECT", "UNRESOLVED"):
        assert M(nm, "MASK-HELPS", "HEAD-READS") == [r3] and M(nm, "MASK-HELPS", "HEAD-PARTIAL") == [r3]
        assert M(nm, "MASK-HELPS", "HEAD-FLAT") == [r4] and M(nm, "MASK-NONE", "HEAD-READS") == [r4] and M(nm, "MASK-HURTS", "HEAD-PARTIAL") == [r4]
        assert M(nm, "MASK-TRADES", "HEAD-READS") == [r4] and M(nm, "UNRESOLVED", "HEAD-PARTIAL") == [r4]                # routes like MASK-NONE (the footnote)
        assert M(nm, "NOT-READ", "HEAD-READS") == [r3, r4] and M(nm, "MASK-HELPS", "NOT-READ") == [r3, r4] and M(nm, None, None) == [r3, r4]
    assert M("nonsense", "MASK-NONE", "HEAD-FLAT") == [] and len(T) == 6
    assert "the mask is a real lever" in r3 and "teacher-forced rows were not what kept the head flat" in r4
    g = " ".join(R.STATED_GUESS.split())
    core = g[:g.index(" (HYPOTHESIS")]
    assert core in flat and "less likely than not" in core and "about 20 % below BS's" in core


def test_the_prereg_numbers_are_the_code_numbers_for_the_bsm_tables():
    txt = " ".join(open(R.PREREG_FILE, encoding="utf-8").read().split())
    assert "HEAD-READS: g_head >= 0.10 on both seeds. HEAD-FLAT: g_head < 0.06 on both seeds." in txt and (R.HEAD_READS, R.HEAD_FLAT) == (0.10, 0.06)
    assert "NON-INFERIOR when D_MF's interval upper end is below +0.248 m" in txt and R.F_CARD == R.MASK_F == 0.248
    assert "D_MA <= -F AND its interval below 0 AND both seeds' D_MA below 0 AND D_MAF's upper end below +F" in txt
    assert "D_MA >= +F AND its interval above 0 AND both seeds' D_MA above 0" in txt and "the whole D_MA interval inside +/- F" in txt
    assert "`along_sup_tf` > 0 in at least 50 of the 60 log lines" in txt and (R.MIN_TF_LINES, R.N_LOG_LINES) == (50, 60)
    assert "`--along-sup-code own`" in txt and (R.BSM_W, R.BSM_K, R.BSM_CODE) == (1.0, "swap", "own")
    assert R.PREREG[R.PREREG_FILE] == "8d24c57c06650a5724f262bca35fca5575d417220282527b91c17d1d8187417f" and RUN.PREREG_SHA == R.PREREG[R.PREREG_FILE]
    assert R.CODE_PROBE_KEYS[0] == "along_sup_code_probe"
    assert R.PREREG[R.PREREG_BASE_FILE].startswith("da9f8c0d") and R.PREREG[R.PREREG_AM1_FILE].startswith("22fa0c27") and len(R.PREREG) == 3            # P0: the three files


# ------------------------------------------------------------------ C1 with BS's block, C2 with the code probe, C3 with the mask counters
def test_c1_needs_the_bs_block_equal():
    ps, d0 = REF["D_T9r"]["per_seed_D"], REF["D_T9r"]["D"]
    Dd = D(d0, -0.8, -0.3, list(ps))
    assert R.c1_eval(Dd, REF, MAN_OK, bs={"equal": True})["pass"] is True
    for bs in (None, {}, {"equal": False}, {"equal": "EQUAL"}, {"equal": 1}):
        r = R.c1_eval(Dd, REF, MAN_OK, bs=bs)
        assert r["pass"] is False and r["bs_block_equal"] is False and r["manifest_equal"] is True, bs
    assert R.c1_eval(Dd, REF, MAN_BAD, bs={"equal": True})["pass"] is False                    # T9r's block must be EQUAL as well


def test_c1_t9r_runs_the_bs_block_check_itself(monkeypatch):
    Dref = {"D": REF["D_T9r"]["D"], "ci95": [-0.8, -0.3], "per_seed_D": list(REF["D_T9r"]["per_seed_D"])}
    monkeypatch.setattr(R, "primary", lambda *a, **k: (Dref, None, None))
    monkeypatch.setattr(R, "manifest_check", lambda *a, **k: MAN_OK)
    asked = []
    monkeypatch.setattr(R, "bs_block_check", lambda *a, **k: (asked.append(1), {"equal": False})[1])
    r = R.c1_t9r()
    assert asked == [1] and r["pass"] is False and r["bs_block_equal"] is False and r["reproduced_to_4dp"] is True
    monkeypatch.setattr(R, "bs_block_check", lambda *a, **k: (asked.append(1), {"equal": True})[1])
    assert R.c1_t9r()["pass"] is True and len(asked) == 2


GOOD_CODE_PROBE = {"p_gt": 0.5, "n_labelled": 64, "n_own_rows": 20, "n_label_rows": 18, "max_abs_term_diff": 2e-8, "tol": 1e-6}     # the trainer's own record schema (no verdict key)
GOOD_SC = {"along_head_probe": GOOD_PROBE, "along_sup_code_probe": GOOD_CODE_PROBE}


def test_c2_code_probe_rules():
    P = R.code_probe_problems
    assert P(GOOD_SC) == [] and P({"along_sup_code": dict(GOOD_CODE_PROBE)}) == [] and P({"probes": {"along_sup_code_probe": dict(GOOD_CODE_PROBE)}}) == []     # the key is read tolerantly
    assert any("no along_sup_code probe" in x for x in P({"along_head_probe": GOOD_PROBE}))                         # absent: FAIL
    assert P(None) and P({}) and P({"along_sup_code_probe": True}) and P({"along_sup_code_probe": None})
    bad = lambda **kw: P({"along_sup_code_probe": dict(GOOD_CODE_PROBE, **kw)})  # noqa: E731
    assert bad(**{"pass": False}) and bad(**{"pass": "yes"}) and not bad(**{"pass": True}) and bad(n_own_rows=0) and bad(n_label_rows=0) and bad(n_labelled=0)
    assert bad(max_abs_term_diff=1.1e-6) and bad(tol=1e-5) and bad(tol=0.0) and bad(p_gt=0.2) and bad(max_abs_term_diff=-1e-9)
    assert not bad(max_abs_term_diff=1e-6) and not bad(n_own_rows=1, n_label_rows=1) and not bad(extra_key=3)
    for k in GOOD_CODE_PROBE:                                                                                          # every required key missing in turn fails
        assert P({"along_sup_code_probe": {x: v for x, v in GOOD_CODE_PROBE.items() if x != k}}), k
    assert bad(n_own_rows=float("nan")) and bad(max_abs_term_diff=None) and bad(tol=float("nan")) and bad(n_label_rows=True)


def test_c2_code_probe_schema_is_the_trainers_own_record():
    """The required keys are exactly the keys of the dict tree_bsm's along_sup_code_probe returns (read from source); the fixture carries them."""
    import re
    src = open("F:/TanitAD-scratch/rollhist/deepbank/tree_bsm/stack/scripts/v8f_mini_train.py", encoding="utf-8").read()
    i = src.index("def along_sup_code_probe(")
    j = src.index("\ndef ", i + 10)
    rets = re.findall(r"\n    return (\{[^\n]*\})", src[i:j])
    assert len(rets) == 1, rets
    keys = re.findall(r'"(\w+)":', rets[0])
    assert set(keys) == set(R.CODE_PROBE_REQUIRED) == set(GOOD_CODE_PROBE), (keys, R.CODE_PROBE_REQUIRED)
    assert "ZZDVB-REFUSEDZZ along-sup-code" in src                                                                    # a failed probe exits before the record is written


def test_c2_check_requires_the_code_probe(tmp_path):
    import hashlib as hl
    for a in ("BSM_s0", "BSM_s1"):
        d = tmp_path / a / "selfcheck"
        d.mkdir(parents=True)
        (d / "selfcheck.json").write_text(json.dumps(GOOD_SC))
        (d / "asup_bs.json").write_text(json.dumps(good_asup(a, hl.sha256((d / "selfcheck.json").read_bytes()).hexdigest())))
    assert R.c2_check(str(tmp_path))["pass"] is True
    d = tmp_path / "BSM_s1" / "selfcheck"
    (d / "selfcheck.json").write_text(json.dumps({"along_head_probe": GOOD_PROBE}))                                   # no code probe (and the asup record no longer bound)
    (d / "asup_bs.json").write_text(json.dumps(good_asup("BSM_s1", hl.sha256((d / "selfcheck.json").read_bytes()).hexdigest())))
    r = R.c2_check(str(tmp_path))
    assert r["pass"] is False and not r["arms"]["BSM_s1"]["asup_problems"] and any("along_sup_code probe" in x for x in r["arms"]["BSM_s1"]["problems"]) and r["arms"]["BSM_s0"]["pass"] is True
    (d / "selfcheck.json").write_text(json.dumps(dict(GOOD_SC, along_sup_code_probe=dict(GOOD_CODE_PROBE, **{"pass": False}))))
    (d / "asup_bs.json").write_text(json.dumps(good_asup("BSM_s1", hl.sha256((d / "selfcheck.json").read_bytes()).hexdigest())))
    assert R.c2_check(str(tmp_path))["pass"] is False
    (d / "selfcheck.json").write_text(json.dumps(GOOD_SC))
    (d / "asup_bs.json").write_text(json.dumps(good_asup("BSM_s1", hl.sha256((d / "selfcheck.json").read_bytes()).hexdigest())))
    assert R.c2_check(str(tmp_path))["pass"] is True


def test_c3_mask_counter_on_at_least_50_of_60_lines(tmp_path):
    f = str(tmp_path / "log.jsonl")
    line = lambda i, tf: dict({"step": 50 * (i + 1), "ade": 3.0, "along_sup": 0.5, "along_sup_n": 20}, **({} if tf is None else {"along_sup_tf": tf}))  # noqa: E731
    write_log(f, [line(i, 5) for i in range(60)])
    assert R.along_sup_log_problems(f) == []
    write_log(f, [line(i, 5 if i < 50 else 0) for i in range(60)])
    assert R.along_sup_log_problems(f) == []                                                    # exactly 50 of the 60 lines: enough
    write_log(f, [line(i, 5 if i < 49 else 0) for i in range(60)])
    assert any("along_sup_tf" in x for x in R.along_sup_log_problems(f))                         # 49 of 60: not enough
    write_log(f, [line(i, None) for i in range(60)])
    assert any("along_sup_tf" in x for x in R.along_sup_log_problems(f))                         # BS's log shape: no counter at all
    for junk in (float("nan"), -3, "5", None, True):
        write_log(f, [line(i, junk if i < 11 else 5) for i in range(60)])
        got = R.along_sup_log_problems(f)
        if junk is True:
            continue                                                                              # JSON true is read as a number by Python; not a log shape the trainer writes
        assert any("along_sup_tf" in x for x in got), junk                                        # 49 valid lines only
    write_log(f, [line(i, 5) for i in range(49)])
    assert any("along_sup_tf" in x for x in R.along_sup_log_problems(f))                         # a log of 49 lines cannot hold 50


def test_c3_lever_rule_has_the_code_lever(tmp_path):
    f = str(tmp_path / "summary.json")
    good = {"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own"}
    open(f, "w").write(json.dumps({"levers": {"along_sup": good}}))
    assert R.along_sup_lever_problems(f) == []
    for bad in (dict(good, along_sup_code="any"), {k: v for k, v in good.items() if k != "along_sup_code"}, dict(good, w_along_sup=4.0), dict(good, w_along_sup=0.5), dict(good, along_sup_windows="all"),
                dict(good, along_sup_code="OWN"), {"w_along_sup": 1.0, "along_sup_windows": "swap"}):
        open(f, "w").write(json.dumps({"levers": {"along_sup": bad}}))
        assert R.along_sup_lever_problems(f), bad
    open(f, "w").write(json.dumps({"levers": {}}))
    assert R.along_sup_lever_problems(f)
    assert R.along_sup_lever_problems(str(tmp_path / "absent.json"))


# ------------------------------------------------------------------ the kinds read in place, the head fit split, the driver floors
def test_kinds_read_in_place_are_registered():
    assert R.SP.DUMP_ROOT["BSM"] == R.OUT_T1 and R.SP.DUMP_ROOT["BS"] == R.BS_T1
    assert R.SP.DUMP_ROOT["BS4"].endswith("/next_recov/bs4r/out/t1") and R.SP.REC["BS4"][1].endswith("/bs4r/replay/REC_BS4_s1.npz")
    assert R.SP.DUMP_ROOT["RGW"].endswith("/next_recov/ridgehead_w/out/t1") and R.SP.REC["RGW"][0].endswith("/ridgehead_w/out/replay/REC_RW_s0.npz")
    for kind in ("BS4", "RGW"):
        for k in (0, 1):
            for form in ("RR50E1P30", "RR50E1"):
                assert os.path.isdir(f"{R.SP.DUMP_ROOT[kind]}/I10{kind}_{form}_s{k}"), (kind, form, k)
            assert os.path.isfile(R.SP.REC[kind][k]), (kind, k)
    assert R.SP.REC["BSM"][0] == f"{R.REPLAY}/REC_BSM_s0.npz"


def test_headfit_split_helpers():
    r = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    o = np.array([[1.0, 2.0], [3.0, 9.0], [5.0, 6.0]])
    assert H.own_row_mask(r, o).tolist() == [True, False, True]                                  # one differing entry makes a row teacher-forced
    assert H.own_row_mask(r, r.copy()).all() and not H.own_row_mask(r, r + 1e-9).any()          # exact equality, as the prereg's mask
    with pytest.raises(ValueError):
        H.own_row_mask(r, o[:2])
    y = np.array([1.0, -2.0, 0.5, 4.0, -1.0, 2.0])
    own = np.array([True, True, True, False, False, False])
    h = np.where(own, 0.5 * y, y)
    s = H.split_stats(h, y, own)
    assert abs(s["own_code_rows"]["g_fit"] - 0.5) < 1e-12 and abs(s["teacher_forced_rows"]["g_fit"] - 1.0) < 1e-12
    assert s["own_code_rows"]["n"] == 3 and s["teacher_forced_rows"]["n"] == 3 and s["split"]["n_own_code"] == 3 and s["split"]["n_teacher_forced"] == 3
    one = H.split_stats(h, y, np.array([True, False, False, False, False, False]))
    assert one["own_code_rows"]["n"] == 1 and "not_fitted" in one["own_code_rows"] and one["teacher_forced_rows"]["n"] == 5
    allown = H.split_stats(h, y, np.ones(6, bool))
    assert "not_fitted" in allown["teacher_forced_rows"] and allown["own_code_rows"]["n"] == 6
    src = open(HERE + "/headfit.py", encoding="utf-8").read()
    assert 'DB + ("/tree_bsm" if arm.startswith("BSM") else "/tree_bs")' in src and "m._code_pred, m.run_o = cp, ro" in src and "expected exactly 1 of each" in src
    assert '"own_code_rows"' in src and "**sp" in src


def test_headfit_beside_reports_the_split_and_reads_bs_files_in_place(tmp_path):
    d = str(tmp_path)
    sp = {"own_code_rows": {"n": 600, "g_fit": 0.4}, "teacher_forced_rows": {"n": 400, "g_fit": 0.9}, "split": {"n_own_code": 600}}
    for a in ("BSM_s0", "BSM_s1"):
        json.dump(dict({"n": 1000, "g_fit": 0.6, "pearson": 0.5, "skill": 0.2, "rows_sha256": "r", "pass": True}, **sp), open(f"{d}/HEADFIT_{a}.json", "w"))
    fb = tmp_path / "bs4r"
    fb.mkdir()
    for a in ("BS_s0", "BS_s1", "BS4_s0", "BS4_s1"):
        json.dump({"n": 1100, "g_fit": 0.2, "rows_sha256": "r", "pass": True}, open(f"{fb}/HEADFIT_{a}.json", "w"))
    r = R.headfit_beside(d, fallback=fb.as_posix())                           # forward slashes, as the read's real fallback (BS4_DIR) is written
    assert r["arms"]["BSM_s0"]["own_code_rows"]["g_fit"] == 0.4 and r["arms"]["BSM_s0"]["teacher_forced_rows"]["g_fit"] == 0.9
    assert r["arms"]["BS_s0"]["g_fit"] == 0.2 and r["arms"]["BS4_s1"]["source"].endswith("/bs4r/HEADFIT_BS4_s1.json")
    assert r["same_rows_BS_vs_BSM"]["s0"] == {"same_rows": True, "n_BS": 1100, "n_BSM": 1000}
    assert all("not_read" in v for k, v in R.headfit_beside(str(tmp_path / "nowhere"), fallback=str(tmp_path / "nowhere2"))["arms"].items())
    assert R.HEADFIT_KEYS[-3:] == ("own_code_rows", "teacher_forced_rows", "split")


def test_driver_floors_are_the_measured_peak_plus_six_gib():
    src = open(HERE + "/run_bsm_read.py", encoding="utf-8").read()
    import re
    used = set(re.findall(r'floor\("(\w+)"\)', src))
    assert used == {"roll", "replay", "dvhat", "headfit", "engine", "read"} and used <= set(RUN.STEP_PEAK_GIB) and {"codecarry", "key"} <= set(RUN.STEP_PEAK_GIB) and "floor(floor_kind)" in src
    assert RUN.MARGIN_GIB == 6.0 and RUN.STEP_PEAK_GIB["roll"] + RUN.MARGIN_GIB == 12.6 and RUN.STEP_PEAK_GIB["replay"] == 4.1 and RUN.STEP_PEAK_GIB["headfit"] == 7.0
    assert "return a.start_gib if a.start_gib is not None else STEP_PEAK_GIB[kind] + MARGIN_GIB" in src and src.count("a.start_gib") == 2 and "default=None" in src                                       # the override, nothing else reads the old fixed floor
    for step in ("codecarry", "key"):
        assert f'("{step}", "{step}", ' in src
    marks = ["dvhat_{arm}", 'run("codecarry_read"', "headfit_{arm}", "bs_block_check", '/bsm_engine.py"', 'read_step("read")']
    idx = [src.index(m) for m in marks]
    assert idx == sorted(idx), dict(zip(marks, idx))
    assert RUN.CC_DIR.endswith("/next_recov/codecarry") and RUN.CC_OUT == RUN.HERE + "/codecarry_out" and 'CC_OUT = HERE + "/codecarry_out"' in src and 'HERE + "/bsm_codecarry.py", "read"' in src


def test_main_banks_the_primary_with_the_fresh_clause_before_any_secondary():
    src = open(HERE + "/bsm_read.py", encoding="utf-8").read()
    i = src.index("res[\"name\"] = name_of(D, ok, F_CARD, DF)")
    j = src.index("res[\"secondary_1\"]")
    k = src.index("res[\"secondary_2\"]")
    b = src.index("res[\"blind_reads\"]")
    assert src.index("DF = delta(bB, bC, \"fa\")") < i < j < k < b
    assert "# primary banked before the secondaries" in src
    assert 'res["D_M"], res["D_MF"] = D, DF' in src and 'res["meaning_committed"], res["meaning_footnotes"] = MEANING_TABLE, MEANING_FOOTNOTES' in src
    assert 'bs["BSM_minus_BS4_along_excess"]' in src and 'bs["RW_minus_BSM_aged_part"]' in src and 'bs["along_sup_n_and_tf_per_arm"]' in src and 'res["C6_launch_gate"]' in src
    assert src.count('blk("BS4", k)') == 1 and src.count('blk("RGW", k)') == 3


def test_port_check_reproduces_RESULT_BS4_and_the_fresh_part_reads_on_real_files():
    """the ported read pointed at BS4 (read in place from next_recov/bs4r) instead of BSM reproduces bs4r/RESULT_BS4.json's D_S4, CI, per-seed values and the BS4 - BS beside exactly; PORT_CHECK_BS4.json"""
    need_mem()
    full = json.load(open(R.BS4_DIR + "/RESULT_BS4.json", encoding="utf-8"))
    ref = full["D_S4"]
    d, bA, bC = R.primary("BS4", "T9r")
    mx = max(abs(d["D"] - ref["D"]), *[abs(a - b) for a, b in zip(d["ci95"], ref["ci95"])], *[abs(a - b) for a, b in zip(d["per_seed_D"], ref["per_seed_D"])])
    assert mx <= 1e-9 and d["n_windows_per_seed"] == ref["n_windows_per_seed"] and d["n_episodes"] == ref["n_episodes"] == 141
    assert NAME(d, True) == "M-NO-EFFECT" and full["name"] == "S-NO-EFFECT"                       # the BS4 read's name vocabulary was S-*; the table is the same
    bs = full["beside_names_nothing"]
    x = R.delta(bA, [R.blk("BS", k) for k in (0, 1)], "ex_a")
    assert abs(x["D"] - bs["BS4_minus_BS_along_excess"]["D"]) <= 1e-9
    DF = R.delta(bA, bC, "fa")
    assert np.isfinite(DF["D"]) and np.isfinite(DF["ci95"]).all() and abs(R.delta(bA, bC, "ra")["D"] - DF["D"] - d["D"]) <= 1e-9
    sec1 = R.secondary_1(bA, [R.blk("BS", k) for k in (0, 1)])
    rw = [R.blk("RGW", k) for k in (0, 1)]
    assert set(rw[0]["keys"]) == set(R.blk("T9r", 0)["keys"]) and sec1["name"] in ("MASK-HELPS", "MASK-TRADES", "MASK-NONE", "MASK-HURTS", "UNRESOLVED")
    json.dump({"D_S4_port": d, "RESULT_BS4_D_S4": ref, "max_abs_diff": mx, "name_port": NAME(d, True), "name_RESULT_BS4": full["name"], "D_part_fresh_BS4_minus_T9r_(fa)": DF, "BS4_minus_BS_along_excess_port": x,
               "BS4_minus_BS_along_excess_RESULT_BS4": bs["BS4_minus_BS_along_excess"], "secondary_1_name_BS4_minus_BS_(not_a_BSM_number)": sec1["name"], "RW_keys_equal_T9r_keys": True}, open(HERE + "/PORT_CHECK_BS4.json", "w"), indent=1)
