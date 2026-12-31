"""tests of rw_read.py on SYNTHETIC dumps (141 episodes x 3 windows x 2 seeds, aged and fresh, arms RGW and BS): every name reachable and exact at its boundary, a deliberate-regression arm for EVERY control
(each mutation turns the name BLOCKED), and the whole read end to end.  Nothing is written into RW/ (a temp world, patched into the modules).
run: python -I -X utf8 -m pytest -q test_rw_read.py --basetemp C:/Users/Admin/deepbank/rw_bt"""
import glob
import json
import os
import shutil
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fit_rw as FW  # noqa: E402
import rw_read as RW  # noqa: E402
import rw_roll as RR  # noqa: E402

SP, BR, FIT = RW.SP, RW.BR, RW.FIT
REAL_BS_T1 = RR.BS_T1
N_EP, PER, DIM = 141, 3, 24
N = N_EP * PER
EARLY = list(range(3, 32, 4))
NF_TRAIN = N_EP * (len(EARLY) + PER)                      # fresh training rows: 3..31 + the aged windows


def shifts(delta, noise=0.0, seed=0, ep_noise=0.0):
    """per (seed, episode, window) along shift of BS (3.0 m) and of RW (BS + delta)"""
    def f(k):
        rng = np.random.default_rng(100 + k + seed)
        sb = 3.0 + rng.normal(size=(N_EP, PER)) * 0.05
        d = delta[k] if isinstance(delta, (list, tuple)) else delta
        return sb, sb + d + rng.normal(size=(N_EP, PER)) * noise + np.where(np.random.default_rng(900 + k).random((N_EP, 1)) < 0.5, -1.0, 1.0) * ep_noise
    return f


def write_run(root, kind, age, k, s=None, drop_window=None):
    """a dump folder in lever 3's layout; straight reference track along x, cl = g + the along shift s (aged: REL_along_aged; fresh: F_along_fresh) or g when s is None"""
    key = RR.run_key(kind, age, k)
    d = f"{root}/{key}/dump_{key}_m10_causal_heads"
    os.makedirs(d, exist_ok=True)
    kk = np.arange(30)
    for e in range(N_EP):
        g = np.zeros((PER, 30, 2))
        g[:, :, 0] = (kk + 1) * 0.5
        cl = g.copy()
        if s is not None:
            cl[:, :, 0] += s[e][:, None]
        ws = np.array([10, 20, 30])
        if drop_window == e:
            g, cl, ws = g[:-1], cl[:-1], ws[:-1]
        n = len(ws)
        np.savez(f"{d}/ep{e:04d}.npz", g=g, ws=ws, eid=np.full(n, e), clip_index=np.full(n, e), v0=np.full(n, 5.0), cl=cl, ol=cl + 0.1, fl=cl - 0.1, ha0=g)


def write_rec(path, k):
    ci = np.repeat(np.arange(N_EP), PER)
    t0 = np.tile([10, 20, 30], N_EP)
    own = np.zeros((N, 31, 4))
    np.savez(path, ci=ci, t0=t0, own=own, logged=own.copy(), gt=np.zeros((N, 30, 2)), dpos=np.zeros(N), dpsi_deg=np.zeros(N), dv=np.random.default_rng(k).normal(size=N))


class World:
    pass


def dump_dir_of(root, kind, age, k):
    return glob.glob(f"{root}/{RR.run_key(kind, age, k)}/dump_*")[0]


def build_world(tmp_path, d_aged=-0.5, d_fresh=0.0):
    w = World()
    w.root = tmp_path
    w.t1, w.bs_t1, w.out, w.replay, w.rec = (str(tmp_path / x) for x in ("t1", "bs_t1", "out", "replay", "out/rec"))
    for d in (w.t1, w.bs_t1, w.out, w.replay, w.rec):
        os.makedirs(d, exist_ok=True)
    fa, ff = shifts(d_aged, noise=0.02), shifts(d_fresh, noise=0.02, seed=7)
    for k in (0, 1):
        sb, sr = fa(k)
        fb, fr = ff(k)
        for age in ("aged", "fresh"):
            write_run(w.bs_t1, "BS", age, k, sb if age == "aged" else fb * 0)
            write_run(w.bs_t1, "T9r", age, k, sb if age == "aged" else fb * 0)
            shutil.copy(f"{REAL_BS_T1}/{RR.run_key('BS', age, k)}/argv.txt", f"{w.bs_t1}/{RR.run_key('BS', age, k)}/argv.txt")        # the real BS argv: the C5 reference
        write_run(w.t1, RR.KIND, "aged", k, sr)
        write_run(w.t1, RR.KIND, "fresh", k, (fr - fb) + 0.0)                                         # RW fresh = BS fresh (0) + the planted fresh shift
        write_rec(f"{w.replay}/REC_RW_s{k}.npz", k)
    rng = np.random.default_rng(5)
    for k in (0, 1):
        ci = np.repeat(np.arange(N_EP), PER).astype(np.float64)
        t0 = np.tile([35, 39, 43], N_EP).astype(np.float64)
        h = rng.normal(size=(N, DIM)) * 2 + 1
        y = h[:, :3].sum(1) * 0.2 + rng.normal(size=N) * 0.1
        own = rng.uniform(2, 20, N)
        np.savez(f"{w.rec}/BS_s{k}_h.npz", h_own=h.astype(np.float32), ci=ci, t0=t0, dv=-y, own_v=own, has=np.ones(N))
        np.savez(f"{w.rec}/BS_s{k}_code.npz", ci=ci, t0=t0, dv=-y, own_v=own, logged_v=own + y, has=np.ones(N))
        # fresh training recording (identity, BS's own head)
        cf = np.repeat(np.arange(N_EP), len(EARLY) + PER)
        tf = np.tile(EARLY + [35, 39, 43], N_EP)
        hf = (rng.normal(size=(len(cf), DIM)) * 2 + 1).astype(np.float32)
        rd = f"{w.t1}/{RR.run_key(RR.KIND, 'fresh_train', k)}"
        os.makedirs(rd, exist_ok=True)
        np.savez(f"{rd}/rw_first_call.npz", ci=cf, t0=tf, dv=np.zeros(len(cf)), own_v=rng.uniform(2, 20, len(cf)), h=hf, dv_hat=np.zeros(len(cf)), n_bad=0, mode=np.asarray("identity"))
        js = FW.fit_seed(k, w.rec, f"{rd}/rw_first_call.npz", w.out, f"{w.out}/FIT_ROWS.json", None, N, NF_TRAIN)
        assert js["C3"]["both_forms_of_a_clip_share_a_fold"]
        z = np.load(f"{w.out}/readout_s{k}.npz")
        for age, n_ in (("aged", N), ("fresh", N)):
            he = rng.normal(size=(N, DIM)).astype(np.float32) * 2 + 1
            dv_hat = (((he.astype(np.float64) - z["mu"]) / z["sd"]) @ z["w"] + float(z["b"]))
            od = f"{w.t1}/{RR.run_key(RR.KIND, age, k)}"
            os.makedirs(od, exist_ok=True)
            dv = np.load(f"{w.replay}/REC_RW_s{k}.npz")["dv"] if age == "aged" else np.zeros(N)
            np.savez(f"{od}/rw_first_call.npz", ci=np.repeat(np.arange(N_EP), PER), t0=np.tile([10, 20, 30], N_EP), dv=dv, own_v=own, h=he, dv_hat=dv_hat, n_bad=0, mode=np.asarray("readout"))
            json.dump({"mode": "readout", "readout_file": f"{w.out}/readout_s{k}.npz", "readout_sha256": RW.sha256_file(f"{w.out}/readout_s{k}.npz"), "seed": k, "age": age, "smoke_clips": 0}, open(f"{od}/RW_READOUT.json", "w"))
            a = RR.rw_argv(age, k, out_root=w.t1)
            open(f"{od}/argv.txt", "w").write("\n".join(a) + "\n")
    src = dump_dir_of(w.bs_t1, "BS", "aged", 0)                                                       # C1: the full-grid identity dump = a true copy of BS's
    dstf = f"{w.out}/c1full/{RR.run_key(RR.KIND, 'aged', 0)}/dump_x"
    os.makedirs(dstf)
    for e in range(N_EP):
        shutil.copy(f"{src}/ep{e:04d}.npz", dstf)
    json.dump({"mode": "identity", "readout_file": None, "readout_sha256": None, "seed": 0, "age": "aged", "smoke_clips": 0}, open(f"{w.out}/c1full/{RR.run_key(RR.KIND, 'aged', 0)}/RW_READOUT.json", "w"))
    return w


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    root = tmp_path_factory.mktemp("rwworld")
    build_world(root / "w")
    return root / "w"


@pytest.fixture
def world(template, tmp_path, monkeypatch):
    root = tmp_path / "w"
    shutil.copytree(template, root)
    w = World()
    w.root = root
    w.t1, w.bs_t1, w.out, w.replay, w.rec = (str(root / x) for x in ("t1", "bs_t1", "out", "replay", "out/rec"))
    for k in (0, 1):                                                  # the fit log of the template names the template's files: point it at this copy
        fj = f"{w.out}/fit_s{k}.json"
        js = json.load(open(fj))
        js["inputs"]["h_file_fresh"] = f"{w.t1}/{RR.run_key(RR.KIND, 'fresh_train', k)}/rw_first_call.npz"
        json.dump(js, open(fj, "w"))
    monkeypatch.setitem(SP.DUMP_ROOT, RR.KIND, w.t1)
    monkeypatch.setitem(SP.DUMP_ROOT, "BS", w.bs_t1)
    monkeypatch.setitem(SP.DUMP_ROOT, "T9r", w.bs_t1)
    for kd in (RR.KIND, "BS", "T9r"):
        monkeypatch.setitem(SP.REC, kd, [f"{w.replay}/REC_RW_s{k}.npz" for k in (0, 1)])
    monkeypatch.setattr(RW, "OUT_T1", w.t1)
    monkeypatch.setattr(RW, "OUT", w.out)
    monkeypatch.setattr(RW, "REPLAY", w.replay)
    monkeypatch.setattr(RW, "FIT_ROWS", f"{w.out}/FIT_ROWS.json")
    monkeypatch.setattr(RW, "N_WIN", N)
    monkeypatch.setattr(RW, "N_WIN_FRESH", N)
    monkeypatch.setattr(FW, "AGED_DIR", w.rec)
    monkeypatch.setattr(FW, "N_AGED", N)
    monkeypatch.setattr(FW, "N_FRESH", NF_TRAIN)
    monkeypatch.setattr(RR, "OUT_T1", w.t1)
    monkeypatch.setattr(RR, "BS_T1", w.bs_t1)
    monkeypatch.setattr(RW, "FAMILIES_FILE", str(root / "absent_families.json"))
    return w


def run_controls(w):
    return {"P0": RW.p0(), "C1": RW.c1_identity(c1_root=w.out + "/c1full", bs_t1=w.bs_t1), "C2": RW.c2_first_call(t1=w.t1, out=w.out, replay=w.replay), "C3": RW.c3_fit(aged_dir=w.rec, out=w.out),
            "C4": RW.c4_keys(), "C5": RR.c5_from_disk(w.t1, w.bs_t1)}


def blocked(world):
    c = run_controls(world)
    DA, DF, _, _ = RW.primary()
    return RW.name_of(DA, DF, RW.controls_ok(c)), c


def D(d, lo, hi, per):
    return {"D": d, "ci95": [lo, hi], "per_seed_D": list(per)}


F = RW.F_CARD
GOOD_F, BAD_F = D(0.0, -0.1, 0.1, [0.0, 0.0]), D(0.3, 0.2, 0.4, [0.3, 0.3])


# ------------------------------------------------------------------ names
def test_names_every_name_reachable_and_boundaries():
    low = D(-0.5, -0.7, -0.3, [-0.4, -0.6])
    assert RW.name_of(low, GOOD_F, True) == "W-LOWERS"
    assert RW.name_of(D(-F, -0.4, -0.01, [-0.2, -0.3]), GOOD_F, True) == "W-LOWERS"                    # D == -F is enough (<=)
    assert RW.name_of(D(-F + 1e-9, -0.4, -0.01, [-0.2, -0.3]), GOOD_F, True) == "UNRESOLVED"
    assert RW.name_of(D(-0.5, -0.7, 0.0, [-0.4, -0.6]), GOOD_F, True) == "UNRESOLVED"                   # interval must be BELOW 0
    assert RW.name_of(D(-0.5, -0.7, -0.3, [-0.4, 0.1]), GOOD_F, True) == "UNRESOLVED"                    # both seeds below 0
    assert RW.name_of(low, BAD_F, True) == "W-TRADES"                                                    # fresh not non-inferior
    assert RW.name_of(low, D(0.2, 0.0, F, [0.2, 0.2]), True) == "W-TRADES"                               # upper end == F is NOT below F
    assert RW.name_of(low, D(0.2, 0.0, F - 1e-9, [0.2, 0.2]), True) == "W-LOWERS"
    assert RW.name_of(D(-0.5, -0.7, 0.0, [-0.4, -0.6]), BAD_F, True) == "UNRESOLVED"                     # the D_A part of W-LOWERS must hold for W-TRADES too
    assert RW.name_of(D(0.5, 0.3, 0.7, [0.4, 0.6]), GOOD_F, True) == "W-RAISES"
    assert RW.name_of(D(0.5, 0.3, 0.7, [0.4, 0.6]), BAD_F, True) == "W-RAISES"                           # the fresh clause is irrelevant to a raise
    assert RW.name_of(D(F, 0.01, 0.4, [0.2, 0.3]), GOOD_F, True) == "W-RAISES"
    assert RW.name_of(D(0.5, 0.0, 0.7, [0.4, 0.6]), GOOD_F, True) == "UNRESOLVED"
    assert RW.name_of(D(0.5, 0.3, 0.7, [0.4, -0.1]), GOOD_F, True) == "UNRESOLVED"
    assert RW.name_of(D(0.0, -0.1, 0.1, [0.0, 0.0]), GOOD_F, True) == "W-NO-EFFECT"
    assert RW.name_of(D(0.0, -0.1, 0.1, [0.0, 0.0]), BAD_F, True) == "W-NO-EFFECT"                       # names D_A alone, as the table says
    assert RW.name_of(D(0.0, -F, 0.1, [0.0, 0.0]), GOOD_F, True) == "UNRESOLVED"                         # the interval must be strictly inside
    assert RW.name_of(D(0.0, -0.1, F, [0.0, 0.0]), GOOD_F, True) == "UNRESOLVED"
    assert RW.name_of(low, GOOD_F, False) == "BLOCKED" and RW.name_of(D(0.0, -0.1, 0.1, [0.0, 0.0]), GOOD_F, False) == "BLOCKED"
    assert RW.name_of(low, None, True) == "BLOCKED" and RW.name_of(None, GOOD_F, True) == "BLOCKED"


def test_controls_gate_the_name():
    ok = {c: {"pass": True} for c in RW.REQUIRED_CONTROLS}
    assert RW.controls_ok(ok)
    for c in RW.REQUIRED_CONTROLS:
        assert not RW.controls_ok({**ok, c: {"pass": False}})
        assert not RW.controls_ok({k: v for k, v in ok.items() if k != c})
        assert not RW.controls_ok({**ok, c: {"pass": "yes"}})


def test_primary_recovers_the_planted_aged_and_fresh_parts_apart(tmp_path_factory, monkeypatch):
    w = build_world(tmp_path_factory.mktemp("sep") / "w", d_aged=-0.5, d_fresh=0.4)
    monkeypatch.setitem(SP.DUMP_ROOT, RR.KIND, w.t1)
    monkeypatch.setitem(SP.DUMP_ROOT, "BS", w.bs_t1)
    for kd in (RR.KIND, "BS"):
        monkeypatch.setitem(SP.REC, kd, [f"{w.replay}/REC_RW_s{k}.npz" for k in (0, 1)])
    DA, DF, _, _ = RW.primary()
    assert abs(DA["D"] + 0.5) < 0.02 and DA["n_episodes"] == N_EP and DA["ci95"][1] < 0
    assert abs(DF["D"] - 0.4) < 0.02 and DF["ci95"][0] > 0.2 and not RW.fresh_non_inferior(DF)
    assert RW.name_of(DA, DF, True) == "W-TRADES"
    DX = BR.delta([BR.blk(RR.KIND, k) for k in (0, 1)], [BR.blk("BS", k) for k in (0, 1)], "ex_a")      # beside: the H-ST-RH-1 excess = D_A - D_F
    assert abs(DX["D"] - (DA["D"] - DF["D"])) < 1e-9


@pytest.mark.parametrize("d_a,d_f,want", [(-0.5, 0.0, "W-LOWERS"), (-0.5, 0.5, "W-TRADES"), (0.0, 0.0, "W-NO-EFFECT"), (0.5, 0.0, "W-RAISES"), (-0.05, 0.0, "W-NO-EFFECT")])
def test_one_name_per_synthetic_dump(tmp_path_factory, monkeypatch, d_a, d_f, want):
    w = build_world(tmp_path_factory.mktemp("nm") / "w", d_aged=d_a, d_fresh=d_f)
    monkeypatch.setitem(SP.DUMP_ROOT, RR.KIND, w.t1)
    monkeypatch.setitem(SP.DUMP_ROOT, "BS", w.bs_t1)
    for kd in (RR.KIND, "BS"):
        monkeypatch.setitem(SP.REC, kd, [f"{w.replay}/REC_RW_s{k}.npz" for k in (0, 1)])
    DA, DF, _, _ = RW.primary()
    assert RW.name_of(DA, DF, True) == want, (DA, DF)


def test_unresolved_on_an_episode_noisy_dump(world):
    f = shifts(0.0, noise=0.02, ep_noise=2.0)
    for k in (0, 1):
        write_run(world.t1, RR.KIND, "aged", k, f(k)[1])
    DA, DF, _, _ = RW.primary()
    assert RW.name_of(DA, DF, True) == "UNRESOLVED"


def test_D_sign_mutant_goes_red(world):
    DA, DF, _, _ = RW.primary()
    DA2, DF2, _, _ = RW.primary(arm_kind="BS", ctl_kind=RR.KIND)
    assert RW.name_of(DA, DF, True) == "W-LOWERS" and RW.name_of(DA2, DF2, True) == "W-RAISES"


def test_primary_reads_aged_part_and_fresh_part_not_the_excess(world):
    seen = []
    o = BR.delta
    BR.delta = lambda bx, by, fam: (seen.append(fam), o(bx, by, fam))[1]
    try:
        RW.primary()
    finally:
        BR.delta = o
    assert seen == ["ra", "fa"]


def test_primary_control_side_is_BS(world):
    seen = []

    def fake(kind, k):
        seen.append(kind)
        return BR.blk(kind, k)
    RW.primary(blk_fn=fake)
    assert set(seen) == {RR.KIND, "BS"}


# ------------------------------------------------------------------ controls: all green, then one mutation each
def test_all_controls_pass_on_the_good_world(world):
    c = run_controls(world)
    assert {k: v["pass"] for k, v in c.items()} == {k: True for k in RW.REQUIRED_CONTROLS}, c
    assert RW.controls_ok(c) and blocked(world)[0] == "W-LOWERS"


def test_P0_mutants(tmp_path):
    pre, sha = tmp_path / "p.md", tmp_path / "p.sha256"
    shutil.copy(RW.PREREG_FILE, pre)
    shutil.copy(RW.PREREG_SHA_FILE, sha)
    assert RW.p0(str(pre), str(sha))["pass"]
    pre.write_bytes(pre.read_bytes() + b" ")
    assert not RW.p0(str(pre), str(sha))["pass"]
    shutil.copy(RW.PREREG_FILE, pre)
    sha.write_text("0" * 64 + " *p.md\n")
    assert not RW.p0(str(pre), str(sha))["pass"]
    assert not RW.p0(str(pre), str(tmp_path / "nope.sha256"))["pass"]
    assert not RW.p0(frozen="1" * 64)["pass"]
    assert RW.p0()["pass"]


def test_C1_mutants_each_turn_the_name_BLOCKED(world):
    assert blocked(world)[0] == "W-LOWERS"
    d = dump_dir_of(world.out + "/c1full", RR.KIND, "aged", 0)
    f = f"{d}/ep0140.npz"                                                                       # the LAST clip: a 10-clip smoke could never see it
    keep = dict(np.load(f, allow_pickle=True))
    for mut in ("tiny_float", "dropped_key", "shape", "nan"):
        z = dict(keep)
        if mut == "tiny_float":
            z["cl"] = z["cl"].copy()
            z["cl"][0, 5, 0] += 1e-12
        elif mut == "dropped_key":
            z.pop("ol")
        elif mut == "shape":
            z["cl"] = z["cl"][:-1]
        elif mut == "nan":
            z["fl"] = z["fl"].copy()
            z["fl"][0, 0, 0] = np.nan
        np.savez(f, **z)
        name, c = blocked(world)
        assert name == "BLOCKED" and not c["C1"]["pass"], mut
        np.savez(f, **keep)
    os.remove(f)                                                                                # 140 files instead of 141
    assert blocked(world)[0] == "BLOCKED"
    np.savez(f, **keep)
    assert blocked(world)[0] == "W-LOWERS"
    side = f"{world.out}/c1full/{RR.run_key(RR.KIND, 'aged', 0)}/RW_READOUT.json"
    sc = json.load(open(side))
    for key, val in (("mode", "readout"), ("smoke_clips", 10)):
        json.dump({**sc, key: val}, open(side, "w"))
        assert blocked(world)[0] == "BLOCKED", key
    json.dump(sc, open(side, "w"))
    assert blocked(world)[0] == "W-LOWERS"
    shutil.rmtree(world.out + "/c1full/" + RR.run_key(RR.KIND, "aged", 0))                      # no identity run at all
    assert blocked(world)[0] == "BLOCKED"


@pytest.mark.parametrize("age,k", [("aged", 1), ("fresh", 1), ("fresh", 0)])
def test_C2_mutants_each_turn_the_name_BLOCKED(world, age, k):
    fcf = f"{world.t1}/{RR.run_key(RR.KIND, age, k)}/rw_first_call.npz"
    keep = dict(np.load(fcf))
    for mut in ("dv_hat_off_2e-4", "dropped_row", "n_bad", "mode_identity", "h_changed"):
        z = dict(keep)
        if mut == "dv_hat_off_2e-4":
            z["dv_hat"] = z["dv_hat"].copy()
            z["dv_hat"][7] += 2e-4
        elif mut == "dropped_row":
            z = {kk: (v[:-1] if getattr(v, "ndim", 0) >= 1 else v) for kk, v in z.items()}
        elif mut == "n_bad":
            z["n_bad"] = np.asarray(1)
        elif mut == "mode_identity":
            z["mode"] = np.asarray("identity")
        elif mut == "h_changed":
            z["h"] = z["h"].copy()
            z["h"][3, 2] += 0.5
        np.savez(fcf, **z)
        name, c = blocked(world)
        assert name == "BLOCKED" and not c["C2"]["pass"], (age, mut)
    np.savez(fcf, **keep)
    z = dict(keep)
    z["dv_hat"] = z["dv_hat"] + 5e-5                                                            # inside the 1e-4 tolerance: still a pass
    np.savez(fcf, **z)
    assert blocked(world)[0] == "W-LOWERS"
    np.savez(fcf, **keep)
    ro = f"{world.out}/readout_s0.npz"
    z = dict(np.load(ro))
    z["w"] = z["w"] * 1.001                                                                     # a readout that is not the one rolled / logged
    np.savez(ro, **z)
    assert blocked(world)[0] == "BLOCKED"


def test_C3_mutants_each_turn_the_name_BLOCKED(world):
    fj = f"{world.out}/fit_s0.json"
    keep = json.load(open(fj))
    assert blocked(world)[0] == "W-LOWERS"
    for mut in ({"lambda": 7.0}, {"note": keep["note"] + " read grid_p30.json"}, {"eval_files_read_by_the_fit": ["x"]}, {"n_rows_by_form": {"aged": N, "fresh": NF_TRAIN - 1}}, {"readout_sha256": "0" * 64}):
        json.dump(dict(keep, **mut), open(fj, "w"))
        assert blocked(world)[0] == "BLOCKED", mut
    json.dump(keep, open(fj, "w"))
    assert blocked(world)[0] == "W-LOWERS"
    cf = f"{world.rec}/BS_s1_code.npz"                                                          # the sign on the AGED rows
    z = dict(np.load(cf))
    z["logged_v"] = z["logged_v"] + 1e-3
    np.savez(cf, **z)
    name, c = blocked(world)
    assert name == "BLOCKED" and not c["C3"]["seeds"]["s1"]["sign_ok"]
    z["logged_v"] = z["logged_v"] - 1e-3
    np.savez(cf, **z)
    assert blocked(world)[0] == "W-LOWERS"
    fresh = f"{world.t1}/{RR.run_key(RR.KIND, 'fresh_train', 0)}/rw_first_call.npz"             # a fresh recording that did not use BS's own head
    zf = dict(np.load(fresh))
    np.savez(fresh, **dict(zf, mode=np.asarray("readout")))
    name, c = blocked(world)
    assert name == "BLOCKED" and not c["C3"]["seeds"]["s0"]["fresh_recording_used_BS_own_head"]
    np.savez(fresh, **zf)
    assert blocked(world)[0] == "W-LOWERS"
    g = world.root / "g.json"                                                                   # overlapping clip sets
    sel = json.load(open(FIT.SELECTION))
    json.dump({"order": [sel["clips"][0]]}, open(g, "w"))
    c = RW.c3_fit(aged_dir=world.rec, out=world.out, eval_grids=(str(g),))
    assert not c["pass"] and not c["seeds"]["s0"]["disjoint"]
    hf = f"{world.rec}/BS_s0_h.npz"                                                             # an aged h file other than the fitted one
    z = dict(np.load(hf))
    z["h_own"] = z["h_own"] + 1.0
    np.savez(hf, **z)
    assert not RW.c3_fit(aged_dir=world.rec, out=world.out)["pass"]


def test_C3_mutant_fit_rows_keys_and_the_fold_property(world):
    fr = f"{world.out}/FIT_ROWS.json"
    keep = json.load(open(fr))
    assert blocked(world)[0] == "W-LOWERS"
    bad = json.loads(json.dumps(keep))
    bad["s0"]["fresh"]["keys"] = [kk for kk in bad["s0"]["fresh"]["keys"] if kk[1] != 3]          # a fresh window dropped from the recorded keys
    json.dump(bad, open(fr, "w"))
    assert blocked(world)[0] == "BLOCKED"
    json.dump(keep, open(fr, "w"))
    assert blocked(world)[0] == "W-LOWERS"
    aged = FIT.load_rows(world.rec, "BS_s0")
    fresh = FW.load_fresh(f"{world.t1}/{RR.run_key(RR.KIND, 'fresh_train', 0)}/rw_first_call.npz")
    st = FW.stack_rows(aged, fresh)
    by_row = FIT.fold_ids(np.arange(len(st["ci"])))                                             # the mutant fold rule splits clips: the control's check would see it
    assert any(len(set(by_row[st["ci"] == c])) > 1 for c in np.unique(st["ci"]))


def test_C4_mutant_a_missing_window_turns_the_name_BLOCKED(world):
    assert blocked(world)[0] == "W-LOWERS"
    sb, sr = shifts(-0.5, noise=0.02)(0)
    write_run(world.t1, RR.KIND, "aged", 0, sr, drop_window=5)
    name, c = blocked(world)
    assert name == "BLOCKED" and not c["C4"]["pass"]
    write_run(world.t1, RR.KIND, "aged", 0, sr)
    assert blocked(world)[0] == "W-LOWERS"
    write_run(world.t1, RR.KIND, "fresh", 1, None, drop_window=9)                                # the fresh runs are keyed too
    assert blocked(world)[0] == "BLOCKED"


def test_C5_mutants_each_turn_the_name_BLOCKED(world):
    assert blocked(world)[0] == "W-LOWERS"
    for age in ("fresh", "aged"):
        p = world.t1 + "/" + RR.run_key(RR.KIND, age, 0) + "/argv.txt"
        keep = open(p).read()
        open(p, "w").write(keep.replace("--replan-steps\n10", "--replan-steps\n5"))
        name, c = blocked(world)
        assert name == "BLOCKED" and not c["C5"]["pass"], age
        open(p, "w").write(keep + "--extra\n")
        assert blocked(world)[0] == "BLOCKED"
        os.remove(p)
        assert blocked(world)[0] == "BLOCKED"
        open(p, "w").write(keep)
        assert blocked(world)[0] == "W-LOWERS"


# ------------------------------------------------------------------ the whole read
def test_read_all_end_to_end_names_and_blocks(world, tmp_path):
    res, rc = RW.read_all(save=True, out_file=str(tmp_path / "RESULT_RW.json"))
    assert rc == 0 and res["name"] == "W-LOWERS" and res["controls_all_pass"], res.get("controls")
    assert json.load(open(tmp_path / "RESULT_RW.json"))["name"] == "W-LOWERS" and res["fresh_non_inferior"] is True
    be = res["beside_names_nothing"]
    ro = be["readout_on_eval_first_calls"]["s0"]
    assert ro["aged"]["n"] == N and ro["fresh"]["n"] == N and ro["fresh"]["g"] is None and ro["aged"]["g"] is not None and np.isfinite(ro["b_prime"])
    assert be["H_ST_RH_1_primary_aged_along_excess_RW_minus_BS"]["D"] == pytest.approx(res["D_A"]["D"] - res["D_F"]["D"], abs=1e-9)
    assert set(be["RW_minus_T9r"]) >= {"ra", "ex_a"} and res["fresh_guard"]["status"] == "NOT-COMPUTABLE"
    assert res["stated_guess_before_data"].startswith("|b'|")
    bad = f"{world.out}/readout_s1.npz"
    z = dict(np.load(bad))
    z["b"] = z["b"] + 1.0
    np.savez(bad, **z)
    res2, rc2 = RW.read_all(save=False)
    assert rc2 == 2 and res2["name"] == "BLOCKED" and not res2["controls_all_pass"]


def test_readout_on_eval_numbers_on_a_planted_readout(world):
    r = RW.readout_on_eval(t1=world.t1, out=world.out)["s0"]
    fc = np.load(f"{world.t1}/{RR.run_key(RR.KIND, 'aged', 0)}/rw_first_call.npz")
    y = -fc["dv"]
    assert abs(r["aged"]["g"] - float((fc["dv_hat"] * y).sum() / (y * y).sum())) < 1e-12 and abs(r["aged"]["pearson"]) <= 1
    ff = np.load(f"{world.t1}/{RR.run_key(RR.KIND, 'fresh', 0)}/rw_first_call.npz")
    assert abs(r["fresh"]["mean_dv_hat"] - float(ff["dv_hat"].mean())) < 1e-12 and r["fresh"]["mean_y"] == 0.0


def test_rw_minus_t9r_additivity_and_the_bar(world):
    out = RW.rw_minus_t9r()
    for fam in ("ra", "ex_a"):
        assert abs(out[fam]["additivity_residual_m"]) < 1e-9 and out[fam]["clears_bar"] is False and abs(out[fam]["D_RT"]["D"] + 0.5) < 0.02    # T9r is BS's copy: RW - T9r = D_A
    f = shifts(-1.5, noise=0.02)
    for k in (0, 1):
        write_run(world.t1, RR.KIND, "aged", k, f(k)[1])
    assert RW.rw_minus_t9r()["ra"]["clears_bar"] is True
