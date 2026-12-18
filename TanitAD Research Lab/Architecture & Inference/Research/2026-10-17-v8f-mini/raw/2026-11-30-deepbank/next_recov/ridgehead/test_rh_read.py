"""tests of rh_read.py on SYNTHETIC dumps (141 episodes x 3 windows x 2 seeds, aged and fresh, arms RGH and BS): every name reachable and exact at its boundary, a deliberate-regression arm for EVERY control
(each mutation turns the name BLOCKED), and the whole read end to end.  run: python -I -X utf8 -m pytest -q test_rh_read.py"""
import json
import os
import shutil
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fit_rh as FIT  # noqa: E402
import rh_read as RH  # noqa: E402
import rh_roll as RR  # noqa: E402

SP, BR = RH.SP, RH.BR
REAL_BS_T1 = RR.BS_T1
N_EP, PER, DIM = 141, 3, 24
N = N_EP * PER


def shifts(delta, noise=0.0, seed=0, ep_noise=0.0):
    """per (seed, episode, window) along shift of BS (1.0 m) and of RH (BS + delta); returns f(k) -> (s_bs[N_EP,PER], s_rh)"""
    def f(k):
        rng = np.random.default_rng(100 + k + seed)
        sb = 3.0 + rng.normal(size=(N_EP, PER)) * 0.05
        d = delta[k] if isinstance(delta, (list, tuple)) else delta
        return sb, sb + d + rng.normal(size=(N_EP, PER)) * noise + np.where(np.random.default_rng(900 + k).random((N_EP, 1)) < 0.5, -1.0, 1.0) * ep_noise
    return f


def write_run(root, kind, age, k, s, drop_window=None):
    """a dump folder in lever 3's layout: <root>/I10<kind>_<form>_s<k>/dump_<key>_m10_causal_heads/ep*.npz; straight reference track along x, cl = g + along shift s (aged) or g (fresh)"""
    key = RR.run_key(kind, age, k)
    d = f"{root}/{key}/dump_{key}_m10_causal_heads"
    os.makedirs(d, exist_ok=True)
    kk = np.arange(30)
    for e in range(N_EP):
        g = np.zeros((PER, 30, 2))
        g[:, :, 0] = (kk + 1) * 0.5
        cl = g.copy()
        if age == "aged":
            cl[:, :, 0] += s[e][:, None]
        ws = np.array([10, 20, 30])
        if drop_window == e:
            g, cl, ws = g[:-1], cl[:-1], ws[:-1]
        n = len(ws)
        np.savez(f"{d}/ep{e:04d}.npz", g=g, ws=ws, eid=np.full(n, e), clip_index=np.full(n, e), v0=np.full(n, 5.0), cl=cl, ol=cl + 0.1, fl=cl - 0.1, ha0=g)


def write_rec(path, k, drop=None):
    ci = np.repeat(np.arange(N_EP), PER)
    t0 = np.tile([10, 20, 30], N_EP)
    own = np.zeros((N, 31, 4))
    np.savez(path, ci=ci, t0=t0, own=own, logged=own.copy(), gt=np.zeros((N, 30, 2)), dpos=np.zeros(N), dpsi_deg=np.zeros(N), dv=np.random.default_rng(k).normal(size=N))


class World:
    pass


def build_world(tmp_path):
    """every artifact the read needs, written under tmp_path: arms RGH and BS (+ T9r as BS's copy for the beside block)"""
    w = World()
    w.root = tmp_path
    w.t1, w.bs_t1, w.out, w.replay, w.rec, w.c1 = (str(tmp_path / x) for x in ("t1", "bs_t1", "out", "replay", "out/rec", "out/c1"))
    for d in (w.t1, w.bs_t1, w.out, w.replay, w.rec, w.c1):
        os.makedirs(d, exist_ok=True)
    f = shifts(-0.5, noise=0.02)
    w.delta = -0.5
    for k in (0, 1):
        sb, sr = f(k)
        for age in ("aged", "fresh"):
            write_run(w.bs_t1, "BS", age, k, sb)
            write_run(w.bs_t1, "T9r", age, k, sb)
            shutil.copy(f"{REAL_BS_T1}/{RR.run_key('BS', age, k)}/argv.txt", f"{w.bs_t1}/{RR.run_key('BS', age, k)}/argv.txt")        # the real BS argv: the C5 reference
            write_run(w.t1, RR.KIND, age, k, sr)
        write_rec(f"{w.replay}/REC_RH_s{k}.npz", k)
    # ---- training record -> fit -> readout, first-call files, sidecars
    rng = np.random.default_rng(5)
    for k in (0, 1):
        n = N
        h = rng.normal(size=(n, DIM)) * 2 + 1
        y = h[:, :3].sum(1) * 0.2 + rng.normal(size=n) * 0.1
        ci = np.repeat(np.arange(N_EP), PER).astype(np.float64)
        t0 = np.tile([10, 20, 30], N_EP).astype(np.float64)
        own = rng.uniform(2, 20, n)
        np.savez(f"{w.rec}/BS_s{k}_h.npz", h_own=h.astype(np.float32), ci=ci, t0=t0, dv=-y, own_v=own, has=np.ones(n))
        np.savez(f"{w.rec}/BS_s{k}_code.npz", ci=ci, t0=t0, dv=-y, own_v=own, logged_v=own + y, has=np.ones(n))
        assert FIT.main([str(k), "--rec-dir", w.rec, "--out-dir", w.out]) == 0
        z = np.load(f"{w.out}/readout_s{k}.npz")
        he = rng.normal(size=(n, DIM)).astype(np.float32) * 2 + 1                                # eval h
        dv_hat = (((he.astype(np.float64) - z["mu"]) / z["sd"]) @ z["w"] + float(z["b"]))
        od = f"{w.t1}/{RR.run_key(RR.KIND, 'aged', k)}"
        np.savez(f"{od}/rh_first_call.npz", ci=ci.astype(np.int64), t0=t0.astype(np.int64), dv=np.load(f"{w.replay}/REC_RH_s{k}.npz")["dv"], own_v=own, h=he, dv_hat=dv_hat, n_bad=0, mode=np.asarray("readout"))
        json.dump({"mode": "readout", "readout_file": f"{w.out}/readout_s{k}.npz", "readout_sha256": RH.sha256_file(f"{w.out}/readout_s{k}.npz"), "seed": k, "age": "aged", "smoke_clips": 0}, open(f"{od}/RH_READOUT.json", "w"))
        for age in ("aged", "fresh"):
            a = RR.rh_argv(age, k, out_root=w.t1)
            os.makedirs(f"{w.t1}/{RR.run_key(RR.KIND, age, k)}", exist_ok=True)
            open(f"{w.t1}/{RR.run_key(RR.KIND, age, k)}/argv.txt", "w").write("\n".join(a) + "\n")
    # the real BS argv files are the C5 reference (read from disk)
    # ---- the C1 identity dump: the first 10 clips of BS's aged s0 dump, copied
    src = dump_dir_of(w.bs_t1, "BS", "aged", 0)
    dst = f"{w.c1}/{RR.run_key(RR.KIND, 'aged', 0)}/dump_x"
    os.makedirs(dst)
    for e in range(10):
        shutil.copy(f"{src}/ep{e:04d}.npz", dst)
    json.dump({"mode": "identity", "readout_file": None, "readout_sha256": None, "seed": 0, "age": "aged", "smoke_clips": 10}, open(f"{w.c1}/{RR.run_key(RR.KIND, 'aged', 0)}/RH_READOUT.json", "w"))
    w.c1_root = w.c1
    # ---- AMEND A1: the full-grid identity dump (all N_EP clips of BS's aged s0 dump, copied; sidecar smoke_clips 0) under out/c1full
    c1f = f"{w.out}/c1full"
    dstf = f"{c1f}/{RR.run_key(RR.KIND, 'aged', 0)}/dump_x"
    os.makedirs(dstf)
    for e in range(N_EP):
        shutil.copy(f"{src}/ep{e:04d}.npz", dstf)
    json.dump({"mode": "identity", "readout_file": None, "readout_sha256": None, "seed": 0, "age": "aged", "smoke_clips": 0}, open(f"{c1f}/{RR.run_key(RR.KIND, 'aged', 0)}/RH_READOUT.json", "w"))
    return w


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    root = tmp_path_factory.mktemp("rhworld")
    build_world(root / "w")
    return root / "w"


@pytest.fixture
def world(template, tmp_path, monkeypatch):
    """a private copy of the synthetic world, patched into the modules"""
    root = tmp_path / "w"
    shutil.copytree(template, root)
    w = World()
    w.root = root
    w.t1, w.bs_t1, w.out, w.replay, w.rec, w.c1 = (str(root / x) for x in ("t1", "bs_t1", "out", "replay", "out/rec", "out/c1"))
    w.delta, w.c1_root = -0.5, w.c1
    monkeypatch.setitem(SP.DUMP_ROOT, RR.KIND, w.t1)
    monkeypatch.setitem(SP.DUMP_ROOT, "BS", w.bs_t1)
    monkeypatch.setitem(SP.DUMP_ROOT, "T9r", w.bs_t1)
    monkeypatch.setitem(SP.REC, RR.KIND, [f"{w.replay}/REC_RH_s{k}.npz" for k in (0, 1)])
    monkeypatch.setitem(SP.REC, "BS", [f"{w.replay}/REC_RH_s{k}.npz" for k in (0, 1)])         # the synthetic records are all-zero offsets: one file serves both arms
    monkeypatch.setitem(SP.REC, "T9r", [f"{w.replay}/REC_RH_s{k}.npz" for k in (0, 1)])
    monkeypatch.setattr(RH, "OUT_T1", w.t1)
    monkeypatch.setattr(RH, "OUT", w.out)
    monkeypatch.setattr(RH, "REPLAY", w.replay)
    monkeypatch.setattr(RR, "OUT_T1", w.t1)
    monkeypatch.setattr(RR, "BS_T1", w.bs_t1)
    monkeypatch.setattr(RH, "N_WIN", N)
    monkeypatch.setattr(RH, "FAMILIES_FILE", str(root / "absent_families.json"))
    return w


def dump_dir_of(root, kind, age, k):
    import glob
    return glob.glob(f"{root}/{RR.run_key(kind, age, k)}/dump_*")[0]


def run_controls(w):
    c = {"P0": RH.p0(), "C1": RH.c1_identity(c1_root=w.c1, bs_t1=w.bs_t1), "C2": RH.c2_first_call(t1=w.t1, out=w.out, replay=w.replay, n_win=N),
         "C3": RH.c3_fit(rec_dir=w.rec, out=w.out), "C4": RH.c4_keys(), "C5": RH.c5_from_disk_w(w)}
    return c


RH.c5_from_disk_w = lambda w: RR.c5_from_disk(w.t1, RR.BS_T1)          # test helper bound onto the module under test (not part of its API)


# ------------------------------------------------------------------ names
def D(d, lo, hi, per):
    return {"D": d, "ci95": [lo, hi], "per_seed_D": list(per)}


def test_names_every_name_reachable_and_boundaries():
    F = RH.F_CARD
    assert RH.name_of(D(-0.5, -0.7, -0.3, [-0.4, -0.6]), True) == "R-LOWERS"
    assert RH.name_of(D(-F, -0.4, -0.01, [-0.2, -0.3]), True) == "R-LOWERS"                     # D == -F is enough (<=)
    assert RH.name_of(D(-F + 1e-9, -0.4, -0.01, [-0.2, -0.3]), True) == "UNRESOLVED"
    assert RH.name_of(D(-0.5, -0.7, 0.0, [-0.4, -0.6]), True) == "UNRESOLVED"                   # interval must be BELOW 0
    assert RH.name_of(D(-0.5, -0.7, -0.3, [-0.4, 0.1]), True) == "UNRESOLVED"                    # both seeds below 0
    assert RH.name_of(D(0.5, 0.3, 0.7, [0.4, 0.6]), True) == "R-RAISES"
    assert RH.name_of(D(F, 0.01, 0.4, [0.2, 0.3]), True) == "R-RAISES"
    assert RH.name_of(D(0.5, 0.0, 0.7, [0.4, 0.6]), True) == "UNRESOLVED"
    assert RH.name_of(D(0.5, 0.3, 0.7, [0.4, -0.1]), True) == "UNRESOLVED"
    assert RH.name_of(D(0.0, -0.1, 0.1, [0.0, 0.0]), True) == "R-NO-EFFECT"
    assert RH.name_of(D(0.0, -F, 0.1, [0.0, 0.0]), True) == "UNRESOLVED"                         # the interval must be strictly inside
    assert RH.name_of(D(0.0, -0.1, F, [0.0, 0.0]), True) == "UNRESOLVED"
    assert RH.name_of(D(-0.5, -0.7, -0.3, [-0.4, -0.6]), False) == "BLOCKED"
    assert RH.name_of(D(0.0, -0.1, 0.1, [0.0, 0.0]), False) == "BLOCKED"


def test_controls_gate_the_name():
    ok = {c: {"pass": True} for c in RH.REQUIRED_CONTROLS}
    assert RH.controls_ok(ok)
    for c in RH.REQUIRED_CONTROLS:
        assert not RH.controls_ok({**ok, c: {"pass": False}})
        assert not RH.controls_ok({k: v for k, v in ok.items() if k != c})                       # a missing control is not a pass
        assert not RH.controls_ok({**ok, c: {"pass": "yes"}})


def test_primary_on_synthetic_dumps_recovers_the_planted_shift(world):
    RH.register_kind = lambda: None
    D_, bA, bC = RH.primary()
    assert abs(D_["D"] - world.delta) < 0.01 and D_["n_episodes"] == N_EP and all(abs(x - world.delta) < 0.02 for x in D_["per_seed_D"])
    assert D_["ci95"][1] < 0 and RH.name_of(D_, True) == "R-LOWERS"


@pytest.mark.parametrize("delta,noise,ep_noise,want", [(-0.5, 0.02, 0.0, "R-LOWERS"), (0.5, 0.02, 0.0, "R-RAISES"), (0.0, 0.02, 0.0, "R-NO-EFFECT"), (0.0, 0.02, 2.0, "UNRESOLVED"),
                                                       (-0.05, 0.02, 0.0, "R-NO-EFFECT"), (-0.2, 0.6, 0.0, None)])
def test_one_name_per_synthetic_dump(world, delta, noise, ep_noise, want):
    f = shifts(delta, noise=noise, ep_noise=ep_noise)
    for k in (0, 1):
        sb, sr = f(k)
        write_run(world.bs_t1, "BS", "aged", k, sb)
        write_run(world.t1, RR.KIND, "aged", k, sr)
    D_, _, _ = RH.primary()
    got = RH.name_of(D_, True)
    if want:
        assert got == want, (got, D_)
    else:
        assert got in ("UNRESOLVED", "R-NO-EFFECT")


def test_D_sign_mutant_goes_red(world):
    """swap the arm and the control: the planted lowering must read as a RAISE (the sign of D is the arm minus the control)"""
    D_, _, _ = RH.primary()
    D_swapped, _, _ = RH.primary(arm_kind="BS", ctl_kind=RR.KIND)
    assert RH.name_of(D_, True) == "R-LOWERS" and RH.name_of(D_swapped, True) == "R-RAISES"


def test_primary_control_side_is_BS(world):
    seen = []

    def fake(kind, k):
        seen.append(kind)
        return BR.blk(kind, k)
    RH.primary(blk_fn=fake)
    assert set(seen) == {RR.KIND, "BS"}


# ------------------------------------------------------------------ controls: all green, then one mutation each
def test_all_controls_pass_on_the_good_world(world):
    c = run_controls(world)
    assert {k: v["pass"] for k, v in c.items()} == {k: True for k in RH.REQUIRED_CONTROLS}, c
    assert RH.controls_ok(c)


def blocked(world):
    c = run_controls(world)
    D_, _, _ = RH.primary()
    return RH.name_of(D_, RH.controls_ok(c)), c


def test_P0_mutants(tmp_path):
    pre = tmp_path / "p.md"
    shutil.copy(RH.PREREG_FILE, pre)
    sha = tmp_path / "p.sha256"
    shutil.copy(RH.PREREG_SHA_FILE, sha)
    assert RH.p0(str(pre), str(sha))["pass"]
    pre.write_bytes(pre.read_bytes() + b" ")
    assert not RH.p0(str(pre), str(sha))["pass"]                                                  # the file changed
    shutil.copy(RH.PREREG_FILE, pre)
    sha.write_text("0" * 64 + " *p.md\n")
    assert not RH.p0(str(pre), str(sha))["pass"]                                                  # the sha file disagrees
    assert not RH.p0(str(pre), str(tmp_path / "nope.sha256"))["pass"]
    assert not RH.p0(frozen="1" * 64)["pass"]                                                     # the frozen value in the script disagrees
    assert RH.p0()["pass"]


def test_C1_mutants_each_turn_the_name_BLOCKED(world):
    assert blocked(world)[0] == "R-LOWERS"
    dst = dump_dir_of(world.c1, RR.KIND, "aged", 0)
    f = f"{dst}/ep0003.npz"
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
    os.remove(f)                                                                                  # 9 files instead of 10
    assert blocked(world)[0] == "BLOCKED"
    np.savez(f, **keep)
    assert blocked(world)[0] == "R-LOWERS"
    side = f"{world.c1}/{RR.run_key(RR.KIND, 'aged', 0)}/RH_READOUT.json"
    sc = json.load(open(side))
    for key, val in (("mode", "readout"), ("smoke_clips", 9)):
        json.dump({**sc, key: val}, open(side, "w"))
        assert blocked(world)[0] == "BLOCKED", key
    json.dump(sc, open(side, "w"))
    assert blocked(world)[0] == "R-LOWERS"
    shutil.rmtree(world.c1 + "/" + RR.run_key(RR.KIND, "aged", 0))                                # no identity run at all
    assert blocked(world)[0] == "BLOCKED"


def test_C2_mutants_each_turn_the_name_BLOCKED(world):
    fcf = f"{world.t1}/{RR.run_key(RR.KIND, 'aged', 1)}/rh_first_call.npz"
    keep = dict(np.load(fcf))
    for mut in ("dv_hat_off_2e-4", "dropped_row", "n_bad", "mode_identity", "h_changed"):
        z = dict(keep)
        if mut == "dv_hat_off_2e-4":
            z["dv_hat"] = z["dv_hat"].copy()
            z["dv_hat"][7] += 2e-4
        elif mut == "dropped_row":
            z = {k: (v[:-1] if getattr(v, "ndim", 0) >= 1 else v) for k, v in z.items()}
        elif mut == "n_bad":
            z["n_bad"] = np.asarray(1)
        elif mut == "mode_identity":
            z["mode"] = np.asarray("identity")
        elif mut == "h_changed":
            z["h"] = z["h"].copy()
            z["h"][3, 2] += 0.5
        np.savez(fcf, **z)
        name, c = blocked(world)
        assert name == "BLOCKED" and not c["C2"]["pass"], mut
    np.savez(fcf, **keep)
    z = dict(keep)
    z["dv_hat"] = z["dv_hat"] + 5e-5                                                              # inside the 1e-4 tolerance: still a pass
    np.savez(fcf, **z)
    assert blocked(world)[0] == "R-LOWERS"
    np.savez(fcf, **keep)
    ro = f"{world.out}/readout_s0.npz"
    z = dict(np.load(ro))
    z["w"] = z["w"] * 1.001                                                                       # a readout that is not the one rolled / logged
    np.savez(ro, **z)
    assert blocked(world)[0] == "BLOCKED"


def test_C3_mutants_each_turn_the_name_BLOCKED(world):
    fj = f"{world.out}/fit_s0.json"
    keep = json.load(open(fj))
    assert blocked(world)[0] == "R-LOWERS"
    mut = dict(keep, **{"lambda": 7.0})
    json.dump(mut, open(fj, "w"))
    assert blocked(world)[0] == "BLOCKED"                                                         # lambda outside the grid
    json.dump(dict(keep, note=keep["note"] + " read grid_p30.json"), open(fj, "w"))
    assert blocked(world)[0] == "BLOCKED"                                                         # the fit log names an eval file
    json.dump(dict(keep, eval_files_read_by_the_fit=["x"]), open(fj, "w"))
    assert blocked(world)[0] == "BLOCKED"
    json.dump(dict(keep, n_rows=N - 1), open(fj, "w"))
    assert blocked(world)[0] == "BLOCKED"
    json.dump(dict(keep, readout_sha256="0" * 64), open(fj, "w"))
    assert blocked(world)[0] == "BLOCKED"
    json.dump(keep, open(fj, "w"))
    assert blocked(world)[0] == "R-LOWERS"
    # the sign: a record whose logged speed disagrees with y
    cf = f"{world.rec}/BS_s1_code.npz"
    z = dict(np.load(cf))
    z["logged_v"] = z["logged_v"] + 1e-3
    np.savez(cf, **z)
    name, c = blocked(world)
    assert name == "BLOCKED" and not c["C3"]["seeds"]["s1"]["sign_ok"]
    # overlapping clip sets
    sel = json.load(open(FIT.SELECTION))
    g = world.root / "g.json"
    json.dump({"order": [sel["clips"][0]]}, open(g, "w"))
    z["logged_v"] = z["logged_v"] - 1e-3
    np.savez(cf, **z)
    c = RH.c3_fit(rec_dir=world.rec, out=world.out, eval_grids=(str(g),))
    assert not c["pass"] and not c["seeds"]["s0"]["disjoint"]
    # a training h file other than the fitted one
    hf = f"{world.rec}/BS_s0_h.npz"
    z = dict(np.load(hf))
    z["h_own"] = z["h_own"] + 1.0
    np.savez(hf, **z)
    assert not RH.c3_fit(rec_dir=world.rec, out=world.out)["pass"]


def test_C4_mutant_a_missing_window_turns_the_name_BLOCKED(world):
    assert blocked(world)[0] == "R-LOWERS"
    f = world.t1
    k = 0
    sb, sr = shifts(-0.5, noise=0.02)(k)
    write_run(world.t1, RR.KIND, "aged", k, sr, drop_window=5)
    name, c = blocked(world)
    assert name == "BLOCKED" and not c["C4"]["pass"]
    write_run(world.t1, RR.KIND, "aged", k, sr)
    assert blocked(world)[0] == "R-LOWERS"
    write_run(world.t1, RR.KIND, "fresh", 1, sr, drop_window=9)                                   # the fresh runs are keyed too
    assert blocked(world)[0] == "BLOCKED"


def test_C5_mutants_each_turn_the_name_BLOCKED(world):
    assert blocked(world)[0] == "R-LOWERS"
    p = world.t1 + "/" + RR.run_key(RR.KIND, "fresh", 0) + "/argv.txt"
    keep = open(p).read()
    open(p, "w").write(keep.replace("--replan-steps\n10", "--replan-steps\n5"))
    name, c = blocked(world)
    assert name == "BLOCKED" and not c["C5"]["pass"]
    open(p, "w").write(keep + "--extra\n")
    assert blocked(world)[0] == "BLOCKED"
    os.remove(p)
    assert blocked(world)[0] == "BLOCKED"
    open(p, "w").write(keep)
    assert blocked(world)[0] == "R-LOWERS"


# ------------------------------------------------------------------ the whole read
def test_read_all_end_to_end_names_and_blocks(world, tmp_path):
    res, rc = RH.read_all(save=True, out_file=str(tmp_path / "RESULT_RH.json"))
    assert rc == 0 and res["name"] == "R-LOWERS" and res["controls_all_pass"], res.get("controls")
    assert json.load(open(tmp_path / "RESULT_RH.json"))["name"] == "R-LOWERS"
    be = res["beside_names_nothing"]
    assert abs(be["readout_on_eval_first_calls"]["s0"]["n"] - N) == 0 and "g" in be["readout_on_eval_first_calls"]["s0"]
    assert res["fresh_guard"]["status"] == "NOT-COMPUTABLE"                                       # no engine file in the synthetic world: never a pass
    assert res["stated_guess_before_data"].startswith("Readout on eval")
    bad = f"{world.out}/readout_s1.npz"
    z = dict(np.load(bad))
    z["b"] = z["b"] + 1.0
    np.savez(bad, **z)
    res2, rc2 = RH.read_all(save=False)
    assert rc2 == 2 and res2["name"] == "BLOCKED" and not res2["controls_all_pass"]


# ------------------------------------------------------------------ AMEND A1: C1 on the full aged grid
def test_C1A1_full_grid_is_the_required_C1_and_its_mutants_block(world, tmp_path):
    res, rc = RH.read_all(save=False)
    assert rc == 0 and res["name"] == "R-LOWERS" and res["controls"]["C1"]["pass"] and res["controls"]["C1"]["n_files"] == N_EP
    assert res["amendment"]["read_under"] == "A1" and res["amendment"]["sha256"] == RH.A1_SHA
    assert res["amendment"]["C1_as_written_10_clip_smoke"]["pass"]                                # the synthetic smoke is a true copy: recorded beside, names nothing
    assert RH.a1_sha_ok() and not RH.a1_sha_ok(frozen="1" * 64)
    a1c = tmp_path / "a1.md"
    a1c.write_bytes(open(RH.A1_FILE, "rb").read() + b"x")
    assert not RH.a1_sha_ok(a1=str(a1c))                                                          # an edited amendment fails its sha
    d = dump_dir_of(f"{world.out}/c1full", RR.KIND, "aged", 0)
    f = f"{d}/ep0140.npz"                                                                         # the LAST clip: a smoke could never see it
    keep = dict(np.load(f, allow_pickle=True))
    z = dict(keep)
    z["ol"] = z["ol"].copy()
    z["ol"][0, 0, 0] += 1e-12
    np.savez(f, **z)
    r = RH.read_all(save=False)[0]
    assert r["name"] == "BLOCKED" and not r["controls"]["C1"]["pass"] and r["controls"]["C1"]["max_abs_diff"] > 0
    np.savez(f, **keep)
    assert RH.read_all(save=False)[0]["name"] == "R-LOWERS"
    side = f"{world.out}/c1full/{RR.run_key(RR.KIND, 'aged', 0)}/RH_READOUT.json"
    sc = json.load(open(side))
    json.dump({**sc, "smoke_clips": 10}, open(side, "w"))                                         # a smoke sidecar is not the full-grid form
    assert RH.read_all(save=False)[0]["name"] == "BLOCKED"
    json.dump(sc, open(side, "w"))
    os.remove(f)                                                                                  # 140 files instead of 141
    assert RH.read_all(save=False)[0]["name"] == "BLOCKED"
    np.savez(f, **keep)
    assert RH.read_all(save=False)[0]["name"] == "R-LOWERS"
    # (main(["--c1-full"]) is not called here: it writes HERE/C1A1_RH.json, the real driver's marker)


def test_readout_on_eval_numbers_on_a_planted_readout(world):
    r = RH.readout_on_eval(t1=world.t1, out=world.out)["s0"]
    assert -2 < r["g"] < 2 and abs(r["pearson"]) <= 1 and r["n"] == N and np.isfinite(r["r"])
    fc = np.load(f"{world.t1}/{RR.run_key(RR.KIND, 'aged', 0)}/rh_first_call.npz")
    y = -fc["dv"]
    assert abs(r["g"] - float((fc["dv_hat"] * y).sum() / (y * y).sum())) < 1e-12


def test_additivity_beside_and_the_bar(world):
    out = RH.rh_minus_t9r(RH.primary()[0])
    assert abs(out["additivity_residual_m"]) < 1e-9 and out["clears_bar"] is False and abs(out["D_RT"]["D"] + 0.5) < 0.01     # T9r is BS's copy here: RH - T9r = D_R = -0.5, short of the 1.0 m bar
    f = shifts(-1.5, noise=0.02)
    for k in (0, 1):
        write_run(world.t1, RR.KIND, "aged", k, f(k)[1])
    out = RH.rh_minus_t9r(RH.primary()[0])
    assert out["clears_bar"] is True and out["name_vs_bar_under_the_L2_BS_rule"] == "S-LOWERS"
