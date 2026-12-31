"""tests of rc_read.py on SYNTHETIC dumps (141 episodes x 3 windows x 2 seeds, aged and fresh, arms RGC, RGW and BS): every name reachable and exact at its boundary, a deliberate-regression arm for EVERY control (each mutation
turns the name BLOCKED), and the whole read end to end.  Nothing is written into RC/ or ridgehead_w/ (a temp world, patched into the modules).
run: python -I -X utf8 -m pytest -q test_rc_read.py --basetemp C:/Users/Admin/deepbank/rc_bt -p no:cacheprovider"""
import glob
import json
import os
import shutil
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rc_read as RC  # noqa: E402
import rw_roll as RR  # noqa: E402

SP, BR = RC.SP, RC.BR
REAL_BS_T1 = RR.BS_T1
N_EP, PER, DIM = 141, 3, 8
N = N_EP * PER
F = RC.F_CARD
RW_K, RC_K = "RGW", "RGC"


def shifts(d_rw, d_rc, noise=0.02, ep_noise=0.0):
    """per (seed, episode, window) along shift of BS (3.0 m), of RW (BS + d_rw) and of RC (BS + d_rc)"""
    def f(k):
        rng = np.random.default_rng(100 + k)
        sb = 3.0 + rng.normal(size=(N_EP, PER)) * 0.05
        sg = np.where(np.random.default_rng(900 + k).random((N_EP, 1)) < 0.5, -1.0, 1.0) * ep_noise
        return sb, sb + d_rw + rng.normal(size=(N_EP, PER)) * noise + sg, sb + d_rc + rng.normal(size=(N_EP, PER)) * noise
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


def argv_for(kind, age, k, root):
    """BS's real argv.txt with --tag and the four path flags renamed to `kind` and `root` (independent of rw_roll.KIND)"""
    a = RR.bs_argv(age, k)
    for flag in RR.OK_FLAGS:
        i = a.index(flag)
        a[i + 1] = a[i + 1].replace("I10BS_", f"I10{kind}_").replace(REAL_BS_T1, root)
    return a


class World:
    pass


def build_world(tmp_path, d_rw=-0.5, d_rc=-0.5, d_fresh_rw=0.0, d_fresh_rc=0.0):
    w = World()
    w.root = tmp_path
    w.bs_t1, w.rw_t1, w.rc_t1, w.out, w.rw_out, w.replay = (str(tmp_path / x).replace("\\", "/") for x in ("bs_t1", "rw/t1", "rc/t1", "rc/out", "rw/out", "replay"))
    for d in (w.bs_t1, w.rw_t1, w.rc_t1, w.out, w.rw_out, w.replay):
        os.makedirs(d, exist_ok=True)
    fa = shifts(d_rw, d_rc)
    ff = shifts(d_fresh_rw, d_fresh_rc, ep_noise=0.0)
    rng = np.random.default_rng(5)
    for k in (0, 1):
        write_rec(f"{w.replay}/REC_RW_s{k}.npz", k)
        sb, sw, sc = fa(k)
        _, fw, fc = ff(k)
        for age in ("aged", "fresh"):
            write_run(w.bs_t1, "BS", age, k, sb if age == "aged" else None)
            write_run(w.bs_t1, "T9r", age, k, sb if age == "aged" else None)
            shutil.copy(f"{REAL_BS_T1}/{RR.run_key('BS', age, k)}/argv.txt", f"{w.bs_t1}/{RR.run_key('BS', age, k)}/argv.txt")
        write_run(w.rw_t1, RW_K, "aged", k, sw)
        write_run(w.rc_t1, RC_K, "aged", k, sc)
        write_run(w.rw_t1, RW_K, "fresh", k, fw - fw.mean() * 0 + 0.0 if d_fresh_rw else None)
        write_run(w.rc_t1, RC_K, "fresh", k, fc if d_fresh_rc else None)
        mu, sd, wv = rng.normal(size=DIM), rng.uniform(0.5, 2.0, DIM), rng.normal(size=DIM) * 0.02
        b = 0.2 + 0.07 * k
        extra = {"lam": np.asarray(1e4), "fold_skills": rng.normal(size=(2, 3)), "sha256_h_aged": np.asarray("a" * 64)}
        np.savez(f"{w.rw_out}/readout_s{k}.npz", mu=mu, sd=sd, w=wv, b=np.asarray(b), **extra)
        np.savez(f"{w.out}/readout_s{k}.npz", mu=mu, sd=sd, w=np.zeros_like(wv), b=np.asarray(b), **extra)
        sha = RC.sha256_file(f"{w.out}/readout_s{k}.npz")
        for age in ("aged", "fresh"):
            od = f"{w.rc_t1}/{RR.run_key(RC_K, age, k)}"
            np.savez(f"{od}/rw_first_call.npz", ci=np.repeat(np.arange(N_EP), PER), t0=np.tile([10, 20, 30], N_EP), dv=np.zeros(N), own_v=np.full(N, 5.0), h=rng.normal(size=(N, DIM)).astype(np.float32),
                     dv_hat=np.full(N, b), n_bad=0, mode=np.asarray("readout"))
            json.dump({"mode": "readout", "readout_file": f"{w.out}/readout_s{k}.npz", "readout_sha256": sha, "seed": k, "age": age, "smoke_clips": 0}, open(f"{od}/RW_READOUT.json", "w"))
            open(f"{od}/argv.txt", "w").write("\n".join(argv_for(RC_K, age, k, w.rc_t1)) + "\n")
            wd = f"{w.rw_t1}/{RR.run_key(RW_K, age, k)}"
            os.makedirs(wd, exist_ok=True)
            open(f"{wd}/argv.txt", "w").write("\n".join(argv_for(RW_K, age, k, w.rw_t1)) + "\n")
    w.rw_sha = {k: RC.sha256_file(f"{w.rw_out}/readout_s{k}.npz") for k in (0, 1)}
    return w


def patch_world(w, monkeypatch):
    monkeypatch.setitem(SP.DUMP_ROOT, RC_K, w.rc_t1)
    monkeypatch.setitem(SP.DUMP_ROOT, RW_K, w.rw_t1)
    monkeypatch.setitem(SP.DUMP_ROOT, "BS", w.bs_t1)
    monkeypatch.setitem(SP.DUMP_ROOT, "T9r", w.bs_t1)
    for kd in (RC_K, RW_K, "BS", "T9r"):
        monkeypatch.setitem(SP.REC, kd, [f"{w.replay}/REC_RW_s{k}.npz" for k in (0, 1)])
    for name, val in (("OUT_T1", w.rc_t1), ("OUT", w.out), ("REPLAY", w.replay), ("RW_T1", w.rw_t1), ("RW_OUT", w.rw_out), ("RW_REPLAY", w.replay), ("N_WIN", N), ("N_WIN_FRESH", N), ("RW_READOUT_SHA", w.rw_sha),
                      ("FAMILIES_FILE", str(w.root / "absent_families.json"))):
        monkeypatch.setattr(RC, name, val)
    monkeypatch.setattr(RC, "register_kind", lambda: None)


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    root = tmp_path_factory.mktemp("rcworld")
    build_world(root / "w")
    return root / "w"


@pytest.fixture
def world(template, tmp_path, monkeypatch):
    root = tmp_path / "w"
    shutil.copytree(template, root)
    w = World()
    w.root = root
    w.bs_t1, w.rw_t1, w.rc_t1, w.out, w.rw_out, w.replay = (str(root / x).replace("\\", "/") for x in ("bs_t1", "rw/t1", "rc/t1", "rc/out", "rw/out", "replay"))
    w.rw_sha = {k: RC.sha256_file(f"{w.rw_out}/readout_s{k}.npz") for k in (0, 1)}
    for k in (0, 1):                                                  # the template's argv.txt files name the template's folders: point them at this copy
        for kd, t1, tpl in ((RC_K, w.rc_t1, template / "rc/t1"), (RW_K, w.rw_t1, template / "rw/t1")):
            for age in ("aged", "fresh"):
                p = f"{t1}/{RR.run_key(kd, age, k)}/argv.txt"
                open(p, "w").write("\n".join(argv_for(kd, age, k, t1.replace("\\", "/"))) + "\n")
                sp = f"{t1}/{RR.run_key(kd, age, k)}/RW_READOUT.json"
                if kd == RC_K:
                    js = json.load(open(sp))
                    js["readout_file"] = f"{w.out}/readout_s{k}.npz"
                    json.dump(js, open(sp, "w"))
    patch_world(w, monkeypatch)
    return w


def run_controls(w):
    return {"P0": RC.p0(), "C1": RC.c1_code_path(), "C2": RC.c2_constant(t1=w.rc_t1, out=w.out), "C3": RC.c3_readout(out=w.out, rw_out=w.rw_out), "C4": RC.c4_keys(), "C5": RC.c5_argv(w.rc_t1, w.rw_t1)}


def blocked(w):
    c = run_controls(w)
    DH, _, _ = RC.primary()
    return RC.name_of(DH, RC.controls_ok(c)), c


def D(d, lo, hi, per):
    return {"D": d, "ci95": [lo, hi], "per_seed_D": list(per)}


# ------------------------------------------------------------------ names
def test_names_every_name_reachable_and_boundaries():
    assert RC.name_of(D(-0.5, -0.7, -0.3, [-0.4, -0.6]), True) == "H-READS"
    assert RC.name_of(D(-F, -0.4, -0.01, [-0.2, -0.3]), True) == "H-READS"                                  # D == -F is enough (<=)
    assert RC.name_of(D(-F + 1e-9, -0.4, -0.01, [-0.2, -0.3]), True) == "UNRESOLVED"
    assert RC.name_of(D(-0.5, -0.7, 0.0, [-0.4, -0.6]), True) == "UNRESOLVED"                               # interval must be BELOW 0
    assert RC.name_of(D(-0.5, -0.7, -0.3, [-0.4, 0.1]), True) == "UNRESOLVED"                                # both seeds below 0
    assert RC.name_of(D(0.5, 0.3, 0.7, [0.4, 0.6]), True) == "H-HURTS"
    assert RC.name_of(D(F, 0.01, 0.4, [0.2, 0.3]), True) == "H-HURTS"                                       # D == +F is enough (>=)
    assert RC.name_of(D(F - 1e-9, 0.01, 0.4, [0.2, 0.3]), True) == "UNRESOLVED"
    assert RC.name_of(D(0.5, 0.0, 0.7, [0.4, 0.6]), True) == "UNRESOLVED"                                    # interval must be ABOVE 0
    assert RC.name_of(D(0.5, 0.3, 0.7, [0.4, -0.1]), True) == "UNRESOLVED"
    assert RC.name_of(D(0.0, -0.1, 0.1, [0.0, 0.0]), True) == "H-OFFSET"
    assert RC.name_of(D(0.0, -F, 0.1, [0.0, 0.0]), True) == "UNRESOLVED"                                     # the interval must be strictly inside
    assert RC.name_of(D(0.0, -0.1, F, [0.0, 0.0]), True) == "UNRESOLVED"
    assert RC.name_of(D(0.0, -0.1, 0.1, [0.0, 0.0]), False) == "BLOCKED" and RC.name_of(D(-0.5, -0.7, -0.3, [-0.4, -0.6]), False) == "BLOCKED"
    assert RC.name_of(None, True) == "BLOCKED"


def test_controls_gate_the_name():
    ok = {c: {"pass": True} for c in RC.REQUIRED_CONTROLS}
    assert RC.controls_ok(ok) and RC.REQUIRED_CONTROLS == ("P0", "C1", "C2", "C3", "C4", "C5")
    for c in RC.REQUIRED_CONTROLS:
        assert not RC.controls_ok({**ok, c: {"pass": False}})
        assert not RC.controls_ok({k: v for k, v in ok.items() if k != c})
        assert not RC.controls_ok({**ok, c: {"pass": "yes"}})


@pytest.mark.parametrize("d_rw,d_rc,want", [(-0.8, -0.3, "H-READS"), (-0.5, -0.5, "H-OFFSET"), (-0.3, -0.8, "H-HURTS"), (-0.6, -0.5, "H-OFFSET")])
def test_one_name_per_synthetic_dump(tmp_path_factory, monkeypatch, d_rw, d_rc, want):
    w = build_world(tmp_path_factory.mktemp("nm") / "w", d_rw=d_rw, d_rc=d_rc)
    patch_world(w, monkeypatch)
    DH, _, _ = RC.primary()
    assert RC.name_of(DH, True) == want, DH
    assert abs(DH["D"] - (d_rw - d_rc)) < 0.02 and DH["n_episodes"] == N_EP


def test_unresolved_on_an_episode_noisy_dump(tmp_path_factory, monkeypatch):
    w = build_world(tmp_path_factory.mktemp("un") / "w")
    f = shifts(0.0, 0.0, ep_noise=2.0)
    for k in (0, 1):
        write_run(w.rw_t1, RW_K, "aged", k, f(k)[1])
        write_run(w.rc_t1, RC_K, "aged", k, f(k)[2])
    patch_world(w, monkeypatch)
    DH, _, _ = RC.primary()
    assert RC.name_of(DH, True) == "UNRESOLVED", DH


def test_primary_is_RW_minus_RC_on_the_aged_part(world):
    seen = []
    o = BR.delta
    BR.delta = lambda bx, by, fam: (seen.append(fam), o(bx, by, fam))[1]
    try:
        DH, _, _ = RC.primary()
    finally:
        BR.delta = o
    assert seen == ["ra"] and abs(DH["D"] - 0.0) < 0.02
    kinds = []

    def fake(kind, k):
        kinds.append(kind)
        return BR.blk(kind, k)
    RC.primary(blk_fn=fake)
    assert kinds[:2] == [RW_K, RW_K] and kinds[2:] == [RC_K, RC_K]                                          # RW is the arm, RC the control
    DH2, _, _ = RC.primary(arm_kind=RC_K, ctl_kind=RW_K)                                                    # the sign mutant: swapped sides
    assert abs(DH2["D"] + DH["D"]) < 1e-12


# ------------------------------------------------------------------ controls: all green, then one mutation each
def test_all_controls_pass_on_the_good_world(world):
    c = run_controls(world)
    assert {k: v["pass"] for k, v in c.items()} == {k: True for k in RC.REQUIRED_CONTROLS}, c
    assert RC.controls_ok(c) and blocked(world)[0] == "H-OFFSET"


def test_P0_mutants(tmp_path):
    pre, sha = tmp_path / "p.md", tmp_path / "p.sha256"
    shutil.copy(RC.PREREG_FILE, pre)
    shutil.copy(RC.PREREG_SHA_FILE, sha)
    assert RC.p0(str(pre), str(sha))["pass"]
    pre.write_bytes(pre.read_bytes() + b" ")
    assert not RC.p0(str(pre), str(sha))["pass"]
    shutil.copy(RC.PREREG_FILE, pre)
    sha.write_text("0" * 64 + " *p.md\n")
    assert not RC.p0(str(pre), str(sha))["pass"]
    assert not RC.p0(str(pre), str(tmp_path / "nope.sha256"))["pass"]
    assert not RC.p0(frozen="1" * 64)["pass"]
    assert RC.p0()["pass"]


def test_C1_mutants(world, tmp_path, monkeypatch):
    assert RC.c1_code_path()["pass"]
    cp = tmp_path / "rw_roll.py"
    shutil.copy(RC.RW_ROLL_FILE, cp)
    assert RC.c1_code_path(str(cp))["pass"]
    cp.write_bytes(cp.read_bytes() + b"\n")
    assert not RC.c1_code_path(str(cp))["pass"]
    monkeypatch.setattr(RC, "RW_ROLL_FILE", str(cp))
    assert blocked(world)[0] == "BLOCKED"
    assert not RC.c1_code_path(str(tmp_path / "absent.py"))["pass"]


@pytest.mark.parametrize("age,k", [("aged", 1), ("fresh", 1), ("fresh", 0), ("aged", 0)])
def test_C2_mutants_each_turn_the_name_BLOCKED(world, age, k):
    fcf = f"{world.rc_t1}/{RR.run_key(RC_K, age, k)}/rw_first_call.npz"
    keep = dict(np.load(fcf))
    for mut in ("dv_hat_off_2e-6", "dropped_row", "n_bad", "mode_identity", "one_row_is_readout_not_constant"):
        z = dict(keep)
        if mut == "dv_hat_off_2e-6":
            z["dv_hat"] = z["dv_hat"].copy()
            z["dv_hat"][7] += 2e-6
        elif mut == "dropped_row":
            z = {kk: (v[:-1] if getattr(v, "ndim", 0) >= 1 else v) for kk, v in z.items()}
        elif mut == "n_bad":
            z["n_bad"] = np.asarray(1)
        elif mut == "mode_identity":
            z["mode"] = np.asarray("identity")
        elif mut == "one_row_is_readout_not_constant":
            z["dv_hat"] = z["dv_hat"].copy()
            z["dv_hat"][N - 1] += 0.05
        np.savez(fcf, **z)
        name, c = blocked(world)
        assert name == "BLOCKED" and not c["C2"]["pass"], (age, k, mut)
    np.savez(fcf, **keep)
    z = dict(keep)
    z["dv_hat"] = z["dv_hat"] + 5e-7                                                           # inside the 1e-6 tolerance: still a pass
    np.savez(fcf, **z)
    assert blocked(world)[0] == "H-OFFSET"
    np.savez(fcf, **keep)
    sp = f"{world.rc_t1}/{RR.run_key(RC_K, age, k)}/RW_READOUT.json"
    js = json.load(open(sp))
    json.dump(dict(js, readout_sha256="0" * 64), open(sp, "w"))                                 # the sidecar names another readout file
    assert blocked(world)[0] == "BLOCKED"
    json.dump(dict(js, mode="identity"), open(sp, "w"))
    assert blocked(world)[0] == "BLOCKED"
    json.dump(js, open(sp, "w"))
    assert blocked(world)[0] == "H-OFFSET"


def test_C2_blocked_when_the_readout_still_has_weights(world):
    ro = f"{world.out}/readout_s0.npz"
    z = dict(np.load(ro))
    z["w"] = np.asarray(np.load(f"{world.rw_out}/readout_s0.npz")["w"])                         # RW's own readout instead of the zeroed one
    np.savez(ro, **z)
    name, c = blocked(world)
    assert name == "BLOCKED" and not c["C2"]["pass"] and not c["C3"]["pass"]


def test_C3_mutants_each_turn_the_name_BLOCKED(world, monkeypatch):
    ro = f"{world.out}/readout_s1.npz"
    keep = dict(np.load(ro))
    assert blocked(world)[0] == "H-OFFSET"
    muts = {"mu": lambda z: z.update(mu=z["mu"] + 1e-12), "sd": lambda z: z.update(sd=z["sd"] * (1 + 1e-12)), "b": lambda z: z.update(b=np.asarray(float(z["b"]) + 1e-12)), "w_one_element": lambda z: z["w"].__setitem__(3, 1e-12),
            "w_missing": lambda z: z.pop("w"), "other_key": lambda z: z.update(lam=np.asarray(1.0)), "extra_key": lambda z: z.update(zz=np.asarray(1.0)), "w_shape": lambda z: z.update(w=z["w"][:-1])}
    for name_, fn in muts.items():
        z = {kk: np.array(v) for kk, v in keep.items()}
        fn(z)
        np.savez(ro, **z)
        name, c = blocked(world)
        assert name == "BLOCKED" and not c["C3"]["pass"], name_
    np.savez(ro, **keep)
    assert blocked(world)[0] == "H-OFFSET"
    orig_sha = RC.RW_READOUT_SHA[0]
    monkeypatch.setitem(RC.RW_READOUT_SHA, 0, "0" * 64)                                         # RW's file is not the one the prereg names
    name, c = blocked(world)
    assert name == "BLOCKED" and not c["C3"]["pass"]
    monkeypatch.setitem(RC.RW_READOUT_SHA, 0, orig_sha)
    assert blocked(world)[0] == "H-OFFSET"
    rwp = f"{world.rw_out}/readout_s0.npz"                                                      # RW's file changed after the make
    z = dict(np.load(rwp))
    np.savez(rwp, **dict(z, b=np.asarray(float(z["b"]) + 0.01)))
    assert blocked(world)[0] == "BLOCKED"


def test_C4_mutant_a_missing_window_turns_the_name_BLOCKED(world):
    assert blocked(world)[0] == "H-OFFSET"
    f = shifts(-0.5, -0.5)
    sc = f(0)[2]
    write_run(world.rc_t1, RC_K, "aged", 0, sc, drop_window=5)
    name, c = blocked(world)
    assert name == "BLOCKED" and not c["C4"]["pass"]
    write_run(world.rc_t1, RC_K, "aged", 0, sc)
    assert blocked(world)[0] == "H-OFFSET"
    write_run(world.rc_t1, RC_K, "fresh", 1, None, drop_window=9)                                # the fresh runs are keyed too
    assert blocked(world)[0] == "BLOCKED"
    write_run(world.rc_t1, RC_K, "fresh", 1, None)
    write_run(world.rw_t1, RW_K, "fresh", 0, None, drop_window=2)                                # a window missing on RW's side
    assert blocked(world)[0] == "BLOCKED"


def test_C5_mutants_each_turn_the_name_BLOCKED(world):
    assert blocked(world)[0] == "H-OFFSET"
    for age in ("fresh", "aged"):
        p = world.rc_t1 + "/" + RR.run_key(RC_K, age, 0) + "/argv.txt"
        keep = open(p).read()
        open(p, "w").write(keep.replace("--replan-steps\n10", "--replan-steps\n5"))
        name, c = blocked(world)
        assert name == "BLOCKED" and not c["C5"]["pass"], age
        open(p, "w").write(keep + "--extra\n")
        assert blocked(world)[0] == "BLOCKED"
        os.remove(p)
        assert blocked(world)[0] == "BLOCKED"
        i = keep.split("\n").index("--tag")
        lines = keep.split("\n")
        lines[i + 1] = lines[i + 1].replace("RGC", "RGW")                                         # the tag still names RW's kind
        open(p, "w").write("\n".join(lines))
        assert blocked(world)[0] == "BLOCKED"
        lines = keep.split("\n")
        j = lines.index("--out-dir")
        lines[j + 1] = lines[j + 1].replace(world.rc_t1.replace("\\", "/"), world.rw_t1.replace("\\", "/")).replace("RGC", "RGW")      # the out dir points at RW's folder
        open(p, "w").write("\n".join(lines))
        assert blocked(world)[0] == "BLOCKED"
        open(p, "w").write(keep)
        assert blocked(world)[0] == "H-OFFSET"


# ------------------------------------------------------------------ the whole read
def test_read_all_end_to_end_names_beside_and_blocks(world, tmp_path):
    res, rc = RC.read_all(save=True, out_file=str(tmp_path / "RESULT_RC.json"))
    assert rc == 0 and res["name"] == "H-OFFSET" and res["controls_all_pass"], res.get("controls")
    assert json.load(open(tmp_path / "RESULT_RC.json"))["name"] == "H-OFFSET"
    be = res["beside_names_nothing"]["parts"]
    assert abs(be["D_C_RC_minus_BS_aged"]["D"] + 0.5) < 0.02 and abs(be["D_RW_minus_BS_aged"]["D"] + 0.5) < 0.02
    assert abs(be["additivity_residual_m"]) < 1e-9 and abs(be["fresh_part_RW_minus_RC"]["D"]) < 0.02
    assert res["fresh_guard_RC_minus_BS"]["status"] == "NOT-COMPUTABLE" and res["stated_guess_before_data"].startswith("D_C")
    assert res["c_K_m_per_s"] == [pytest.approx(0.2), pytest.approx(0.27)]
    bad = f"{world.out}/readout_s1.npz"
    z = dict(np.load(bad))
    np.savez(bad, **dict(z, b=np.asarray(float(z["b"]) + 1.0)))
    res2, rc2 = RC.read_all(save=False)
    assert rc2 == 2 and res2["name"] == "BLOCKED" and not res2["controls_all_pass"]


def test_read_all_never_writes_into_the_worlds_rw_or_rc_folders(world, tmp_path):
    def snap(root):
        return {p: os.path.getmtime(p) for p in glob.glob(f"{root}/**/*", recursive=True) if os.path.isfile(p)}
    before = [snap(world.rw_t1), snap(world.rw_out), snap(world.rc_t1), snap(world.out)]
    RC.read_all(save=True, out_file=str(tmp_path / "RESULT_RC.json"))
    assert before == [snap(world.rw_t1), snap(world.rw_out), snap(world.rc_t1), snap(world.out)]


def test_the_default_output_paths_are_rc_and_rc_only():
    assert RC.OUT_T1.startswith(RC.HERE) and RC.REPLAY.startswith(RC.HERE) and RC.OUT.startswith(RC.HERE)
    assert "ridgehead_w" not in RC.OUT_T1 and "ridgehead_w" not in RC.REPLAY and RC.RW_T1.startswith(RC.NR + "/ridgehead_w/out")
    assert RC.HERE + "/RESULT_RC.json" == RC.HERE + "/RESULT_RC.json" and "ridgehead_w" not in RC.HERE
