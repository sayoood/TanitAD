"""tests of re_read.py on SYNTHETIC dumps (141 episodes x 3 windows x 2 seeds, aged and fresh, arms RGE, RGW, BS, T9r): every name reachable and exact at its boundary, a deliberate-regression arm for EVERY control
(each mutation turns the name BLOCKED), and the whole read end to end.  Nothing is written into RE/ (a temp world, patched into the modules).
run: python -I -X utf8 -m pytest -q test_re_read.py --basetemp C:/Users/Admin/deepbank/re_bt -p no:cacheprovider"""
import glob
import json
import os
import shutil
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import fit_re as FE  # noqa: E402
import re_read as RE  # noqa: E402
import re_roll as ER  # noqa: E402

RR, SP, BR = RE.RR, RE.SP, RE.BR
REAL_BS_T1 = RR.BS_T1
N_EP, PER, DIM, NT = 141, 3, 24, 3
N = N_EP * PER
TRAIN_T0 = [35, 39, 43]
F = RE.F_CARD


def write_run(root, kind, age, k, s=None, drop_window=None):
    """a dump folder in lever 3's layout; straight reference track along x, cl = g + the along shift s ([N_EP, PER]) or g when s is None"""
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


def write_calls(path, rng, n_clips, t0s, mode="identity", n_bad=0, signal=True):
    ci, t0, tk, own, lg, h = [], [], [], [], [], []
    w0 = np.random.default_rng(3).normal(size=DIM) * 0.2
    for c in range(n_clips):
        for t in t0s:
            for k in range(NT):
                hh = rng.normal(size=DIM) * 2 + 1
                y = (hh @ w0 * 0.3 + rng.normal() * 0.1) if signal else rng.normal()
                ov = rng.uniform(2, 20)
                ci.append(c), t0.append(t), tk.append(k), own.append(ov), lg.append(ov + y), h.append(hh)
    own, lg = np.array(own), np.array(lg)
    np.savez(path, ci=np.array(ci), t0=np.array(t0), tick=np.array(tk), j=np.array(t0) + 10 * np.array(tk), own_v=own, logged_v=lg, dv=own - lg, dv_hat=np.zeros(len(ci)), h=np.array(h, np.float32), n_bad=np.int64(n_bad),
             mode=np.asarray(mode), m=np.int64(10), n_ticks=np.int64(NT), tick0_max_abs_dv_diff=np.float64(0.0))


class World:
    pass


def kind_shifts(d_re, d_rw, d_t9r, f_re, noise=0.02):
    """per seed: the aged along shifts of BS (3.0 m) and of RE / RW / T9r (BS + d), the fresh shift of RE"""
    def f(k):
        rng = np.random.default_rng(100 + k)
        sb = 3.0 + rng.normal(size=(N_EP, PER)) * 0.05
        nz = lambda i: rng.normal(size=(N_EP, PER)) * noise  # noqa: E731
        return {"BS": sb, "RGE": sb + d_re + nz(0), "RGW": sb + d_rw + nz(1), "T9r": sb + d_t9r + nz(2), "fresh_RGE": np.zeros((N_EP, PER)) + f_re + nz(3)}
    return f


def build_world(tmp_path, d_re=-1.3, d_rw=-0.9, d_t9r=0.0, f_re=0.0):
    w = World()
    w.root = tmp_path
    w.t1, w.rw_t1, w.bs_t1, w.out, w.replay, w.rec = (str(tmp_path / x) for x in ("t1", "rw_t1", "bs_t1", "out", "replay", "out/rec"))
    for d in (w.t1, w.rw_t1, w.bs_t1, w.out, w.replay, w.rec):
        os.makedirs(d, exist_ok=True)
    sh = kind_shifts(d_re, d_rw, d_t9r, f_re)
    rng = np.random.default_rng(5)
    for k in (0, 1):
        s = sh(k)
        for age in ("aged", "fresh"):
            write_run(w.bs_t1, "BS", age, k, s["BS"] if age == "aged" else None)
            write_run(w.bs_t1, "T9r", age, k, s["T9r"] if age == "aged" else None)
            write_run(w.rw_t1, "RGW", age, k, s["RGW"] if age == "aged" else None)
            write_run(w.t1, "RGE", age, k, s["RGE"] if age == "aged" else s["fresh_RGE"])
            shutil.copy(f"{REAL_BS_T1}/{RR.run_key('BS', age, k)}/argv.txt", f"{w.bs_t1}/{RR.run_key('BS', age, k)}/argv.txt")
        write_rec(f"{w.replay}/REC_RW_s{k}.npz", k)
        # the training recordings (identity, BS's own head), then the fit
        for form, t0s in (("aged_train", TRAIN_T0), ("fresh_train", [3, 7, 35])):
            rd = f"{w.t1}/{RR.run_key('RGE', form, k)}"
            os.makedirs(rd, exist_ok=True)
            write_calls(f"{rd}/re_calls.npz", rng, N_EP, t0s)
    # RW's first-call keys for the C3 tick-0 check (a temp copy of the shape of ridgehead_w/FIT_ROWS.json)
    w.rw_fit_rows = str(tmp_path / "RW_FIT_ROWS.json")
    json.dump({f"s{k}": {"aged": {"keys": [[c, t] for c in range(N_EP) for t in TRAIN_T0]}, "fresh": {"keys": [[c, t] for c in range(N_EP) for t in (3, 7, 35)]}} for k in (0, 1)}, open(w.rw_fit_rows, "w"))
    for k in (0, 1):
        js = FE.fit_seed(k, f"{w.t1}/{RR.run_key('RGE', 'aged_train', k)}/re_calls.npz", f"{w.t1}/{RR.run_key('RGE', 'fresh_train', k)}/re_calls.npz", w.out, f"{w.out}/FIT_ROWS.json", (N, N), rw_fit_rows=w.rw_fit_rows)
        assert FE.fit_good(js)
        z = np.load(f"{w.out}/readout_s{k}.npz")
        for age in ("aged", "fresh"):
            he = rng.normal(size=(N, DIM)).astype(np.float32) * 2 + 1
            dv_hat = (((he.astype(np.float64) - z["mu"]) / z["sd"]) @ z["w"] + float(z["b"]))
            od = f"{w.t1}/{RR.run_key('RGE', age, k)}"
            dv = np.load(f"{w.replay}/REC_RW_s{k}.npz")["dv"] if age == "aged" else np.zeros(N)
            np.savez(f"{od}/rw_first_call.npz", ci=np.repeat(np.arange(N_EP), PER), t0=np.tile([10, 20, 30], N_EP), dv=dv, own_v=rng.uniform(2, 20, N), h=he, dv_hat=dv_hat, n_bad=0, mode=np.asarray("readout"))
            json.dump({"mode": "readout", "readout_file": f"{w.out}/readout_s{k}.npz", "readout_sha256": RE.sha256_file(f"{w.out}/readout_s{k}.npz"), "seed": k, "age": age, "smoke_clips": 0}, open(f"{od}/RW_READOUT.json", "w"))
            open(f"{od}/argv.txt", "w").write("\n".join(ER.re_argv(age, k, out_root=w.t1)) + "\n")
    src = glob.glob(f"{w.bs_t1}/{RR.run_key('BS', 'aged', 0)}/dump_*")[0]                              # C1: the full-grid identity dump = a true copy of BS's
    c1 = f"{w.out}/c1full/{RR.run_key('RGE', 'aged', 0)}"
    os.makedirs(c1 + "/dump_x")
    for e in range(N_EP):
        shutil.copy(f"{src}/ep{e:04d}.npz", c1 + "/dump_x")
    json.dump({"mode": "identity", "readout_file": None, "readout_sha256": None, "seed": 0, "age": "aged", "smoke_clips": 0}, open(c1 + "/RW_READOUT.json", "w"))
    c1_calls(c1, rng)
    return w


def c1_calls(c1, rng, n_bad=0, mode="identity", rows=None):
    n = (rows or N) * NT
    np.savez(c1 + "/re_calls.npz", ci=np.zeros(n, np.int64), t0=np.zeros(n, np.int64), tick=np.zeros(n, np.int64), j=np.zeros(n, np.int64), own_v=np.zeros(n), logged_v=np.zeros(n), dv=np.zeros(n), dv_hat=np.zeros(n),
             h=np.zeros((n, 2), np.float32), n_bad=np.int64(n_bad), mode=np.asarray(mode), m=np.int64(10), n_ticks=np.int64(NT), tick0_max_abs_dv_diff=np.float64(0.0))


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    root = tmp_path_factory.mktemp("reworld")
    build_world(root / "w")
    return root / "w"


def patch_world(root, monkeypatch):
    w = World()
    w.root = root
    w.t1, w.rw_t1, w.bs_t1, w.out, w.replay, w.rec = (str(root / x) for x in ("t1", "rw_t1", "bs_t1", "out", "replay", "out/rec"))
    w.rw_fit_rows = str(root / "RW_FIT_ROWS.json")
    for k in (0, 1):                                                  # the fit log of the template names the template's files: point it at this copy
        fj = f"{w.out}/fit_s{k}.json"
        js = json.load(open(fj))
        js["inputs"]["calls_file_aged"] = f"{w.t1}/{RR.run_key('RGE', 'aged_train', k)}/re_calls.npz"
        js["inputs"]["calls_file_fresh"] = f"{w.t1}/{RR.run_key('RGE', 'fresh_train', k)}/re_calls.npz"
        json.dump(js, open(fj, "w"))
        fr = json.load(open(f"{w.out}/FIT_ROWS.json"))
        fr[f"s{k}"]["aged"]["file"], fr[f"s{k}"]["fresh"]["file"] = js["inputs"]["calls_file_aged"], js["inputs"]["calls_file_fresh"]
        json.dump(fr, open(f"{w.out}/FIT_ROWS.json", "w"))
    monkeypatch.setitem(SP.DUMP_ROOT, "RGE", w.t1)
    monkeypatch.setitem(SP.DUMP_ROOT, "RGW", w.rw_t1)
    monkeypatch.setitem(SP.DUMP_ROOT, "BS", w.bs_t1)
    monkeypatch.setitem(SP.DUMP_ROOT, "T9r", w.bs_t1)
    for kd in ("RGE", "RGW", "BS", "T9r"):
        monkeypatch.setitem(SP.REC, kd, [f"{w.replay}/REC_RW_s{k}.npz" for k in (0, 1)])
    for nm, v in (("OUT_T1", w.t1), ("OUT", w.out), ("REPLAY", w.replay), ("FIT_ROWS", f"{w.out}/FIT_ROWS.json"), ("N_WIN", N), ("N_WIN_FRESH", N)):
        monkeypatch.setattr(RE, nm, v)
    monkeypatch.setattr(FE, "RW_FIT_ROWS", w.rw_fit_rows)
    monkeypatch.setattr(FE, "N_WIN_AGED", N)
    monkeypatch.setattr(FE, "N_WIN_FRESH", N)
    monkeypatch.setattr(RR, "BS_T1", w.bs_t1)
    return w


@pytest.fixture
def world(template, tmp_path, monkeypatch):
    root = tmp_path / "w"
    shutil.copytree(template, root)
    json.dump(json.load(open(template / "RW_FIT_ROWS.json")), open(root / "RW_FIT_ROWS.json", "w"))
    return patch_world(root, monkeypatch)


def run_controls(w):
    return {"P0": RE.p0(), "C1": RE.c1_identity(c1_root=w.out + "/c1full", bs_t1=w.bs_t1), "C2": RE.c2_first_call(t1=w.t1, out=w.out, replay=w.replay), "C3": RE.c3_fit(out=w.out, fit_rows=w.out + "/FIT_ROWS.json", n_win=(N, N)),
            "C4": RE.c4_keys(), "C5": RE.c5_argv()}


def read_name(w):
    c = run_controls(w)
    DE, DF, DT, _ = RE.primary()
    return RE.name_of(DE, DF, DT, RE.controls_ok(c)), c, (DE, DF, DT)


def D(d, lo, hi, per):
    return {"D": d, "ci95": [lo, hi], "per_seed_D": list(per)}


GOOD_F, BAD_F = D(0.0, -0.1, 0.1, [0.0, 0.0]), D(0.3, 0.2, 0.4, [0.3, 0.3])
CLEAR_T = D(-1.5, -2.0, -1.1, [-1.4, -1.6])
NOCLEAR_T = D(-1.1, -1.6, -0.5, [-1.0, -1.2])
FLAT_E = D(0.0, -0.1, 0.1, [0.0, 0.0])
LOW_E = D(-0.5, -0.7, -0.3, [-0.4, -0.6])


# ------------------------------------------------------------------ names (pure)
def test_names_every_name_reachable_and_boundaries():
    n = RE.name_of
    assert n(LOW_E, GOOD_F, CLEAR_T, True) == "E-CLEARS"
    assert n(FLAT_E, GOOD_F, CLEAR_T, True) == "E-CLEARS"                                                   # the bar clause decides, D_E is not part of E-CLEARS
    assert n(LOW_E, GOOD_F, NOCLEAR_T, True) == "E-LOWERS"
    assert n(D(-F, -0.4, -0.01, [-0.2, -0.3]), GOOD_F, NOCLEAR_T, True) == "E-LOWERS"                       # D_E == -F is enough (<=)
    assert n(D(-F + 1e-9, -0.4, -0.01, [-0.2, -0.3]), GOOD_F, NOCLEAR_T, True) == "UNRESOLVED"
    assert n(D(-0.5, -0.7, 0.0, [-0.4, -0.6]), GOOD_F, NOCLEAR_T, True) == "UNRESOLVED"                      # interval below 0
    assert n(D(-0.5, -0.7, -0.3, [-0.4, 0.1]), GOOD_F, NOCLEAR_T, True) == "UNRESOLVED"                       # both seeds below 0
    assert n(LOW_E, BAD_F, NOCLEAR_T, True) == "E-TRADES" and n(FLAT_E, BAD_F, CLEAR_T, True) == "E-TRADES"   # either part, fresh not non-inferior
    assert n(LOW_E, D(0.2, 0.0, F, [0.2, 0.2]), NOCLEAR_T, True) == "E-TRADES"                                # upper end == F is NOT below F
    assert n(LOW_E, D(0.2, 0.0, F - 1e-9, [0.2, 0.2]), NOCLEAR_T, True) == "E-LOWERS"
    assert n(D(-0.5, -0.7, 0.0, [-0.4, -0.6]), BAD_F, NOCLEAR_T, True) == "UNRESOLVED"                       # neither part holds
    assert n(FLAT_E, GOOD_F, NOCLEAR_T, True) == "E-NO-EFFECT" and n(D(0.0, -F + 1e-9, F - 1e-9, [0, 0]), BAD_F, NOCLEAR_T, True) == "E-NO-EFFECT"
    assert n(D(0.0, -F, 0.1, [0, 0]), GOOD_F, NOCLEAR_T, True) == "UNRESOLVED"                                # interval touching -F is not inside
    assert n(D(0.5, 0.3, 0.7, [0.4, 0.6]), GOOD_F, NOCLEAR_T, True) == "E-RAISES" and n(D(0.5, 0.3, 0.7, [0.4, 0.6]), BAD_F, NOCLEAR_T, True) == "E-RAISES"
    assert n(D(F, 0.01, 0.4, [0.2, 0.3]), GOOD_F, NOCLEAR_T, True) == "E-RAISES"
    assert n(D(0.5, 0.0, 0.7, [0.4, 0.6]), GOOD_F, NOCLEAR_T, True) == "UNRESOLVED" and n(D(0.5, 0.3, 0.7, [0.4, -0.1]), GOOD_F, NOCLEAR_T, True) == "UNRESOLVED"
    assert set(RE.NAMES) == {r["primary"] for r in RE.MEANING_TABLE}


def test_bar_clause_boundaries():
    assert RE.bar_clears(D(-1.5, -2.0, -1.0001, [-1, -2])) and not RE.bar_clears(D(-1.5, -2.0, -1.0, [-1, -2]))              # upper end strictly below -1.0
    assert not RE.bar_clears(D(-0.2, -2.0, -1.5, [-1, -2])) and RE.bar_clears(D(-F, -2.0, -1.5, [-1, -2]))                    # point <= -F
    assert not RE.bar_clears(D(-1.5, -2.0, -1.5, [-1, 0.1])) and not RE.bar_clears(None)                                       # both seeds below 0


def test_blocked_when_a_control_fails_or_a_primary_is_missing():
    assert RE.name_of(LOW_E, GOOD_F, CLEAR_T, False) == "BLOCKED"
    for args in ((None, GOOD_F, CLEAR_T), (LOW_E, None, CLEAR_T), (LOW_E, GOOD_F, None)):
        assert RE.name_of(*args, True) == "BLOCKED"
    assert not RE.controls_ok({"P0": {"pass": True}}) and not RE.controls_ok({k: {"pass": True} for k in RE.REQUIRED_CONTROLS[:-1]})
    assert RE.controls_ok({k: {"pass": True} for k in RE.REQUIRED_CONTROLS}) and not RE.controls_ok({**{k: {"pass": True} for k in RE.REQUIRED_CONTROLS}, "C3": {"pass": "yes"}})


# ------------------------------------------------------------------ end to end on synthetic dumps, one world per name
def test_world_e_clears(world):
    name, c, (DE, DF, DT) = read_name(world)
    assert all(v["pass"] for v in c.values()), {k: v["pass"] for k, v in c.items()}
    assert name == "E-CLEARS" and DT["ci95"][1] < -1.0 and DE["D"] == pytest.approx(-0.4, abs=0.1) and abs(DF["D"]) < 0.05


def rewrite(w, d_re, d_rw, d_t9r, f_re):
    sh = kind_shifts(d_re, d_rw, d_t9r, f_re)
    for k in (0, 1):
        s = sh(k)
        for age in ("aged", "fresh"):
            write_run(w.t1, "RGE", age, k, s["RGE"] if age == "aged" else s["fresh_RGE"])
            write_run(w.rw_t1, "RGW", age, k, s["RGW"] if age == "aged" else None)
            write_run(w.bs_t1, "T9r", age, k, s["T9r"] if age == "aged" else None)


@pytest.mark.parametrize("shifts,want", [((-1.3, -0.9, -0.1, 0.0), "E-CLEARS"), ((-0.7, -0.2, -0.1, 0.0), "E-LOWERS"), ((-1.3, -0.9, -0.1, 0.8), "E-TRADES"), ((-0.9, -0.9, 0.0, 0.0), "E-NO-EFFECT"),
                                         ((0.0, -0.9, 0.0, 0.0), "E-RAISES"), ((-0.5, -0.5, 0.0, 0.0), "E-NO-EFFECT")])
def test_world_names(world, shifts, want):
    rewrite(world, *shifts)
    name, c, _ = read_name(world)
    assert all(v["pass"] for v in c.values())
    assert name == want


def test_world_unresolved(world):
    """RE - RW straddles zero by a margin wider than the floor: neither lowers nor no-effect nor raises"""
    rewrite(world, -0.55, -0.45, 0.0, 0.0)
    for k in (0, 1):
        write_run(world.t1, "RGE", "aged", k, kind_shifts(-0.55, -0.45, 0.0, 0.0, noise=0.9)(k)["RGE"])
    name, c, (DE, DF, DT) = read_name(world)
    assert all(v["pass"] for v in c.values())
    assert name in ("UNRESOLVED", "E-NO-EFFECT") and not (DE["ci95"][0] > -F and DE["ci95"][1] < F and name == "UNRESOLVED")


# ------------------------------------------------------------------ the deliberate-regression arm of EVERY control: each gives BLOCKED
def test_p0_mutant(tmp_path):
    shutil.copy(RE.PREREG_FILE, tmp_path / "p.md")
    (tmp_path / "p.sha").write_text(RE.sha256_file(RE.PREREG_FILE) + " *p.md\n")
    assert RE.p0(str(tmp_path / "p.md"), str(tmp_path / "p.sha"))["pass"]
    (tmp_path / "p.md").write_text(open(RE.PREREG_FILE, encoding="utf-8").read() + "x")
    assert not RE.p0(str(tmp_path / "p.md"), str(tmp_path / "p.sha"))["pass"]
    assert not RE.p0(str(tmp_path / "absent.md"), str(tmp_path / "p.sha"))["pass"]
    assert RE.p0()["pass"] is True                                                                          # the real frozen file, the real sha file, the value frozen in the script


def test_c1_mutants(world):
    assert RE.c1_identity(c1_root=world.out + "/c1full", bs_t1=world.bs_t1)["pass"]
    f = sorted(glob.glob(world.out + "/c1full/*/dump_x/ep0007.npz"))[0]                                      # one array differs by 1e-6: max abs diff must be exactly 0.0
    z = {k: v for k, v in np.load(f).items()}
    z["cl"] = z["cl"] + 1e-6
    np.savez(f, **z)
    assert not RE.c1_identity(c1_root=world.out + "/c1full", bs_t1=world.bs_t1)["pass"]


def test_c1_mutant_roll_sha_and_incomplete_every_call_record(world):
    c1 = world.out + "/c1full"
    assert not RE.c1_identity(c1_root=c1, bs_t1=world.bs_t1, roll_sha="0" * 64)["pass"]                      # rw_roll.py changed
    run = glob.glob(c1 + "/I10RGE_*")[0]
    c1_calls(run, None, rows=N - 1)
    r = RE.c1_identity(c1_root=c1, bs_t1=world.bs_t1)
    assert not r["pass"] and r["every_call_record_complete"] is False
    c1_calls(run, None, n_bad=1)
    assert not RE.c1_identity(c1_root=c1, bs_t1=world.bs_t1)["pass"]
    os.remove(run + "/re_calls.npz")
    assert not RE.c1_identity(c1_root=c1, bs_t1=world.bs_t1)["pass"]


def test_c1_mutant_not_the_full_grid_and_not_identity(world):
    c1 = world.out + "/c1full"
    run = glob.glob(c1 + "/I10RGE_*")[0]
    os.remove(glob.glob(run + "/dump_x/ep0140.npz")[0])
    assert not RE.c1_identity(c1_root=c1, bs_t1=world.bs_t1)["pass"]
    shutil.copy(glob.glob(world.bs_t1 + "/I10BS_RR50E1P30_s0/dump_*/ep0140.npz")[0], run + "/dump_x/")
    assert RE.c1_identity(c1_root=c1, bs_t1=world.bs_t1)["pass"]
    sc = json.load(open(run + "/RW_READOUT.json"))
    sc["mode"] = "readout"
    json.dump(sc, open(run + "/RW_READOUT.json", "w"))
    assert not RE.c1_identity(c1_root=c1, bs_t1=world.bs_t1)["pass"]


def test_c2_mutants(world):
    assert RE.c2_first_call(t1=world.t1, out=world.out, replay=world.replay)["pass"]
    p = f"{world.t1}/{RR.run_key('RGE', 'fresh', 1)}/rw_first_call.npz"
    z = {k: v for k, v in np.load(p).items()}
    z["dv_hat"] = z["dv_hat"] + 1e-3                                                                         # the rollout used something else than r(h): above the 1e-4 tolerance
    np.savez(p, **z)
    r = RE.c2_first_call(t1=world.t1, out=world.out, replay=world.replay)
    assert not r["pass"] and r["runs"]["fresh_s1"]["PASS"] is False and r["runs"]["aged_s0"]["PASS"] is True


def test_c2_mutant_readout_file_replaced_after_the_run(world):
    p = f"{world.out}/readout_s0.npz"
    z = {k: v for k, v in np.load(p).items()}
    z["b"] = z["b"] + 1.0
    np.savez(p, **z)
    assert not RE.c2_first_call(t1=world.t1, out=world.out, replay=world.replay)["pass"]


def test_c2_mutant_aged_dv_target_differs_from_the_record(world):
    p = f"{world.t1}/{RR.run_key('RGE', 'aged', 0)}/rw_first_call.npz"
    z = {k: v for k, v in np.load(p).items()}
    z["dv"] = z["dv"] + 0.01
    np.savez(p, **z)
    r = RE.c2_first_call(t1=world.t1, out=world.out, replay=world.replay)
    assert not r["pass"] and r["runs"]["aged_s0"]["dv_target_equals_record"] is False


def test_c3_mutants(world):
    assert RE.c3_fit(out=world.out, fit_rows=world.out + "/FIT_ROWS.json", n_win=(N, N))["pass"]
    fj = f"{world.out}/fit_s0.json"
    base = json.load(open(fj))
    for edit, why in ((lambda j: j.update({"lambda": 7.0}), "lambda not in the grid"), (lambda j: j.update({"eval_files_read_by_the_fit": ["grid_p30.json"]}), "an eval file read"),
                      (lambda j: j.update({"note": j["note"] + " grid_p30"}), "an eval file named in the log"), (lambda j: j["inputs"]["sha256"].update({"calls_aged": "0" * 64}), "calls file sha differs from the log"),
                      (lambda j: j.update({"lambdas": j["lambdas"][:7]}), "a 7-value grid (RW's)"), (lambda j: j.update({"n_rows_by_form": {"aged": 1, "fresh": 1}}), "row counts")):
        j = json.loads(json.dumps(base))
        edit(j)
        json.dump(j, open(fj, "w"))
        r = RE.c3_fit(out=world.out, fit_rows=world.out + "/FIT_ROWS.json", n_win=(N, N))
        assert not r["pass"], why
        json.dump(base, open(fj, "w"))
    assert RE.c3_fit(out=world.out, fit_rows=world.out + "/FIT_ROWS.json", n_win=(N, N))["pass"]


def test_c3_mutants_recording_not_identity_sign_tamper_and_missing_window(world):
    for form, mut in (("aged_train", "mode"), ("fresh_train", "sign"), ("aged_train", "drop")):
        p = f"{world.t1}/{RR.run_key('RGE', form, 0)}/re_calls.npz"
        keep = open(p, "rb").read()
        z = {k: v for k, v in np.load(p).items()}
        if mut == "mode":
            z["mode"] = np.asarray("readout")
        elif mut == "sign":
            z["dv"] = z["dv"] + 0.3
        else:
            sel = ~((z["ci"] == 5) & (z["t0"] == 35) & (z["tick"] == 2))
            z = {k: (v[sel] if getattr(v, "ndim", 0) >= 1 and len(v) == len(sel) else v) for k, v in z.items()}
        np.savez(p, **z)
        fj = f"{world.out}/fit_s0.json"
        j = json.load(open(fj))
        j["inputs"]["sha256"]["calls_aged"] = RE.sha256_file(j["inputs"]["calls_file_aged"])                  # keep the log's sha honest: the failure must come from the content
        j["inputs"]["sha256"]["calls_fresh"] = RE.sha256_file(j["inputs"]["calls_file_fresh"])
        json.dump(j, open(fj, "w"))
        fr = json.load(open(f"{world.out}/FIT_ROWS.json"))
        fr["s0"]["aged"]["sha256"], fr["s0"]["fresh"]["sha256"] = j["inputs"]["sha256"]["calls_aged"], j["inputs"]["sha256"]["calls_fresh"]
        json.dump(fr, open(f"{world.out}/FIT_ROWS.json", "w"))
        r = RE.c3_fit(out=world.out, fit_rows=world.out + "/FIT_ROWS.json", n_win=(N, N))
        assert not r["pass"], mut
        open(p, "wb").write(keep)


def test_c3_mutant_eval_clip_in_the_training_set(world, tmp_path):
    sel = tmp_path / "SEL.json"
    grid = json.load(open(FE.FIT.EVAL_GRID_AGED))
    sel.write_text(json.dumps({"clips": [grid["order"][0], "other"]}))
    r = RE.c3_fit(out=world.out, fit_rows=world.out + "/FIT_ROWS.json", n_win=(N, N), selection=str(sel))
    assert not r["pass"] and r["seeds"]["s0"]["disjoint"] is False


def test_c4_mutants(world):
    assert RE.c4_keys()["pass"]
    write_run(world.t1, "RGE", "aged", 1, kind_shifts(-1.3, -0.9, 0.0, 0.0)(1)["RGE"], drop_window=9)         # RE lost a window
    r = RE.c4_keys()
    assert not r["pass"] and r["primary"]["aged_s1"]["n_only_BS"] == 1
    write_run(world.t1, "RGE", "aged", 1, kind_shifts(-1.3, -0.9, 0.0, 0.0)(1)["RGE"])
    assert RE.c4_keys()["pass"]
    write_run(world.rw_t1, "RGW", "fresh", 0, None, drop_window=3)                                           # RE equals BS but not RW
    r = RE.c4_keys()
    assert not r["pass"] and r["primary"]["fresh_s0"]["equal_to_BS"] is True and r["primary"]["fresh_s0"]["equal_to_RW"] is False


def test_c5_mutants(world):
    assert RE.c5_argv()["pass"]
    p = f"{world.t1}/{RR.run_key('RGE', 'aged', 1)}/argv.txt"
    s = open(p, encoding="utf-8").read()
    open(p, "w", encoding="utf-8").write(s.replace("--replan-steps\n10", "--replan-steps\n9"))
    assert not RE.c5_argv()["pass"]
    open(p, "w", encoding="utf-8").write(s)
    os.remove(p)
    assert not RE.c5_argv()["pass"]


def test_every_control_failure_turns_the_name_blocked(world):
    name, c, _ = read_name(world)
    assert name == "E-CLEARS"
    write_run(world.t1, "RGE", "aged", 1, kind_shifts(-1.3, -0.9, 0.0, 0.0)(1)["RGE"], drop_window=9)
    name2, c2, _ = read_name(world)
    assert name2 == "BLOCKED" and not c2["C4"]["pass"]


# ------------------------------------------------------------------ the whole read, end to end, and what it writes
def _c1(w):
    return RE.c1_identity(c1_root=w.out + "/c1full", bs_t1=w.bs_t1)


def test_read_all_end_to_end(world, tmp_path, monkeypatch):
    monkeypatch.setattr(RE, "register_kind", lambda: None)                                                 # the fixture already registered the temp world
    out = tmp_path / "RESULT.json"
    res, rc = RE.read_all(save=True, out_file=str(out), families_file=str(tmp_path / "absent.json"))
    assert rc == 0 and res["controls_all_pass"] is True, json.dumps({k: {a: b for a, b in v.items() if a in ("pass", "problem", "runs", "seeds", "primary")} for k, v in res["controls"].items() if not v.get("pass")}, default=str)[:3000]
    assert res["name"] in RE.NAMES and os.path.isfile(out) and json.load(open(out))["name"] == res["name"]
    assert {"D_E", "D_F", "D_T", "controls", "beside_names_nothing", "fresh_guard", "meaning_committed"} <= set(res)
    assert "error" in res["beside_names_nothing"]["four_families_RE_minus_BS_and_RE_minus_RW"]                  # an absent engine file is recorded, never fatal
    assert res["fresh_guard"]["status"] == "NOT-COMPUTABLE"
    b = res["beside_names_nothing"]
    assert set(b["RE_minus_T9r"]) >= {"ra", "ex_a"} and b["fit_and_readout_on_eval_first_calls"]["s0"]["lambda"] in FE.LAMBDAS
