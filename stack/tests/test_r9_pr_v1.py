"""test_r9_pr_v1.py -- the V1 CPU tools (`stack/ops/r9e3_read/r9_pr_v1.py`).  Synthetic battery-layout dumps and rows; CPU only; no model, no Thor.

WHAT IS REAL AND WHAT IS SYNTHETIC.  REAL: the tip's own geometry / prior / scalar functions (kinematic_prior, refcv9_progress) and refcv8's own `h2n_fit` (imported through
r9e3_h2cn9.R8, with the epoch / wd grid SHORTENED inside the test by monkeypatching its module constants -- the recipe check itself lives in `cmd_fit`).  SYNTHETIC: every row and dump.
NOT COVERED HERE: the sealed readers on real E3 dumps (`score`): that needs the Thor-rolled trees (runbook step IC)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "ops" / "r9e3_read"
for _p in (str(ROOT), str(OPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import r9e3_h2cn9 as H  # noqa: E402
import r9_pr_v1 as V  # noqa: E402

TICKS = np.asarray(V.HZ8)


@pytest.fixture(autouse=True, scope="module")
def _isolate_refcv8_imports():
    path0, mods0 = list(sys.path), set(sys.modules)
    yield
    sys.path[:] = path0
    for k in set(sys.modules) - mods0:
        f = str(getattr(sys.modules.get(k), "__file__", "") or "").replace("\\", "/")
        if "/refcv8_pf/" in f or "refcv8-ship-r8-h2cn-factored" in f or "/2026-10-25-refcv9-l1/" in f:
            sys.modules.pop(k, None)
    H.R8._loaded = None


def _r8():
    try:
        return H.R8.get()
    except (SystemExit, ImportError, ModuleNotFoundError, OSError) as e:       # noqa: BLE001
        pytest.skip(f"refcv8 stage code not importable here: {e!r}")


# ------------------------------------------------------------------------------------------------------------ synthetic dumps
def make_dump(root: Path, clips, n_per=6, seed=0, plan_scale=0.9, with_extras=True, ci0=0, vmax=20.0):
    """Battery-layout dump: manifest + ep###.npz + decisions/ep###.npz + refcv6_extras.npz.  Straight driving; ego frame x = v0 * t; global pose rotated by yaw."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    (root / "decisions").mkdir(exist_ok=True)
    eps, ex = [], {k: [] for k in ("clip_index", "ws", "v_max_ms", "v_max_valid")}
    for fi, cid in enumerate(clips):
        v0 = rng.uniform(5, 15, n_per)
        a0 = rng.normal(0, 0.3, n_per)
        yaw = rng.uniform(-1, 1, n_per)
        pl = np.stack([rng.uniform(-50, 50, n_per), rng.uniform(-50, 50, n_per), yaw, v0], 1)
        t = (np.arange(1, 61) * 0.1)[None, :]
        xe, ye = v0[:, None] * t, np.zeros((n_per, 60))
        gx = pl[:, 0:1] + np.cos(yaw)[:, None] * xe - np.sin(yaw)[:, None] * ye
        gy = pl[:, 1:2] + np.sin(yaw)[:, None] * xe + np.cos(yaw)[:, None] * ye
        gt = np.stack([gx, gy, np.broadcast_to(yaw[:, None], gx.shape), np.broadcast_to(v0[:, None], gx.shape)], -1)
        tk = TICKS * 0.1
        plan = np.stack([plan_scale * v0[:, None] * tk[None, :], np.zeros((n_per, 8))], -1)
        ws = np.arange(n_per, dtype=np.int64) * 5 + 7
        ci = ci0 + fi
        np.savez(root / f"ep{fi:03d}.npz", g=np.zeros((n_per, 4, 2), np.float32), os=plan[:, :4].astype(np.float32), ws=ws, v0=v0.astype(np.float32), eid=np.array([fi]), clip_index=np.array([ci]))
        np.savez(root / "decisions" / f"ep{fi:03d}.npz", ws=ws, plan_full_nav_true=plan.astype(np.float32), ego_t0=np.stack([v0, a0, np.zeros(n_per), np.zeros(n_per)], 1),
                 pose_last=pl, gt_future_ext=gt, gt_future_valid_ext=np.ones((n_per, 60)))
        eps.append({"file_index": fi, "episode_index": fi, "clip_id": cid, "episode_id": fi, "n_windows": n_per})
        ex["clip_index"].append(np.full(n_per, ci)), ex["ws"].append(ws), ex["v_max_ms"].append(np.full(n_per, vmax)), ex["v_max_valid"].append(np.ones(n_per))
    (root / "manifest.json").write_text(json.dumps({"episodes": eps, "grid": {"n_windows": n_per * len(clips)}}))
    if with_extras:
        np.savez(root / "refcv6_extras.npz", **{k: np.concatenate(v) for k, v in ex.items()})
    return root


def make_bank(path: Path, dumps, d_z=512, seed=0):
    """Identity bank covering the windows of ``dumps`` (list of (dump_dir, ci0)); key (e_i, t) with ws = t + W - 1."""
    rng = np.random.default_rng(seed)
    e_i, t, traj = [], [], []
    for d in dumps:
        man = json.loads((Path(d) / "manifest.json").read_text())
        for e in man["episodes"]:
            z = np.load(Path(d) / f"ep{int(e['file_index']):03d}.npz")
            dz = np.load(Path(d) / "decisions" / f"ep{int(e['file_index']):03d}.npz")
            ci = int(z["clip_index"][0])
            e_i += [ci] * len(z["ws"])
            t += (z["ws"] - 7).tolist()
            traj.append(dz["plan_full_nav_true"])
    n = len(e_i)
    np.savez(path, e_i=np.asarray(e_i), t=np.asarray(t), z_tac=rng.normal(size=(n, d_z)).astype(np.float32), traj_own=np.concatenate(traj).astype(np.float32),
             meta_json=np.asarray(json.dumps({"window_W": 8})))
    return path


# ------------------------------------------------------------------------------------------------------------ select
def test_select_deterministic_order_independent_and_digest(tmp_path):
    ids = [f"clip-{i:05d}" for i in range(1000)]
    a, b = V.select_train300(ids), V.select_train300(list(reversed(ids)))
    assert a["ids"] == b["ids"] and len(a["ids"]) == 300 and a["list_digest12"] == b["list_digest12"]
    import hashlib
    ref = sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())[:300]       # independent re-derivation: the control
    assert a["ids"] == ref
    assert a["sha12"][0] == hashlib.sha256(ref[0].encode()).hexdigest()[:12]
    assert V.select_train300(ids[:999])["ids"] != a["ids"]                              # a different pool is a different list
    # the digest DEFINITION (MM 2026-12-05; the definition that produced aed6d0dc28d8 on the real pool, check_digest.log): raw ids in sha256(id) order
    assert a["list_digest12"] == hashlib.sha256("\n".join(ref).encode()).hexdigest()[:12]
    assert a["list_digest12"] != a["sha12_list_digest12"]                               # control: the sha12-list digest is a different number


def test_select_cli_refuses_eval_overlap_and_wrong_expected(tmp_path):
    ids = [f"clip-{i:05d}" for i in range(500)]
    (tmp_path / "ids.txt").write_text("\n".join(ids))
    sel = V.select_train300(ids)
    (tmp_path / "ev.txt").write_text("\n".join(sel["ids"][:2]))
    with pytest.raises(SystemExit):
        V.main(["select", "--ids", str(tmp_path / "ids.txt"), "--out-dir", str(tmp_path / "o"), "--eval-ids", str(tmp_path / "ev.txt")])
    (tmp_path / "ev.txt").write_text("not-a-train-clip")
    assert V.main(["select", "--ids", str(tmp_path / "ids.txt"), "--out-dir", str(tmp_path / "o"), "--eval-ids", str(tmp_path / "ev.txt"), "--expect", sel["list_digest12"]]) == 0
    with pytest.raises(SystemExit):                                                      # regression arm: a wrong expected digest is refused (rc 3)
        V.main(["select", "--ids", str(tmp_path / "ids.txt"), "--out-dir", str(tmp_path / "o"), "--expect", "000000000000"])
    pub = json.loads((tmp_path / "o" / "train300_sha12.json").read_text())
    assert "ids" not in pub and len(pub["sha12"]) == 300                                 # the landable file carries sha12 only


# ------------------------------------------------------------------------------------------------------------ geometry
def test_tip_guard_points_at_this_tree():
    assert str(ROOT.resolve()).replace("\\", "/") in V.tip_guard().replace("\\", "/")


def test_prior_arc_gt_arc_known_values():
    ego = np.array([[10.0, 0.0, 0.0, 0.0], [6.0, 0.0, 0.0, 0.0]])
    P = V.prior8_from_ego(ego)
    tk = TICKS * 0.1
    assert np.abs(V.arc8(P) - ego[:, :1] * tk[None]).max() < 1e-4              # constant speed, zero curvature: arc = v t (control)
    assert np.abs(P[..., 1]).max() < 1e-6
    ego2 = ego.copy()
    ego2[:, 1] = 1.0
    assert (V.arc8(V.prior8_from_ego(ego2)) > V.arc8(P)).all()                  # regression arm: a0 > 0 must move the arc


def test_gt8_valid8_and_features(tmp_path):
    d = make_dump(tmp_path / "d", ["c0", "c1"], n_per=4)
    R = V.load_roll(d)
    G = V.gt8_from(R["pose_last"], R["gt"])
    assert np.abs(V.arc8(G) - R["pose_last"][:, 3:4] * TICKS[None] * 0.1).max() < 1e-6       # GT arc = v0 t exactly after the frame change
    gtv = R["gtv"].copy()
    gtv[0, 29] = 0.0                                                                           # tick 30 invalid -> knots 4.. invalid, 0..3 valid
    v8 = V.valid8_from(gtv)
    assert v8[0].tolist() == [True] * 4 + [False] * 4 and v8[1].all()
    X = V.features(R["ego_t0"], None, None)
    assert X.shape == (8, 10) and (X[:, 0] == 1).all() and (X[:, 7] == 40.0).all() and (X[:, 9] == 0).all()      # ceiling absent -> 40 m/s, valid 0
    X2 = V.features(R["ego_t0"], R["v_max"], R["v_max_valid"])
    assert (X2[:, 7] == 20.0).all() and (X2[:, 9] == 1).all()


def test_apply_identity_and_mutations():
    rng = np.random.default_rng(1)
    v = rng.uniform(5, 15, 20)
    plan = np.stack([0.8 * v[:, None] * TICKS[None] * 0.1, np.zeros((20, 8))], -1)
    ego = np.stack([v, rng.normal(0, .3, 20), np.zeros(20), np.zeros(20)], 1)
    P = V.prior8_from_ego(ego)
    ds_id = V.arc8(plan) - V.arc8(P)                                           # the shift that reproduces the plan's own progress
    for kn in (V.S2_KNOTS, V.S6_KNOTS):
        out = V.arm_plan(plan, P, ds_id, kn)
        assert np.abs(out - plan[:, list(kn)]).max() < 1e-5                       # K-ZERO / identity (<= 1e-5 m)
        assert np.abs(V.arm_plan(plan, P, ds_id + 1.0, kn) - plan[:, list(kn)]).max() > 0.5    # regression arm: +1 m moves the points
    out = V.arm_plan(plan, P, -V.arc8(P) - 5.0, V.S2_KNOTS)                    # a hugely negative shift clips at 0: the plan's origin
    assert np.abs(out).max() < 1e-9
    out = V.arm_plan(plan, P, ds_id + 1e3, V.S2_KNOTS)                         # beyond the end: on the end ray, y stays 0 (lateral untouched, L-4)
    assert np.abs(out[..., 1]).max() < 1e-9


# ------------------------------------------------------------------------------------------------------------ rows
def _roll_set(tmp_path, n_tr=3, n_ev=2):
    tr = make_dump(tmp_path / "tr", [f"t{i}" for i in range(n_tr)], seed=1, ci0=100)
    e0 = make_dump(tmp_path / "e0", [f"e{i}" for i in range(n_ev)], seed=2, plan_scale=0.9)
    e1 = make_dump(tmp_path / "e1", [f"e{i}" for i in range(n_ev)], seed=2, plan_scale=0.7)       # same windows / GT / t0, a different plan (an inference-seed draw)
    bank_tr = make_bank(tmp_path / "btr.npz", [tr], seed=3)
    bank_ev = make_bank(tmp_path / "bev.npz", [e0], seed=4)
    return tr, e0, e1, bank_tr, bank_ev


def test_build_rows_and_guards(tmp_path):
    tr, e0, e1, btr, bev = _roll_set(tmp_path)
    bank = V.load_bank(bev)
    T = V.load_roll(tr, btr)
    E = {0: V.load_roll(e0, bank), 1: V.load_roll(e1, bank)}
    out = V.build_rows(T, E, expect_train_clips=3, eval_n_clips=2)
    meta = json.loads(str(out["meta_json"]))
    assert meta["n_train"] == 18 and meta["n_train_fit"] == 18 and meta["n_eval"] == 12 and meta["n_eval_valid8"] == 12 and meta["ceiling"].startswith("fed")
    assert out["tr_X"].shape == (18, 10) and out["tr_Z"].shape == (18, 512) and out["ev_plan8_s1"].shape == (12, 8, 2)
    assert not np.array_equal(out["ev_plan8_s0"], out["ev_plan8_s1"])
    assert np.abs(out["tr_H8"]).max() > 0
    # refusals (each a deliberate-regression arm)
    with pytest.raises(SystemExit):
        V.build_rows(T, E, expect_train_clips=300, eval_n_clips=2)                    # wrong train clip count
    with pytest.raises(SystemExit):
        V.build_rows(E[0] | {"Z": E[0]["Z"]}, E, expect_train_clips=None, eval_n_clips=2)   # train == eval clips: overlap
    with pytest.raises(SystemExit):
        V.build_rows(T, E, expect_train_clips=3, train_sha12=["000000000000"] * 3, eval_n_clips=2)
    bad = make_dump(tmp_path / "bad", ["e0", "e1"], seed=9)                             # a seed-1 dump whose GT differs: model-free arrays must match
    with pytest.raises(SystemExit):
        V.build_rows(T, {0: E[0], 1: V.load_roll(bad, bank)}, expect_train_clips=3, eval_n_clips=2)
    part = make_bank(tmp_path / "part.npz", [make_dump(tmp_path / "pp", ["e0"], seed=2)])    # a bank missing windows
    with pytest.raises(SystemExit):
        V.load_roll(e0, part)


def test_rows_file_roundtrip_and_cli(tmp_path):
    tr, e0, e1, btr, bev = _roll_set(tmp_path)
    rc = V.main(["rows", "--target", "8knot", "--rows", "train300", "--train-dump", str(tr), "--train-bank", str(btr), "--eval-bank", str(bev), "--eval-dump-s0", str(e0), "--eval-dump-s1", str(e1),
                 "--expect-train-clips", "3", "--expect-eval-clips", "2", "--out", str(tmp_path / "rows.npz")])
    assert rc == 0
    d = V.load_rows_v1(tmp_path / "rows.npz")
    assert d["meta"]["schema"] == V.SCHEMA_ROWS and d["tr_H8"].shape == (18, 8)


# ------------------------------------------------------------------------------------------------------------ comparator (IC3 reading of AMENDMENT 1)
def test_leaves_equal_amendment1_reading():
    a = {"delta": -0.0123, "lo": -0.02, "hi": -0.005, "n": 10, "a_mean": 1.0000000, "separated": True}
    assert V.leaves_equal(a, dict(a)) == []                                                  # control: identical
    b = dict(a, a_mean=1.0 + 3e-8)
    assert V.leaves_equal(a, b) == []                                                        # reported-beside mean within 1e-6 relative: passes
    assert V.leaves_equal(a, dict(a, delta=-0.0123 - 1e-9))                                  # regression arm: a verdict-bearing float differs by 1e-9 -> flagged
    assert V.leaves_equal(a, dict(a, n=11)) and V.leaves_equal(a, dict(a, separated=False))
    assert V.leaves_equal(a, dict(a, a_mean=1.001))


# ------------------------------------------------------------------------------------------------------------ fits
def _rows_dict(shift: bool, seed=0, n_ep_tr=10, n_ep_ev=6, per=24, z_signal=True):
    """Synthetic V1 rows.  H = 0.6 * v-ish scalar term + (z_signal) 0.8 * Z[:, 0] per knot.  shift=True: in EVAL the Z[:, 0] relation is absent (O2 'train-only' structure)."""
    rng = np.random.default_rng(seed)

    def blk(n_ep, with_rel):
        n = n_ep * per
        X = np.concatenate([np.ones((n, 1)), rng.normal(size=(n, 9))], 1)
        Z = rng.normal(size=(n, 32))     # MM: 32, not 512. With 240 train rows the recipe's epoch-CV stops a 512-wide head before it learns the planted dim (MEASURED, diag_fit.log)
        w = np.linspace(0.5, 1.5, 8)[None]
        Hm = 0.6 * X[:, 1:2] * w + (0.8 * Z[:, :1] * w if (z_signal and with_rel) else 0.0) + 0.05 * rng.normal(size=(n, 8))
        eid = np.asarray([f"e{i // per}" for i in range(n)])
        return X, Z, Hm, eid
    Xt, Zt, Ht, et = blk(n_ep_tr, True)
    Xe, Ze, He, ee = blk(n_ep_ev, not shift)
    ee = np.asarray(["v" + e for e in ee])
    return {"tr_X": Xt, "tr_Z": Zt, "tr_H8": Ht, "tr_V8": np.ones((len(Ht), 8), bool), "tr_eid": et, "ev_X": Xe, "ev_Z": Ze, "ev_H8": He, "ev_V8": np.ones((len(He), 8), bool), "ev_eid": ee}


@pytest.fixture(scope="module")
def short_recipe():
    r8 = _r8()
    F = r8.F
    old = (F.MLP_MAX_EP, F.MLP_WD)
    F.MLP_MAX_EP, F.MLP_WD = 200, (1e-2,)    # MM: the recipe's own epoch cap; 25 left both heads under-fit (TS-D train R2 0.34, MEASURED)
    yield F
    F.MLP_MAX_EP, F.MLP_WD = old


def test_o2_signature_pure():
    r = V.o2_signature([0.6, 0.6, 0.6, 0.6, 0, 0, 0, 0], [0.1, 0.1, 0.1, 0.1, 0, 0, 0, 0])
    assert abs(r["mean_drop"] - 0.5) < 1e-12 and r["signature"] is True and r["bar"] == 0.20
    assert V.o2_signature([0.3] * 8, [0.2] * 8)["signature"] is False                      # mean drop 0.10 < 0.20
    assert V.o2_signature([0.4] * 8, [0.2] * 8)["signature"] is True                        # exactly 0.20 -> True (>=)


def test_fit_all_controls(short_recipe):
    F = short_recipe
    rows = _rows_dict(shift=False)
    res = V.fit_all(rows, F, do_train_cv=True)
    r2 = res["r2"]
    em = res["n_eval_valid8"]
    assert em == len(rows["ev_H8"]) and res["n_train_fit"] == len(rows["tr_H8"])
    # TS-D reads the planted z signal, TS-S cannot, the DERANGED z does not help (K-DER must not beat TS-S): the probe-validity control
    assert np.mean(r2["TS-D"]["eval"]) > np.mean(r2["TS-S"]["eval"]) + 0.1
    assert np.mean(r2["K-DER"]["eval"]) < np.mean(r2["TS-D"]["eval"]) - 0.1
    assert np.mean(r2["K-DER"]["eval"]) <= np.mean(r2["TS-S"]["eval"]) + 0.05
    assert np.mean(r2["CF-D"]["eval"]) > np.mean(r2["TS-S"]["eval"])                          # cross-fitted on eval, z carries information there
    assert r2["TS-D"]["O2"]["signature"] is False                                             # no shift: held-out train R2 ~ eval R2
    # CF-D out-of-fold: predictions of rows in held-out folds only come from heads that never saw that episode (the loop asserts it); shapes:
    assert res["pred"]["CF-D"].shape == rows["ev_H8"].shape and res["pred"]["TS-D"].shape == rows["ev_H8"].shape


def test_fit_all_o2_signature_fires_under_shift(short_recipe):
    """Planted train-only z relation (absent on eval): held-out R2 inside train stays high, eval R2 collapses -> the O2 signature must read True.  The no-shift run above reads False."""
    res = V.fit_all(_rows_dict(shift=True, seed=3), short_recipe, do_train_cv=True)
    o2 = res["r2"]["TS-D"]["O2"]
    assert o2["signature"] is True and o2["mean_drop"] >= 0.20
    assert res["r2"]["TS-S"]["O2"]["mean_drop"] < o2["mean_drop"]


def test_fit_all_refuses_nothing_hidden_rows_with_invalid_knots_excluded_from_fit(short_recipe):
    rows = _rows_dict(shift=False, seed=5)
    rows["tr_V8"][:10, 6:] = False                                                           # those windows lack the 5-6 s GT: not fit rows
    res = V.fit_all(rows, short_recipe, do_train_cv=False)
    assert res["n_train_fit"] == len(rows["tr_H8"]) - 10


def _as_s6(src: Path, dst: Path) -> Path:
    """MM: an S6-surface like-dump of a synthetic S2 dump (same manifest / windows; os = E3's own plan at S6_KNOTS).  The apply guard refuses an S2 dump passed as S6."""
    import shutil
    dst.mkdir(parents=True)
    shutil.copy2(src / "manifest.json", dst / "manifest.json")
    for f in sorted(src.glob("ep*.npz")):
        z = np.load(f)
        arr = {k: z[k] for k in z.files}
        arr["os"] = np.load(src / "decisions" / f.name)["plan_full_nav_true"][:, list(V.S6_KNOTS)].astype(np.float32)
        np.savez(dst / f.name, **arr)
    return dst


def test_apply_cli_writes_cell_dumps(tmp_path):
    tr, e0, e1, btr, bev = _roll_set(tmp_path)
    e0s6 = _as_s6(e0, tmp_path / "e0_s6")
    assert V.main(["rows", "--target", "8knot", "--rows", "train300", "--train-dump", str(tr), "--train-bank", str(btr), "--eval-bank", str(bev), "--eval-dump-s0", str(e0), "--eval-dump-s1", str(e1),
                   "--expect-train-clips", "3", "--expect-eval-clips", "2", "--out", str(tmp_path / "rows.npz")]) == 0
    rows = V.load_rows_v1(tmp_path / "rows.npz")
    ds = V.arc8(rows["ev_plan8_s0"]) - V.arc8(rows["ev_P8"])                                  # the identity shift for seed 0's plan
    np.savez(tmp_path / "fit.npz", pred_X=ds)
    for s, d in ((0, e0), (1, e1)):
        pass
    rc = V.main(["apply", "--rows", str(tmp_path / "rows.npz"), "--fit", str(tmp_path / "fit.npz"), "--out-root", str(tmp_path / "cells"), "--arms", "X",
                 "--s2-dump-s0", str(e0), "--s6-dump-s0", str(e0s6)])
    assert rc == 0
    z = np.load(tmp_path / "cells" / "X" / "S2_s0" / "ep000.npz")
    src = np.load(e0 / "ep000.npz")
    assert z["os"].shape == src["os"].shape and np.abs(z["os"] - src["os"]).max() < 1e-4        # identity shift: os == E3's own S2 slots 0-3 (V0 IC1 analogue)
    z6 = np.load(tmp_path / "cells" / "X" / "S6_s0" / "ep000.npz")
    src6 = np.load(e0s6 / "ep000.npz")
    assert z6["os"].shape == src6["os"].shape == (src["os"].shape[0], 6, 2) and np.abs(z6["os"] - src6["os"]).max() < 1e-4   # identity shift on S6 too
    for k in ("g", "ws", "v0"):
        assert np.array_equal(z[k], src[k])                                                    # nothing but `os` changes
    ds2 = ds + 1.0                                                                             # regression arm: a shifted fit must move the dump
    np.savez(tmp_path / "fit2.npz", pred_X=ds2)
    V.main(["apply", "--rows", str(tmp_path / "rows.npz"), "--fit", str(tmp_path / "fit2.npz"), "--out-root", str(tmp_path / "cells2"), "--arms", "X", "--s2-dump-s0", str(e0)])
    assert np.abs(np.load(tmp_path / "cells2" / "X" / "S2_s0" / "ep000.npz")["os"] - src["os"]).max() > 0.5


# ====================================================================================================================== w1_fd_vs: the S6 CEILING-COMPLIANT mask, each side's OWN plan
# (sealed PREREG_R9_PROGRESS_RESIDUAL sec 3: W1 is read with `r9_e3_w12.py` "W1/W2, S6 compliant").  Found on the first real run: the glue passed population="compliant" with no mask -> Refused.
_W12_NEP, _W12_NWIN = 6, 6
_GT = "CCDACD"


def _lp(v0, v_last):
    sp = np.linspace(v0, v_last, 6)
    return np.stack([np.cumsum(sp), np.zeros(6)], axis=-1)


def _vl(c, v0):
    return {"C": v0, "D": v0 - 3.0, "A": v0 + 3.0}[c]


def _s6_dump(root: Path, name: str, plan_cls: str, seed=0):
    """Synthetic S6 dump: per episode 6 windows, GT classes `_GT`, plan classes `plan_cls` (C cruise / D decel / A accel)."""
    d = root / name
    d.mkdir(parents=True)
    eps = []
    for e in range(_W12_NEP):
        v0 = np.array([8.0 + e + 0.5 * w for w in range(_W12_NWIN)])
        G = np.stack([_lp(v0[w], _vl(_GT[w], v0[w])) for w in range(_W12_NWIN)])
        P = np.stack([_lp(v0[w], _vl(plan_cls[w], v0[w])) for w in range(_W12_NWIN)])
        np.savez(d / f"ep{e:03d}.npz", g=G, os=P, ws=np.arange(_W12_NWIN) + 10 * e, v0=v0)
        eps.append({"file_index": e, "episode_index": e, "clip_id": f"clip-{e:03d}", "n_windows": _W12_NWIN})
    (d / "manifest.json").write_text(json.dumps({"tiers": {"os": "T1"}, "grid": {"name": "6s", "dt_s": 1.0, "k": 6}, "episodes": eps, "inference_seed": {"seed": seed}}), encoding="utf-8")
    return d


def _mask_npz(root: Path, ref: Path, comp_per_ep: str, seed=0, name="mask.npz"):
    """A DEPLOY8_POS-like npz: S6_compliant per window from `comp_per_ep` ('1'/'0' x 6), and a DECOY S6_pos (all-decel) that must NEVER become a plan."""
    ws = np.concatenate([np.arange(_W12_NWIN) + 10 * e for e in range(_W12_NEP)])
    clip = np.repeat(np.arange(_W12_NEP), _W12_NWIN)
    comp = np.tile(np.array([c == "1" for c in comp_per_ep]), _W12_NEP)
    decoy = np.stack([_lp(8.0, 5.0)] * (_W12_NEP * _W12_NWIN))
    p = root / name
    np.savez(p, S6_pos=decoy, S6_ws=ws, S6_clip=clip, S6_compliant=comp, meta_json=json.dumps({"inference_seed": seed}))
    return p


@pytest.fixture()
def _w12env():
    W12, _, _ = V._score_modules()
    try:
        W12.battery_code_dir()
    except W12.Refused as ex:
        pytest.skip(f"refcv8 battery code not in this tree: {ex}")
    return W12


def test_w1_fd_vs_runs_on_compliant_mask_with_each_sides_own_plan(tmp_path, _w12env):
    # GT cruise windows 0,1,4; compliant mask keeps windows 0,1,2,3 -> cruise pop {0,1}, decel pop {2}.
    a = _s6_dump(tmp_path, "a", "DCDACD")          # a: false decel at cruise window 0 only (of {0,1})  -> FD 0.5 ; MD 0 (decel win 2 -> D)
    b = _s6_dump(tmp_path, "b", "CCCACD")          # b: no false decel -> FD 0 ; misses the decel at 2 -> MD 1
    npz = _mask_npz(tmp_path, b, "111100")
    r = V.w1_fd_vs(str(a), str(b), 0, str(npz), expect_episodes=_W12_NEP)
    assert r["FD"]["n"] == 2 * _W12_NEP and r["MD"]["n"] == 1 * _W12_NEP           # the compliant population, not all 24 / 12 windows
    assert r["FD"]["population"] == "compliant" and r["_doc"]["n_compliant"] == 4 * _W12_NEP
    assert r["FD"]["rate_a"] == pytest.approx(0.5) and r["FD"]["rate_b"] == pytest.approx(0.0)    # each side's OWN dump plan
    assert r["MD"]["rate_a"] == pytest.approx(0.0) and r["MD"]["rate_b"] == pytest.approx(1.0)
    assert r["FD"]["delta"] == pytest.approx(0.5)
    # the npz's DECOY S6_pos (all decel) was NOT used as b's plan: with it FD_b would be 1.0, MD_b 0.0
    assert r["_doc"]["compliant_npz_sha256"] and r["_doc"]["compliant_mask_sha256"]
    # the mask really restricts: a different mask moves the population
    npz2 = _mask_npz(tmp_path, b, "000111", name="mask2.npz")
    r2 = V.w1_fd_vs(str(a), str(b), 0, str(npz2), expect_episodes=_W12_NEP)
    assert r2["FD"]["n"] == 1 * _W12_NEP and r2["MD"]["n"] == 1 * _W12_NEP


def test_w1_fd_vs_identity_delta_zero_not_separated(tmp_path, _w12env):
    a = _s6_dump(tmp_path, "a", "DCDACD")
    npz = _mask_npz(tmp_path, a, "111100")
    r = V.w1_fd_vs(str(a), str(a), 0, str(npz), expect_episodes=_W12_NEP)
    for k in ("FD", "MD"):
        assert r[k]["delta"] == 0 and not r[k]["separated"]


def test_w1_fd_vs_red_arm_drop_the_mask_refuses(tmp_path, _w12env):
    """RED arm: no mask -> the sealed population is undefined -> the glue refuses (never silently all windows); build() itself still refuses 'compliant' without a mask."""
    a = _s6_dump(tmp_path, "a", "DCDACD")
    b = _s6_dump(tmp_path, "b", "CCCACD")
    with pytest.raises(SystemExit):
        V.w1_fd_vs(str(a), str(b), 0, None, expect_episodes=_W12_NEP)
    with pytest.raises(_w12env.Refused):
        _w12env.build(str(a), str(b), seed=0, split="all", arm_a="os", arm_b="os", population="compliant", labels=("A", "B"), expect_episodes=_W12_NEP)


def test_w1_fd_vs_mask_npz_misaligned_or_wrong_seed_refuses(tmp_path, _w12env):
    a = _s6_dump(tmp_path, "a", "DCDACD")
    b = _s6_dump(tmp_path, "b", "CCCACD")
    with pytest.raises(_w12env.Refused):
        V.w1_fd_vs(str(a), str(b), 0, str(_mask_npz(tmp_path, b, "111100", seed=1, name="s1.npz")), expect_episodes=_W12_NEP)      # npz built for inference seed 1
    bad = tmp_path / "bad.npz"
    z = dict(np.load(_mask_npz(tmp_path, b, "111100", name="ok.npz")))
    z["S6_ws"] = z["S6_ws"] + 1                                                                                                    # windows shifted -> another window's mask
    np.savez(bad, **z)
    with pytest.raises(_w12env.Refused):
        V.w1_fd_vs(str(a), str(b), 0, str(bad), expect_episodes=_W12_NEP)


def test_build_compliant_npz_default_none_is_bit_identical_and_exclusive(tmp_path, _w12env):
    """The new keyword defaults to None (existing callers unchanged); with b_plan_npz it is refused as ambiguous; vs b_plan_npz the plan REPLACEMENT differs from the mask-only read."""
    a = _s6_dump(tmp_path, "a", "DCDACD")
    b = _s6_dump(tmp_path, "b", "CCCACD")
    npz = _mask_npz(tmp_path, b, "111100")
    base = _w12env.build(str(a), str(b), seed=0, population="all", labels=("A", "B"), expect_episodes=_W12_NEP, n_boot=50)
    same = _w12env.build(str(a), str(b), seed=0, population="all", labels=("A", "B"), expect_episodes=_W12_NEP, n_boot=50, compliant_npz=None)
    assert json.dumps(base, sort_keys=True, default=str) == json.dumps(same, sort_keys=True, default=str)
    with pytest.raises(_w12env.Refused):
        _w12env.build(str(a), str(b), seed=0, labels=("A", "B"), expect_episodes=_W12_NEP, b_plan_npz=str(npz), compliant_npz=str(npz))
    rep = _w12env.build(str(a), str(b), seed=0, labels=("A", "B"), expect_episodes=_W12_NEP, b_plan_npz=str(npz), n_boot=50)       # plan REPLACED by the decoy (all decel)
    only = _w12env.build(str(a), str(b), seed=0, labels=("A", "B"), expect_episodes=_W12_NEP, compliant_npz=str(npz), n_boot=50)
    assert rep["lon_indicators"]["FD"]["rate_b"] == pytest.approx(1.0) and only["lon_indicators"]["FD"]["rate_b"] == pytest.approx(0.0)
