"""v0_lib.py -- loaders and the post-cap re-timing emulation for rung V0 of PREREG_R9_PROGRESS_RESIDUAL (sealed).

Imports the SEALED E3 instruments from the exported tip tree (`tree/`, mirror tip ee797111); nothing about a metric is re-implemented here.
This file only (1) loads the banked dumps, (2) builds the cells' 8-knot plans with the tip's own re-timing functions, (3) writes cell dumps in the
battery-dump layout so the sealed readers score them unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

V0 = Path("C:/Users/Admin/pres_work/v0")
TREE = V0 / "tree"
SEAL = "ee4657ae8fdc5b415820bcfbbe32573a400eee03caf3b1e62825db440233b202"
PREREG = Path("C:/Users/Admin/pres_work/package/TanitAD Research Lab/Architecture & Inference/Research/2026-10-27-perception-redesign/e3/progres/PREREG_R9_PROGRESS_RESIDUAL.md")
HORIZON_TICKS = (5, 10, 15, 20, 30, 40, 50, 60)
S2_KNOTS = (0, 1, 2, 3)
S6_KNOTS = (1, 3, 4, 5, 6, 7)
SURF_KNOTS = {"S2": S2_KNOTS, "S6": S6_KNOTS}

PULL = V0 / "pull"
E3READ = Path("C:/Users/Admin/e3read_work/pull")
BANKED = E3READ / "read"
S2_DUMP = {s: PULL / f"E3_R9_pf/dump_s{s}" for s in (0, 1)}
S6_DUMP = {s: E3READ / f"E3_R9_pf/s6_s{s}" for s in (0, 1)}
FLOOR_DUMP = {s: PULL / f"floor_dump/s{s}" for s in (0, 1)}
R8_S6 = {s: Path(f"C:/Users/Admin/refcv8_eval_archive/battery/step48852ema_pf/s6_s{s}") for s in (0, 1)}
R8_PLAN = {s: Path(f"C:/Users/Admin/w12b_tip/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv8-ship-r8-h2cn-factored/out/arms/h2cn/H2CN_DEPLOY8/DEPLOY8_POS_step48852ema_pf_s{s}.npz") for s in (0, 1)}
BATTERY_CODE = TREE / "FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-15-refcv8-milestone-battery/code"
SPLIT = TREE / "inputs/DEV_HOLD_SPLIT.json"


def seal_check() -> str:
    h = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if h != SEAL:
        raise SystemExit(f"[v0] REFUSED: the prereg hashes to {h}, the seal is {SEAL}")
    return h


def setup_paths():
    for p in (TREE / "stack", TREE / "stack/scripts", TREE / "stack/ops/r9e3_read", TREE / "taniteval", TREE / "l1"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


setup_paths()
import numpy as np  # noqa: E402


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------------------------ loading
def load_surface(dump_dir, surf: str) -> dict:
    """Per-window arrays in the manifest's episode order.  Needs ep###.npz (g, os, ws, v0, ha0_ext) and decisions/ep###.npz (plan_full_nav_true, ego_t0, pose_last, gt_future_ext)."""
    d = Path(dump_dir)
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    cols = {k: [] for k in ("g", "os", "ha0_ext", "v0", "ws", "plan", "ego_t0", "pose_last", "gt", "gtv", "pw")}
    clip, keys = [], []
    for e in man["episodes"]:
        f = f"ep{int(e['file_index']):03d}.npz"
        z, dz = np.load(d / f), np.load(d / "decisions" / f)
        if not np.array_equal(z["ws"], dz["ws"]):
            raise SystemExit(f"[v0] {d}/{f}: ws differs between the arm file and decisions")
        n = z["ws"].size
        cols["g"].append(z["g"].astype(np.float64)[..., :2])
        cols["os"].append(z["os"].astype(np.float64)[..., :2])
        cols["ha0_ext"].append(z["ha0_ext"].astype(np.float64)[..., :2])
        cols["v0"].append(z["v0"].astype(np.float64).reshape(-1))
        cols["ws"].append(z["ws"].astype(np.int64).reshape(-1))
        cols["plan"].append(dz["plan_full_nav_true"].astype(np.float64)[..., :2])
        cols["ego_t0"].append(dz["ego_t0"].astype(np.float64))
        cols["pose_last"].append(dz["pose_last"].astype(np.float64))
        cols["gt"].append(dz["gt_future_ext"].astype(np.float64))
        cols["gtv"].append(dz["gt_future_valid_ext"].astype(np.float64))
        ep, wsv = dz["ep_poses"].astype(np.float64), z["ws"].astype(np.int64)
        cols["pw"].append(np.stack([ep[wsv - 1], ep[wsv]], 1))      # provider-frame poses (x, y, yaw, v) at ws-1, ws: the echo's own t0 window
        clip += [str(e["clip_id"])] * n
        keys += [(str(e["clip_id"]), int(w)) for w in z["ws"]]
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out.update(clip=np.asarray(clip), keys=keys, man=man, dir=str(d), surf=surf, knots=SURF_KNOTS[surf])
    return out


# ------------------------------------------------------------------------------------------------------------------ geometry (the tip's own functions)
def _tools():
    import torch
    from tanitad.models import kinematic_prior as KP
    from tanitad.refs import refcv9_progress as R9P
    return torch, KP, R9P


def prior8(S: dict) -> np.ndarray:
    """P = ha0_ext_pose at the 8 knots, from the dump's own t0 ego block (v0, a0, omega0, kappa0); the tip's `prior_path`."""
    torch, KP, _ = _tools()
    e = torch.from_numpy(S["ego_t0"].astype(np.float32))
    k0 = KP._pose_kappa0(e[:, 2], e[:, 0])               # the prior's own floor (v >= 2 m/s) and cap (0.3); ego_t0[:, 3] is the RAW omega/v and is NOT used (control IC7)
    P = KP.prior_path(e[:, 1], k0, e[:, 0], HORIZON_TICKS)
    return P.numpy().astype(np.float64)


def prior8_provider(S: dict) -> np.ndarray:
    """A1b: ha0_ext_pose on the PROVIDER-frame t0 window (ep_poses[ws-1], ep_poses[ws]) = the clock the banked floor `ha0_ext` lives on (its a0 is this window's
    backward difference: control IC6b).  v0 = the dump v0, omega0 = wrapped yaw difference, kappa0 = the prior's own `_pose_kappa0`; the tip's `prior_path`."""
    torch, KP, _ = _tools()
    pw = S["pw"]
    a0 = (pw[:, 1, 3] - pw[:, 0, 3]) / 0.1
    dy = pw[:, 1, 2] - pw[:, 0, 2]
    om = (np.arctan2(np.sin(dy), np.cos(dy))) / 0.1
    v0 = torch.from_numpy(S["v0"].astype(np.float32))
    k0 = KP._pose_kappa0(torch.from_numpy(om.astype(np.float32)), v0)
    P = KP.prior_path(torch.from_numpy(a0.astype(np.float32)), k0, v0, HORIZON_TICKS)
    return P.numpy().astype(np.float64)


def gt8(S: dict) -> np.ndarray:
    """GT at the 8 knots in the ego frame of pose_last (identity with dump `g` is a control)."""
    pl = S["pose_last"]
    idx = np.asarray(HORIZON_TICKS) - 1
    P = S["gt"][:, idx, :2]
    c, s = np.cos(pl[:, 2]), np.sin(pl[:, 2])
    dx, dy = P[..., 0] - pl[:, None, 0], P[..., 1] - pl[:, None, 1]
    return np.stack([c[:, None] * dx + s[:, None] * dy, -s[:, None] * dx + c[:, None] * dy], -1)


def arc(O: np.ndarray) -> np.ndarray:
    torch, _, R9P = _tools()
    return R9P.arc_at_slots(torch.from_numpy(O.astype(np.float64))).numpy()


def retime(path: np.ndarray, s: np.ndarray) -> np.ndarray:
    """The tip's `refcv9_progress.retime` (monotone clip is applied by the caller via `monotone`)."""
    torch, _, R9P = _tools()
    return R9P.retime(torch.from_numpy(path.astype(np.float64)), torch.from_numpy(s.astype(np.float64))).numpy()


def monotone(s: np.ndarray) -> np.ndarray:
    torch, _, R9P = _tools()
    return R9P.monotone_progress(torch.from_numpy(s.astype(np.float64))).numpy()


def emulate(S: dict, s_full: np.ndarray) -> np.ndarray:
    """Re-time the window's 8-knot plan to progress `s_full` [N, 8] (already the s at the 8 knots), monotone over the EVALUATED knots only (A3), then sub-sample the surface's knots."""
    kn = list(S["knots"])
    s = monotone(s_full[:, kn])                       # [N, len(kn)]
    path = S["plan"]
    torch, _, R9P = _tools()
    geo = R9P.polyline_geometry(torch.from_numpy(path))
    out = R9P.eval_polyline(geo, torch.from_numpy(s)).numpy()
    return out                                        # [N, len(kn), 2]


# ------------------------------------------------------------------------------------------------------------------ cell dumps
def write_cell_dump(src_dir, dst_dir, S: dict, new_os: np.ndarray):
    """Copy of the battery dump layout (manifest + ep###.npz with all the arrays) with `os` replaced.  decisions/ are not copied."""
    src, dst = Path(src_dir), Path(dst_dir)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    shutil.copy2(src / "manifest.json", dst / "manifest.json")
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    off = 0
    for e in man["episodes"]:
        f = f"ep{int(e['file_index']):03d}.npz"
        z = np.load(src / f)
        n = z["ws"].size
        arr = {k: z[k] for k in z.files}
        arr["os"] = new_os[off:off + n].astype(np.float32)
        if arr["os"].shape != z["os"].shape:
            raise SystemExit(f"[v0] {f}: new os {arr['os'].shape} vs {z['os'].shape}")
        np.savez(dst / f, **arr)
        off += n
    if off != len(new_os):
        raise SystemExit(f"[v0] cell dump row count {off} != {len(new_os)}")
    return str(dst)
