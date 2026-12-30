#!/usr/bin/env python3
"""The pictures of the cameras beside and behind the car for HAct 2 (card H-HACT2-23, arm Vf0): which picture belongs to which scene, and each picture laid on a cylinder as a tile of its own with its own camera.

Cameras ``CAMS``: of front left and front right the download kept only the outer part (the 120 degree picture holds the rest), of left, right and rear the whole picture, all made small (544 x 306, ``open_cut2.small``).
The tiles live on the same cylinder as the 120 degree picture (``F_REF`` pixels per radian, 16 px patches, a 26 x 64 grid): a tile of ``WIDE[c]`` x ``ROWS[1]`` patches stands in the middle columns, rows ``ROWS``.
The upright axis of a tile's cylinder is the camera's own; the camera is only turned about it to the middle of what the picture shows. Undistortion: each picture's own matrix and Brown distortion (k1 k2 p1 p2 k3), as
the 120 degree picture's stitch applies them. No picture is copied: the archives stay the store.

The road users far behind the car: the packs hold them only to 12 m behind (``hact2_data.boxes``: x > -12). ``list`` writes the complement beside, same frame, times, columns and kinds, for -45 < x <= -12 and |y| < 30
(each at its own time): ``rear_box`` [n, A, 11, 5], ``rear_ok`` [n, A, 11], ``rear_kind`` [n, A], ``rear_cut`` [n] (road users that did not fit, nearest first). The packs stay as they are.

A list file (npz) of ``list``: ``token`` [n], ``where`` [n, 2, 5] (frame 0 = 0.5 s before, 1 = now; -1 = not there), ``tars``, per picture ``pic_tar``, ``pic_off``, ``pic_size``, ``pic_cam``, ``pic_path``,
``pic_calib`` [P, 21] (fx fy cx cy, five distortion numbers, rotation camera -> car row by row, place in the car), and ``complete`` (False only after ``--partial``), ``counts`` (json).

``list --front-only``: scenes for which no side picture was ever fetched (the further moments of card H-HACT2-21). Their list names no picture at all, says so (``front_only``), and holds the road users behind like every other."""
from __future__ import annotations

import argparse
import glob
import io
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import tarfile

import numpy as np
import torch
import torch.nn.functional as F

import hact_data as D
import hact2_data as D2
from tanitad.models.hact import F_REF, IMG_H, IMG_W

CAMS = ("L0", "R0", "L1", "R1", "B0")                       # L0 and R0: the outer part only
WIDE = {"L0": 20, "R0": 20, "L1": 38, "R1": 38, "B0": 38}   # patches across: the distortion widens a camera to 72 degrees
ROWS = (2, 22)                                              # first patch row and rows a side tile fills
GRID = (26, 64)
PATCH = 16
SRC = (1920, 1080)                                          # the recorded picture, width and height
SMALL = (544, 306)                                          # as ``open_cut2.small`` stores it
CROP = {"L0": (0, 283), "R0": (261, 544), "L1": (0, 544), "R1": (0, 544), "B0": (0, 544)}       # columns of the small picture that were kept
R2_MAX = 1.2                                                # the distortion polynomial is monotonic well beyond the corners (r2 about 0.85); further out it folds back
LOGS = "/home/nvidia/r8ns/navtrain/navsim_logs/trainval"
STEP_US, STEP_TOL_US = 500000, 60000                        # the earlier frame: 0.5 s before, as the download chose it
PACK_X, ROAD_Y = (-12.0, 100.0), 30.0                        # the window of ``hact2_data.boxes``: -12 < x < 100, |y| < 30
REAR_X = (-45.0, -12.0)                                     # the complement behind: -45 < x <= -12
REAR_A = 128                                                # road users per scene in the rear set
CACHE = 256                                                 # sampling grids held on the device


def distort(x, y, d):
    """Brown distortion of places ``x``, ``y`` on the plane at distance 1; ``d`` = (k1, k2, p1, p2, k3), numbers or arrays that fit."""
    k1, k2, p1, p2, k3 = d[..., 0], d[..., 1], d[..., 2], d[..., 3], d[..., 4]
    r2 = x * x + y * y
    rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y


def undistort(xd, yd, d, steps: int = 60):
    """The inverse of :func:`distort` by repeated correction (arrays)."""
    x, y = xd, yd
    for _ in range(steps):
        a, b = distort(x, y, d)
        x, y = x + (xd - a), y + (yd - b)
    return x, y


def middle(calib: np.ndarray, cam: str) -> np.ndarray:
    """``calib`` [P, 21] -> the turn [P] (radians, positive = to the right) from the camera's axis to the middle of what its stored picture shows, along the camera's horizon row."""
    a, b = CROP[cam]
    k = SRC[0] / SMALL[0]
    edges = np.array([a * k - 0.5, b * k - 0.5])                              # left and right edge in the recorded picture's pixels
    xd = (edges[None, :] - calib[:, 2:3]) / calib[:, 0:1]
    x, _ = undistort(xd, np.zeros_like(xd), calib[:, None, 4:9])
    return np.arctan(x).mean(1)


def turned(calib: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """``calib`` [P, 21] -> the tile cameras [P, 12]: the camera turned about its upright axis by ``turn`` (rotation tile camera -> car row by row, place)."""
    R = calib[:, 9:18].reshape(-1, 3, 3)
    c, s, o, i = np.cos(turn), np.sin(turn), np.zeros_like(turn), np.ones_like(turn)
    m = np.stack([c, o, s, o, i, o, -s, o, c], -1).reshape(-1, 3, 3)
    return np.concatenate([(R @ m).reshape(len(R), 9), calib[:, 18:21]], 1)


def sample_grid(calib: torch.Tensor, turn: float, cam: str, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Where every pixel of the tile takes from in the stored picture: grid [16 h, 16 w, 2] for ``grid_sample`` (align_corners False) and whether the camera sees it [16 h, 16 w]."""
    w, (r0, h) = WIDE[cam], ROWS
    a, b = CROP[cam]
    cw = b - a
    f = lambda x: torch.as_tensor(x, dtype=torch.float64, device=device)
    u = torch.arange(w * PATCH, dtype=torch.float64, device=device) + PATCH * (GRID[1] // 2 - w // 2)
    v = torch.arange(h * PATCH, dtype=torch.float64, device=device) + PATCH * r0
    phi = ((u - (IMG_W - 1) / 2) / F_REF)[None].expand(h * PATCH, -1)
    yn = ((v - (IMG_H - 1) / 2) / F_REF)[:, None].expand(-1, w * PATCH)
    c, s = math.cos(turn), math.sin(turn)
    sp, cp = torch.sin(phi), torch.cos(phi)
    X, Y, Z = c * sp + s * cp, yn, -s * sp + c * cp                          # the ray in the camera's own axes
    front = Z > 1e-6
    x, y = X / Z.clamp_min(1e-6), Y / Z.clamp_min(1e-6)
    near = front & (x * x + y * y < R2_MAX)
    k = f(calib)
    xd, yd = distort(x, y, k[4:9])
    us = (k[0] * xd + k[2] + 0.5) * SMALL[0] / SRC[0] - 0.5 - a
    vs = (k[1] * yd + k[3] + 0.5) * SMALL[1] / SRC[1] - 0.5
    valid = near & (us >= 0) & (us <= cw - 1) & (vs >= 0) & (vs <= SMALL[1] - 1)
    g = torch.stack([(us + 0.5) / cw * 2 - 1, (vs + 0.5) / SMALL[1] * 2 - 1], -1)
    return torch.where(valid[..., None], g, torch.zeros_like(g)).float(), valid


def covered(valid: torch.Tensor, cam: str) -> torch.Tensor:
    """[16 h, 16 w] -> patches of the 26 x 64 grid that are at least 90 % covered."""
    w, (r0, h) = WIDE[cam], ROWS
    share = F.avg_pool2d(valid[None, None].float(), PATCH)[0, 0]
    ok = torch.zeros(GRID, dtype=torch.bool, device=valid.device)
    ok[r0:r0 + h, GRID[1] // 2 - w // 2:GRID[1] // 2 + w // 2] = share >= 0.9 - 1e-6
    return ok


# ----------------------------------------------------------------------------------------------- road users

def in_pack(xy: np.ndarray) -> np.ndarray:
    return (xy[:, 0] > PACK_X[0]) & (xy[:, 0] < PACK_X[1]) & (np.abs(xy[:, 1]) < ROAD_Y)


def in_rear(xy: np.ndarray) -> np.ndarray:
    return (xy[:, 0] > REAR_X[0]) & (xy[:, 0] <= REAR_X[1]) & (np.abs(xy[:, 1]) < ROAD_Y)


def road_users(fr: list, tab: dict, i: int, inside, room: int) -> dict:
    """The road users of ``hact2_data.boxes`` with the window as an argument (that function has its own written in): frame of t0 = row ``i``, the times ``T_BOX``, x, y, heading, length, width; nearest ``room`` first.
    With :func:`in_pack` and room ``A_MAX`` this gives the pack's own numbers bit for bit (tested against ``boxes``)."""
    T = D2.T_BOX
    tr, there = {}, np.zeros(len(T), bool)
    for h, j in enumerate(T):
        k = i + j
        if k >= len(fr) or abs((tab["t"][k] - tab["t"][i]) / 1e6 - 0.5 * j) > 0.06:
            continue
        there[h] = True
        a = fr[k]["anns"]
        b = np.asarray(a["gt_boxes"], np.float64).reshape(-1, 7)
        dy = tab["yaw"][k] - tab["yaw"][i]
        c, s = np.cos(dy), np.sin(dy)
        p = D.se2_rel(tab["xy"][i], tab["yaw"][i], tab["xy"][k])
        xy = np.stack([p[0] + c * b[:, 0] - s * b[:, 1], p[1] + s * b[:, 0] + c * b[:, 1]], -1)
        for q in np.flatnonzero(inside(xy)):
            t = a["track_tokens"][q]
            r = tr.setdefault(t, [D2.KIND.get(str(a["gt_names"][q]), 2), np.zeros((len(T), 5), np.float32), np.zeros(len(T), bool)])
            r[1][h], r[2][h] = (xy[q, 0], xy[q, 1], np.arctan2(np.sin(b[q, 6] + dy), np.cos(b[q, 6] + dy)), b[q, 3], b[q, 4]), True
    v = sorted(tr.values(), key=lambda r: np.hypot(*r[1][r[2]][:, :2].T).min())
    n = min(len(v), room)
    B, O, K = np.zeros((room, len(T), 5), np.float16), np.zeros((room, len(T)), bool), np.full(room, 2, np.int8)
    for q in range(n):
        K[q], B[q], O[q] = v[q][0], v[q][1], v[q][2]
    return dict(box=B, box_t=there, box_ok=O, kind=K, box_cut=len(v) - n)


class Around:
    """The pictures beside and behind for the scenes ``tokens``. ``files`` = the packed lists, comma separated."""

    def __init__(self, files: str, tokens: np.ndarray, device: str):
        self.device = torch.device(device)
        tars, P, at, rows = [], {k: [] for k in ("pic_tar", "pic_off", "pic_size", "pic_cam", "pic_calib")}, {}, []
        self.complete, self.counts, n_pic = True, [], 0
        rear = {k: [] for k in ("rear_box", "rear_ok", "rear_kind")}
        first = 0                                                                  # the first row of this list among all rows
        row_of = {}
        for f in str(files).split(","):
            with np.load(f) as z:
                if "rear_box" not in z.files:
                    raise SystemExit(f"ZZREFUSE_around: {f} holds no road users behind: make the list again")
                for k in rear:
                    rear[k].append(z[k])
                for i, t in enumerate(z["token"].tolist()):
                    row_of.setdefault(str(t), first + i)
                first += len(z["token"])
                w = z["where"]
                for i, t in enumerate(z["token"].tolist()):
                    at.setdefault(str(t), (len(rows), i))
                rows.append(np.where(w >= 0, w + n_pic, -1))
                for k in P:
                    P[k].append(z[k] + len(tars) if k == "pic_tar" else z[k])
                tars += [str(x) for x in z["tars"]]
                n_pic += len(z["pic_off"])
                self.complete &= bool(z["complete"])
                self.counts.append(json.loads(str(z["counts"])))
        tokens = np.asarray(tokens)
        lost = [str(t) for t in tokens.tolist() if str(t) not in at]
        if lost:
            raise SystemExit(f"ZZREFUSE_around: {len(lost)} of {len(tokens)} scenes are in no list of side pictures, the first {lost[0]}")
        missing = [x for x in tars if not os.path.exists(x)]
        if missing:
            raise SystemExit(f"ZZREFUSE_around: an archive of the list is gone: {missing[0]}")
        self.tars, self.token = tars, tokens
        if len({x.shape[1:] for x in rear["rear_box"]}) != 1:
            raise SystemExit("ZZREFUSE_around: the lists hold rear sets of different sizes: make them again")
        self._row = np.array([row_of[str(t)] for t in tokens.tolist()], np.int64)
        self._rear = {k: torch.from_numpy(np.concatenate(v)) for k, v in rear.items()}      # stays on the CPU; a batch goes to the device
        self.where = np.stack([rows[at[str(t)][0]][at[str(t)][1]] for t in tokens.tolist()]).astype(np.int64) if len(tokens) else np.full((0, 2, len(CAMS)), -1, np.int64)
        self.tar, self.off, self.size, self.cam = (np.concatenate(P[k]).astype(np.int64) for k in ("pic_tar", "pic_off", "pic_size", "pic_cam"))
        self.calib = np.concatenate(P["pic_calib"]).astype(np.float64).reshape(-1, 21)
        self.turn = np.zeros(len(self.calib))
        for c, name in enumerate(CAMS):
            m = self.cam == c
            if m.any():
                self.turn[m] = middle(self.calib[m], name)
        self.rig = torch.from_numpy(turned(self.calib, self.turn)).float().to(self.device)
        keys = np.concatenate([self.cam[:, None].astype(np.float64), self.calib[:, :18]], 1)
        self.kind = np.unique(keys, axis=0, return_inverse=True)[1].reshape(-1) if len(keys) else np.zeros(0, np.int64)     # pictures with one calibration share a sampling grid
        self._grids = {}

    def rear(self, rows) -> dict:
        """The road users behind of the scenes ``rows`` [B] (positions in ``tokens``): ``box`` [B, A, 11, 5] float, ``box_ok`` [B, A, 11], ``kind`` [B, A], on the device. The times are the pack's ``box_t``."""
        r = np.asarray(torch.as_tensor(rows).cpu()).reshape(-1).astype(np.int64)
        if len(r) and (r.min() < 0 or r.max() >= len(self._row)):
            raise SystemExit("ZZREFUSE_around: no such row")
        at = torch.from_numpy(self._row[r])
        return dict(box=self._rear["rear_box"][at].float().to(self.device), box_ok=self._rear["rear_ok"][at].to(self.device), kind=self._rear["rear_kind"][at].to(self.device))

    def picture(self, i) -> torch.Tensor:
        """Picture ``i`` -> uint8 [306, w, 3], read from its archive by offset. Opens the file anew every time, so forked workers do not share a position."""
        from PIL import Image
        i = int(i)
        if not 0 <= i < len(self.off):
            raise SystemExit(f"ZZREFUSE_around: no picture {i}")
        with open(self.tars[self.tar[i]], "rb") as f:
            f.seek(int(self.off[i]))
            d = f.read(int(self.size[i]))
        im = np.array(Image.open(io.BytesIO(d)).convert("RGB"))
        a, b = CROP[CAMS[self.cam[i]]]
        if im.shape != (SMALL[1], b - a, 3):
            raise SystemExit(f"ZZREFUSE_around: picture {i} is {im.shape}, not {(SMALL[1], b - a, 3)}")
        return torch.from_numpy(im)

    def _grid(self, i: int) -> tuple:
        k = int(self.kind[i])
        got = self._grids.get(k)
        if got is None:
            name = CAMS[self.cam[i]]
            g, valid = sample_grid(self.calib[i], float(self.turn[i]), name, self.device)
            got = (g, valid, covered(valid, name))
            if len(self._grids) >= CACHE:
                self._grids.pop(next(iter(self._grids)))
            self._grids[k] = got
        return got

    def tiles(self, cam: int, im: torch.Tensor, pics: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pictures ``im`` [M, 306, w, 3] (uint8) of camera ``cam`` whose numbers are ``pics`` [M] -> tiles uint8 [M, 16 h, 16 w, 3] on the device, 0 where the camera sees nothing, and ok [M, 26, 64]."""
        name = CAMS[cam]
        a, b = CROP[name]
        pics = [int(x) for x in torch.as_tensor(pics).reshape(-1).tolist()]
        if tuple(im.shape) != (len(pics), SMALL[1], b - a, 3):
            raise SystemExit(f"ZZREFUSE_around: pictures of {name} are {tuple(im.shape)}, not {(len(pics), SMALL[1], b - a, 3)}")
        if any(i < 0 or i >= len(self.off) or self.cam[i] != cam for i in pics):
            raise SystemExit(f"ZZREFUSE_around: a picture number is not one of camera {name}")
        w, h = WIDE[name] * PATCH, ROWS[1] * PATCH
        if not pics:
            return torch.zeros(0, h, w, 3, dtype=torch.uint8, device=self.device), torch.zeros(0, *GRID, dtype=torch.bool, device=self.device)
        got = [self._grid(i) for i in pics]
        g, valid, ok = (torch.stack([x[j] for x in got]) for j in range(3))
        x = im.to(self.device).permute(0, 3, 1, 2).float()
        y = F.grid_sample(x, g, mode="bilinear", padding_mode="border", align_corners=False) * valid[:, None]
        return y.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1), ok


# ----------------------------------------------------------------------------------------------- the list

def archives(tars: str) -> tuple[list, dict, dict]:
    """The finished archives in the folder ``tars`` (NAME.tar beside NAME.json): paths, members ``recording/CAM/file.jpg`` -> (archive, offset, size), and what their records say."""
    paths, at, rec = [], {}, {"recordings": set(), "broken": 0, "unfinished": 0}
    for t in sorted(glob.glob(os.path.join(tars, "*.tar"))):
        j = t[:-4] + ".json"
        if not os.path.exists(j):
            rec["unfinished"] += 1
            continue
        q = json.load(open(j, encoding="utf-8"))
        rec["recordings"] |= set(q["recordings"])
        rec["broken"] += int(q["broken"])
        with tarfile.open(t, "r:") as f:
            for m in f:
                if m.isfile():
                    at[m.name.split("/", 1)[1]] = (len(paths), m.offset_data, m.size)
        paths.append(os.path.abspath(t))
    rec["unfinished"] += len(glob.glob(os.path.join(tars, "*.tar.part")))
    return paths, at, rec


def calibration(cam: dict) -> np.ndarray:
    K, d = np.asarray(cam["cam_intrinsic"], np.float64), np.asarray(cam["distortion"], np.float64).reshape(-1)
    R, t = np.asarray(cam["sensor2lidar_rotation"], np.float64), np.asarray(cam["sensor2lidar_translation"], np.float64)
    if d.shape != (5,) or K[0, 1] != 0 or R.shape != (3, 3):
        raise SystemExit("ZZREFUSE_calibration: not a camera with five distortion numbers and no skew")
    return np.concatenate([[K[0, 0], K[1, 1], K[0, 2], K[1, 2]], d, R.reshape(-1), t.reshape(3)])


def _recording(job: tuple) -> dict:
    """One recording's part of a list: per scene the pictures it needs (path and calibration) and the road users behind."""
    g, rows, tokens, box_t, logs = job
    f = os.path.join(logs, g + ".pkl")
    if not os.path.exists(f):
        raise SystemExit(f"ZZREFUSE_log: no recording {f}")
    with open(f, "rb") as h:
        q = pickle.load(h)
    tab = D.log_table(g, logs)
    out = []
    for i, tok, there in zip(rows, tokens, box_t):
        k = tab["row"].get(tok)
        if k is None:
            raise SystemExit(f"ZZREFUSE_scene: {tok} is not in recording {g}")
        early = k > 0 and abs(q[k]["timestamp"] - q[k - 1]["timestamp"] - STEP_US) < STEP_TOL_US
        pics = []
        for fr, j in (([0, k - 1],) if early else ()) + ((1, k),):
            for c, name in enumerate(CAMS):
                cam = q[j]["cams"]["CAM_" + name]
                pics.append((fr, c, str(cam["data_path"]), calibration(cam)))
        r = road_users(q, tab, k, in_rear, REAR_A)
        if not np.array_equal(r["box_t"], there):
            raise SystemExit(f"ZZREFUSE_rear: {tok}: the times of the recording are not the pack's box_t")
        out.append((i, bool(early), pics, r["box"], r["box_ok"], r["kind"], r["box_cut"]))
    return {"rows": out}


def make_list(pack: str, tars: str, out: str, partial: bool = False, logs: str = LOGS, jobs: int = 1, front_only: bool = False) -> dict:
    if front_only == bool(tars):
        raise SystemExit("ZZREFUSE_around: a list of scenes with front pictures only names no archives, every other list does")
    with np.load(pack) as z:
        token, log, box_t = [str(x) for x in z["token"].tolist()], [str(x) for x in z["log"].tolist()], z["box_t"].astype(bool)
    paths, at, rec = ([], {}, {"recordings": set(), "broken": 0, "unfinished": 0}) if front_only else archives(tars)
    n = len(token)
    where = np.full((n, 2, len(CAMS)), -1, np.int64)
    rear_box, rear_ok = np.zeros((n, REAR_A, len(D2.T_BOX), 5), np.float16), np.zeros((n, REAR_A, len(D2.T_BOX)), bool)
    rear_kind, rear_cut = np.full((n, REAR_A), 2, np.int8), np.zeros(n, np.int32)
    by = {}
    for i, g in enumerate(log):
        by.setdefault(g, []).append(i)
    todo = [(g, rows, [token[i] for i in rows], box_t[rows], logs) for g, rows in sorted(by.items())]       # by recording, in this order whatever ``jobs`` is
    num, P = {}, {k: [] for k in ("pic_tar", "pic_off", "pic_size", "pic_cam", "pic_path", "pic_calib")}
    wanted, lost, no_earlier = set(), set(), 0
    pool = mp.get_context("fork").Pool(jobs) if jobs > 1 else None
    try:
        for part in (pool.imap(_recording, todo) if pool else map(_recording, todo)):
            for i, early, pics, B, O, K, cut in part["rows"]:
                no_earlier += not early
                rear_box[i], rear_ok[i], rear_kind[i], rear_cut[i] = B, O, K, cut
                for fr, c, p, calib in pics:
                    wanted.add(p)
                    if p not in at:
                        lost.add(p)
                        continue
                    if p not in num:
                        num[p] = len(P["pic_off"])
                        for key, v in zip(P, (*at[p], c, p, calib)):
                            P[key].append(v)
                    where[i, fr, c] = num[p]
    finally:
        if pool:
            pool.terminate()
            pool.join()
    absent = sorted(set(by) - rec["recordings"])
    users, cut = int(rear_ok.any(2).sum()), int(rear_cut.sum())
    counts = {"scenes": n, "recordings": len(by), "recordings in no archive": len(absent), "scenes without the earlier frame in the recording": int(no_earlier), "pictures wanted": len(wanted), "pictures found": len(num),
              "pictures missing": len(lost), "missing per camera": {c: sum("/CAM_" + c + "/" in p for p in lost) for c in CAMS}, "scenes with all five of now": int((where[:, 1] >= 0).all(1).sum()),
              "scenes with none of now": int((where[:, 1] < 0).all(1).sum()), "archives": len(paths), "unfinished archives": rec["unfinished"], "broken in the archives": rec["broken"],
              "road users behind kept": users, "road users behind cut": cut, "share of road users behind cut": round(cut / max(1, users + cut), 6)}
    complete = not absent and len(lost) <= rec["broken"]
    if not complete and not partial and not front_only:
        raise SystemExit(f"ZZREFUSE_around_incomplete: {json.dumps(counts)}")
    arr = {"token": np.array(token), "where": where, "tars": np.array(paths, dtype=str), "pic_tar": np.array(P["pic_tar"], np.int64), "pic_off": np.array(P["pic_off"], np.int64),
           "pic_size": np.array(P["pic_size"], np.int64), "pic_cam": np.array(P["pic_cam"], np.int64), "pic_path": np.array(P["pic_path"], dtype=str),
           "pic_calib": np.array(P["pic_calib"], np.float64).reshape(-1, 21), "complete": np.array(complete), "front_only": np.array(front_only), "counts": np.array(json.dumps(counts)),
           "rear_box": rear_box, "rear_ok": rear_ok, "rear_kind": rear_kind, "rear_cut": rear_cut}
    with open(out + ".part", "wb") as h:
        np.savez_compressed(h, **arr)
    os.replace(out + ".part", out)
    return {**counts, "complete": complete, **({"front_only": True} if front_only else {})}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("list", help="which side picture belongs to which scene of a pack")
    q.add_argument("--pack", required=True)
    q.add_argument("--tars", default="")
    q.add_argument("--out", required=True)
    q.add_argument("--partial", action="store_true", help="allow archives that are not there yet; the file says so")
    q.add_argument("--front-only", action="store_true", help="scenes for which no side picture was fetched; the file says so")
    q.add_argument("--logs", default=LOGS)
    q.add_argument("--jobs", type=int, default=1, help="processes; the file is the same whatever their number")
    a = ap.parse_args(argv)
    print("ZZAROUND_LIST_DONE", json.dumps(make_list(a.pack, a.tars, a.out, a.partial, a.logs, a.jobs, a.front_only)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
