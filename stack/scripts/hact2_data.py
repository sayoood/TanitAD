#!/usr/bin/env python3
"""HAct 2 data (Thor). Builds on ``hact_data.py`` (same splits, plans, scores, frames) and adds what the second version learns from.

    hact2_data.py frames  --out DIR --sets A,B                       every camera frame the training scenes need, once: present, 0.5 s earlier, 1, 2, 4, 6 s later -> frames.json (CPU)
    hact2_data.py feats   --out DIR --weights W --tap N|end [--basis F] [--site F --work DIR]   DINOv3 ViT-L patches (26 x 64) after block N in 96 numbers -> cells.npy, rig.npy (GPU, resumable)
    hact2_data.py pack    --set NAME --work DIR --frames DIR --extras DIR --out F ...   one file per set: plans, key, scores, when each plan fails, progress, reference drive, boxes of road users, frame rows (CPU)

Labels (later frames, boxes, scores, failure times, reference drive) are for training and reading only. A set's inputs at inference: the frames at t0 - 0.5 s and t0, the camera, measured ego motion,
the turn command, the plans and the planner's key."""
from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hact_data as D  # noqa: E402

W1, W2 = "/home/nvidia/hact/work/", "/home/nvidia/hact/work2/"
STEPS = (-1, 0, 2, 4, 8, 12)                               # frames of a scene, in half seconds from t0 (hact2.FRAME_T)
OLDER = (-2, -3)                                           # the two pictures before those, for an arm that reads them (hact2.OLDER_T)
T_BOX = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12)                # half seconds at which road users are recorded
A_MAX = 96
KIND = {"vehicle": 0, "pedestrian": 1, "bicycle": 1}       # every other name: 2 (cones, barriers, signs, generic objects)
SETS = {"train": W1, "r2": W1, "r1": W1, "d": W2, "x": W2}


def _holds_next(tok: str) -> bool:
    import torch
    torch.set_num_threads(1)
    return len(torch.load(D.v2ep(tok), map_location="cpu", weights_only=True, mmap=True)["jpeg_len"]) > 1


def frame_items(sets) -> list:
    """[(key, source)]: key (log, position) of every wanted frame that some file holds. The file of a token holds its own frame and, unless the drive ended there, the one 0.5 s later (looked up in every such file)."""
    import multiprocessing as mp
    ix = D.token_index()
    own = {(r["log"], r["pos"]): t for t, r in ix.items()}
    want = set()
    for s in sets:
        for t in json.load(open(SETS[s] + f"tokens_{s}.json", encoding="utf-8"))["tokens"]:
            want |= {(ix[t]["log"], ix[t]["pos"] + j) for j in STEPS}
    out = {}
    for k in want:
        if k in own and os.path.exists(D.v2ep(own[k])):
            out[k] = ("v2ep", own[k], 0)
        else:
            p = own.get((k[0], k[1] - 1))
            if p and ix[p]["next_token"] and os.path.exists(D.v2ep(p)):
                out[k] = ("v2ep", p, 1)
    later = [k for k, v in out.items() if v[2] == 1]
    with mp.get_context("fork").Pool(6) as pool:
        there = pool.map(_holds_next, [out[k][1] for k in later], chunksize=32)
    for k, ok in zip(later, there):
        if not ok:
            del out[k]
    return sorted(out.items())


def cmd_frames(a):
    os.makedirs(a.out, exist_ok=True)
    it = frame_items(a.sets.split(","))
    json.dump({"items": [[list(k), list(v)] for k, v in it]}, open(os.path.join(a.out, "frames.json"), "w", encoding="utf-8"))
    print("ZZH2_FRAMES", len(it), "of them only as a next frame", sum(v[2] == 1 for _, v in it))


def items_of(a) -> tuple[list, dict | None]:
    site = D.site_of(a.site) if a.site else None
    if site:
        toks = json.load(open(os.path.join(a.work, "tokens_nt.json"), encoding="utf-8"))["tokens"]
        return sorted((("nt:" + t, j - 3), ("bank", t, j)) for t in toks for j in range(4 - a.back, 4)), site
    if a.r1:
        return sorted((("r1:" + t, j - 3), ("bank", t, j)) for t in json.load(open(W1 + "tokens_r1.json", encoding="utf-8"))["tokens"] for j in range(4 - a.back, 4)), None
    return [((k[0], k[1]), tuple(v)) for k, v in json.load(open(os.path.join(a.out, "frames.json"), encoding="utf-8"))["items"]], None


class Mixed:
    """Pictures of the training files and of files that hold many JPEGs one after the other (simulated scenes, source ("file", path without ending, which one))."""

    def __init__(self, rest, items):
        self.rest, self.items, self.open = rest, items, {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        kind, p, n = self.items[i][1]
        if kind != "file":
            return self.rest[i]
        import torch
        from torchvision.io import decode_jpeg
        if p not in self.open:
            with np.load(p + ".npz") as z:
                self.open[p] = (np.memmap(p + ".bin", np.uint8, "r"), z["at"])
        raw, at = self.open[p]
        return i, decode_jpeg(torch.from_numpy(np.array(raw[at[n]:at[n + 1]]))).permute(1, 2, 0), -1


def frames(items, *bank):
    fr = D.Frames(items, *bank)
    return Mixed(fr, items) if any(v[0] == "file" for _, v in items) else fr


def rig_rows(items, site=None) -> np.ndarray:
    """``hact_data.rig_rows``; a picture of a simulated scene has its camera beside it."""
    own = [i for i, (_, v) in enumerate(items) if v[0] == "file"]
    if not own:
        return D.rig_rows(items, site)
    out, rest, rigs = np.zeros((len(items), 12), np.float32), sorted(set(range(len(items))) - set(own)), {}
    if rest:
        out[rest] = D.rig_rows([items[i] for i in rest], site)
    for i in own:
        _, p, n = items[i][1]
        if p not in rigs:
            rigs[p] = np.load(p + ".npz")["rig"]
        out[i] = rigs[p][n]
    return out


def cmd_join(a):
    """The archives of simulated scenes as one more training set: OUT.npz and, in ``--cells``, its list of pictures (no numbers per patch: only an encoder that learns can read it, or ``feats`` makes them in a folder of its own).
    The records end 4 s after t0; what the scorer's two added frames (constant speed) say after that is taken out again: the car's own path and the road users later than 4 s count as not recorded.
    ``--real``: archives of recorded moments (``cam_...``, card H-HACT2-21). Their record goes on, so nothing is taken out, and a moment keeps its own name, so that one which is also a training scene is found."""
    names = sorted(os.path.basename(p)[:-5] for q in a.parts.split(",") for p in glob.glob(q + "/*.done"))
    pick = lambda s: set(filter(None, s.split(",")))
    if not pick(a.only) | pick(a.without) <= set(names) or pick(a.only) & pick(a.without):
        raise SystemExit(f"ZZREFUSE_join: not finished, or named twice: {sorted((pick(a.only) | pick(a.without)) - set(names))}")
    names = [n for n in names if n not in pick(a.without) and (not a.only or n in pick(a.only))]
    if not names:
        raise SystemExit("ZZREFUSE_join: no finished archive")
    if {n.startswith("cam_") for n in names} != {bool(a.real)}:
        raise SystemExit("ZZREFUSE_join: recorded moments (cam_...) are joined with --real and on their own, simulated scenes without it")
    called = (lambda n, t: t) if a.real else (lambda n, t: f"{n.split('_')[0]}-{t}")
    where, F, items = {n: q for q in a.parts.split(",") for n in names if os.path.exists(f"{q}/{n}.done")}, [], []
    for n in names:
        p = f"{where[n]}/{n}"
        with np.load(p + ".pack.npz") as z, np.load(p + ".pics.npz") as c:
            f = {k: z[k] for k in z.files if k != "frames_sha"}
            key = [(str(s), int(m)) for s, m in zip(c["scene"], c["moment"])]
        r = f["frames"]
        if not all(r[i, h] >= 0 and key[r[i, h]] == (f"sim:{t}", h - 1) for i, t in enumerate(f["token"].tolist()) for h in (0, 1)) or (r[:, 2:] >= 0).any():
            raise SystemExit(f"ZZREFUSE_join {n}: a scene and its pictures do not belong together")
        f["frames"] = np.where(r >= 0, r + len(items), -1)
        f["token"] = np.array([called(n, t) for t in f["token"].tolist()])     # a simulated scene carries the name of the real moment it starts from; so do the other rounds and our own training scene
        items += [((f"sim:{called(n, s[4:])}", m), ("file", p + ".pics", i)) for i, (s, m) in enumerate(key)]
        F.append(f)
    A = {k: np.concatenate([f[k] for f in F]) for k in F[0]}
    if a.real:
        ok = A["log_ok"][:, 8:].all(1)
        jump = np.linalg.norm(np.diff(A["log_xy"][:, 6:].astype(np.float64), n=2, axis=1), axis=-1).max(1)         # how much a step of 0.5 s differs from the one before: under a metre for a car, metres where a record was carried on by hand
        if not ok.any() or np.median(jump[ok]) > 1.0:
            raise SystemExit("ZZREFUSE_join: these records do not go on after 4 s")
    else:
        late = np.array(T_BOX) > 8
        A["log_ok"][:, 8:], A["box_t"][:, late], A["box_ok"][:, :, late] = False, False, False
    if a.limit:
        A = {k: v[: a.limit] for k, v in A.items()}
    drive = lambda log: "_".join(str(log).split("_")[:2])
    held = {drive(g) for s in a.keep_out.split(",") for g in np.load(s)["log"].tolist()}
    old = {str(t) for s in a.beside.split(",") for t in np.load(s)["token"].tolist()}
    if len(set(A["token"].tolist())) != len(A["token"]) or old & set(A["token"].tolist()) or len({k for k, _ in items}) != len(items):
        raise SystemExit("ZZREFUSE_join: a scene is there twice")
    if any(drive(g) in held for g in A["log"].tolist()):
        raise SystemExit("ZZREFUSE_join: a scene of a held-out drive")
    sha = hashlib.sha256(json.dumps([[*k] for k, _ in items]).encode()).hexdigest()
    os.makedirs(a.cells, exist_ok=True)
    rd = lambda f: os.path.join(os.path.dirname(a.like), f)
    json.dump({"items": [[list(k), list(v)] for k, v in items]}, open(os.path.join(a.cells, "frames.json"), "w", encoding="utf-8"))
    np.save(os.path.join(a.cells, "rig.npy"), rig_rows(items))
    np.savez(os.path.join(a.cells, "basis.npz"), **np.load(rd("basis.npz")))
    like = json.load(open(rd("state.json"), encoding="utf-8"))
    json.dump({"n": len(items), "sha": sha, **{k: like[k] for k in ("tap", "d", "patch_grid") if k in like}, "done": len(items), "only_pictures": True}, open(os.path.join(a.cells, "state.json"), "w", encoding="utf-8"))
    np.savez(a.out, **A, frames_sha=sha)
    print("ZZH2_JOIN", json.dumps({"archives": len(names), "record_to_s": 8 if a.real else 4, "scenes": len(A["token"]), "pictures": len(items), "held_out_drives": len(held), "best_plan": round(float(D.pdms(A["terms"]).max(1).mean()), 4)}))


def encoder(weights: str, tap: str):
    """DINOv3 ViT-L cut after block ``tap`` (the rest is thrown away, so its weights are not part of the model), or whole."""
    import torch
    m = D.dinov3_l(weights)
    if tap != "end":
        m.blocks = m.blocks[: int(tap)]
        m.norm = torch.nn.Identity()
    return m


def cmd_feats(a):
    import torch
    items, site = items_of(a)
    os.makedirs(a.out, exist_ok=True)
    n, sp, cp = len(items), os.path.join(a.out, "state.json"), os.path.join(a.out, "cells.npy")
    sha = hashlib.sha256(json.dumps([[*k] for k, _ in items]).encode()).hexdigest()
    new = {"n": n, "sha": sha, "tap": a.tap, "d": 96, "patch_grid": "26x64", "done": 0}
    if a.eyes:                                                              # the encoder as a finished run left it: its own corrections and directions
        import hact2_train as TR
        eyes, new["eyes"] = TR.eyes_of(a.eyes, "cuda")
    st = json.load(open(sp, encoding="utf-8")) if os.path.exists(sp) else new
    if {k: v for k, v in st.items() if k != "done"} != {k: v for k, v in new.items() if k != "done"}:
        raise SystemExit("ZZREFUSE_feats: another frame list or encoder is in this folder")
    json.dump({"keys": [[*k] for k, _ in items]}, open(os.path.join(a.out, "keys.json"), "w", encoding="utf-8"))
    bank_dir = site["bank"] if site else D.NTR + "frame_bank"
    np.save(os.path.join(a.out, "rig.npy"), rig_rows(items, site))
    m = encoder(a.weights, a.tap).cuda().to(torch.bfloat16)
    mean, std = torch.tensor(D.MEAN).view(1, 3, 1, 1).cuda(), torch.tensor(D.STD).view(1, 3, 1, 1).cuda()
    fwd = lambda im: m.forward_features(((im.permute(0, 3, 1, 2).cuda(non_blocking=True).float() / 255 - mean) / std).to(torch.bfloat16))[:, -26 * 64:].float()
    load = lambda idx: torch.utils.data.DataLoader(torch.utils.data.Subset(frames(items, bank_dir), idx), batch_size=16, num_workers=a.workers, prefetch_factor=4)
    bp = os.path.join(a.out, "basis.npz")
    with torch.inference_mode():
        if a.eyes:
            np.savez(bp, mu=eyes.mu.cpu().numpy(), v=eyes.out.detach().cpu().numpy(), sd=eyes.sd.cpu().numpy())
        elif a.basis:
            np.savez(bp, **np.load(a.basis))
        elif not st["done"]:                                                # the directions come from training frames only
            tr = {t for s in ("train", "x") for t in json.load(open(SETS[s] + f"tokens_{s}.json", encoding="utf-8"))["tokens"]}
            rows = [i for i, (_, (kind, tok, w)) in enumerate(items) if kind == "v2ep" and w == 0 and tok in tr]
            rows = sorted(np.random.default_rng(20261225).choice(rows, 600, replace=False).tolist())
            g, xs = torch.Generator().manual_seed(20261225), []
            for _, im, _ in load(rows):
                xs.append(fwd(im)[:, torch.randperm(26 * 64, generator=g)[:200].cuda()].flatten(0, 1))
            mu, v, sd, share = D.basis_of(torch.cat(xs), 96)
            np.savez(bp, mu=mu.cpu().numpy(), v=v.cpu().numpy(), sd=sd.cpu().numpy(), share=share, frames=np.array(rows))
            print(f"ZZH2_BASIS 96 directions of {len(rows)} training frames hold {share:.4f} of the variance", flush=True)
        q = np.load(bp)
        mu, v, sd = (torch.from_numpy(q[k]).cuda() for k in ("mu", "v", "sd"))
        arr = np.lib.format.open_memmap(cp, mode="r+" if st["done"] else "w+", dtype=np.float16, shape=(n, 26 * 64, 96))
        t0, c = time.time(), 0

        def bank(done):
            arr.flush()
            json.dump({**new, "done": done}, open(sp + ".tmp", "w", encoding="utf-8"))
            os.replace(sp + ".tmp", sp)
        for i, im, t in load(range(st["done"], n)):
            y = (TR.look(eyes, m, im) if a.eyes else D.reduced(fwd(im), mu, v, sd)).cpu().numpy()
            if not np.isfinite(y).all() or np.abs(y).max() > 6e4 or (t.numpy() == D.NO_FRAME).any():
                raise SystemExit("ZZREFUSE_feats: a value does not fit, or a frame does not exist")
            arr[int(i[0]):int(i[-1]) + 1] = y.astype(np.float16)
            c += len(i)
            if c % 1600 == 0:
                bank(int(i[-1]) + 1)
                print(f"ZZH2_FEATS {st['done'] + c}/{n} {(time.time() - t0) / c:.4f} s/frame", flush=True)
            if a.yield_file and os.path.exists(a.yield_file):
                bank(int(i[-1]) + 1)
                print("ZZH2_YIELD feats", flush=True)
                return 7
    bank(n)
    print(f"ZZH2_FEATS_DONE {n} frames wall_s={time.time() - t0:.0f}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ pack
def extras_of(folders: list) -> dict:
    """{t_us: [records]} of the tap's files: two cars can have a scene at the same microsecond (it happened once in 57,814). A record cut off by a stop of the writer ends its file."""
    out = {}
    for f in (p for d in folders for p in glob.glob(os.path.join(d, "*.pkl"))):
        with open(f, "rb") as h:
            while True:
                try:
                    r = pickle.load(h)
                except (EOFError, pickle.UnpicklingError):
                    break
                out.setdefault(int(r["t_us"]), []).append(r)
    return out


def extras_for(recs: list, t: np.ndarray) -> tuple:
    """(record, why not) of the scene whose plans have the scores ``t`` [149, 5]: the record with the same verdicts on collision, road and distance for every plan. Records of one scene made twice are one record."""
    if not recs:
        return None, "no extras"
    same = [x for x in recs if len(x["nc2"]) == len(t) and not (np.abs(x["nc2"] / 2 - t[:, 0]).max() > 1e-6 or ((x["t_dac"] < 255) != (t[:, 1] < 1)).any() or ((x["t_ttc"] < 255) != (t[:, 2] < 1)).any())]
    if not same:
        return None, "extras of other plans"
    if any(abs(float(x["prog_ref"]) - float(same[-1]["prog_ref"])) > 0.01 for x in same):
        return None, "extras of two scenes"
    return same[-1], ""


_L = {}


def boxes(log: str, tok: str, logs: str) -> dict:
    """Road users near the car from t0 to 6 s, in the frame of t0: x, y, heading, length, width. Nearest ``A_MAX`` first."""
    if log not in _L:
        _L.clear()
        fr = pickle.load(open(os.path.join(logs, log + ".pkl"), "rb"))
        _L[log] = (fr, D.log_table(log, logs), {f["token"]: i for i, f in enumerate(fr)})
    fr, tab, row = _L[log]
    i, tr, there = row[tok], {}, np.zeros(len(T_BOX), bool)
    for h, j in enumerate(T_BOX):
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
        near = (xy[:, 0] > -12) & (xy[:, 0] < 100) & (np.abs(xy[:, 1]) < 30)
        for q in np.flatnonzero(near):
            t = a["track_tokens"][q]
            r = tr.setdefault(t, [KIND.get(str(a["gt_names"][q]), 2), np.zeros((len(T_BOX), 5), np.float32), np.zeros(len(T_BOX), bool)])
            r[1][h], r[2][h] = (xy[q, 0], xy[q, 1], np.arctan2(np.sin(b[q, 6] + dy), np.cos(b[q, 6] + dy)), b[q, 3], b[q, 4]), True
    v = sorted(tr.values(), key=lambda r: np.hypot(*r[1][r[2]][:, :2].T).min())
    n = min(len(v), A_MAX)
    B, O, K = np.zeros((A_MAX, len(T_BOX), 5), np.float16), np.zeros((A_MAX, len(T_BOX)), bool), np.full(A_MAX, 2, np.int8)
    for q in range(n):
        K[q], B[q], O[q] = v[q][0], v[q][1], v[q][2]
    pose = np.zeros((len(STEPS), 3), np.float32)
    ok = np.zeros(len(STEPS), bool)
    for h, j in enumerate(STEPS):
        k = i + j
        if 0 <= k < len(fr) and abs((tab["t"][k] - tab["t"][i]) / 1e6 - 0.5 * j) <= 0.06:
            d = tab["yaw"][k] - tab["yaw"][i]
            pose[h], ok[h] = [*D.se2_rel(tab["xy"][i], tab["yaw"][i], tab["xy"][k]), np.arctan2(np.sin(d), np.cos(d))], True
    return dict(box=B, box_t=there, box_ok=O, kind=K, box_cut=np.int16(len(v) - n), pose=pose, pose_ok=ok, city=tab["city"])


def _init2(probe, taniteval, docs, logs, extras):
    D._init(probe, taniteval, docs, logs)
    _L["__x"] = None
    D._W["x"] = extras_of(extras)
    _L.clear()


def spline(src=(0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0), n: int = 12, dt: float = 0.5) -> np.ndarray:
    """``hact.resample_matrix`` in numpy: the pack runs beside another tree's ``tanitad`` package, where that module does not exist (``test_hact2`` holds both together)."""
    t = np.array((0.0,) + tuple(src))
    m, h, y = len(t), np.diff(t), np.eye(len(t))
    a, r = np.eye(m), np.zeros((m, m))
    for i in range(1, m - 1):
        a[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        r[i] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    m2, q = np.linalg.solve(a, r), np.arange(1, n + 1) * dt
    j = np.clip(np.searchsorted(t, q, side="left") - 1, 0, m - 2)
    A, B, H = (t[j + 1] - q)[:, None], (q - t[j])[:, None], h[j][:, None]
    return ((A ** 3 / (6 * H) - A * H / 6) * m2[j] + (B ** 3 / (6 * H) - B * H / 6) * m2[j + 1] + A / H * y[j] + B / H * y[j + 1])[:, 1:]


def off_command(RF, fan: np.ndarray, cmd: int) -> np.ndarray:
    """[149] 1 = the plan's own shape is not the commanded turn (``r10rl_families.plan_classes``, the rule the four-family reader uses). Only for a left or right command."""
    if cmd not in (RF.LEFT, RF.RIGHT):
        return np.zeros(len(fan), np.uint8)
    return (RF.plan_classes((spline() @ fan.astype(np.float64))[:, :8]) != cmd).astype(np.uint8)


def _two(job):
    tok, log, path, fan, terms, one = job
    import torch
    torch.set_num_threads(1)
    r = D._one((tok, log, path)) if one else {}
    x, why = extras_for(D._W["x"].get(int(r["t_us"]) if one else int(fan[1])), terms)
    f = fan if one else fan[0]
    cmd = int(r["cmd"]) if one else int(fan[2])
    r = {k: v for k, v in r.items() if not k.startswith("lead_") or k in ("lead_ok", "lead_length")} if one else {}
    if x is None:
        return {"token": tok, "why": why}
    r.update(boxes(log, tok, D._W["logs"]), token=tok, off_cmd=off_command(D._W["RF"], f, cmd), ddc=(x["ddc2"] / 2).astype(np.float32),
             t_fail=np.stack([x["t_dac"], x["t_nc"], x["t_ttc"], np.where(x["ddc2"] < 2, x["t_onc"], 255)], -1).astype(np.uint8), prog=x["prog"], ref=np.float32(x["prog_ref"] * x["mult_ref"]),
             ref_xyhv=x["ref"].astype(np.float32), line=np.zeros((25, 2), np.float32) if isinstance(x["line"], str) else x["line"])
    return r


def cmd_pack(a):
    import multiprocessing as mp
    t0, s = time.time(), a.set
    base = D.token_set(s)
    site = D.site_of(a.site) if a.site else None
    logs = site["logs"] if site else D.NTR + "navsim_logs/trainval"
    old = os.path.join(a.work, f"pack_{s}.npz")
    sys.path.insert(0, a.probe_dir)
    if os.path.exists(old):                                                  # a set of the first version: its pack is taken over unchanged
        z = np.load(old)
        F = {k: z[k] for k in z.files if not k.startswith("lead_") or k in ("lead_ok", "lead_length")}
        F.pop("frames")
        jobs = [(str(F["token"][i]), str(F["log"][i]), None, (F["fan"][i], int(F["t_us"][i]), int(F["cmd"][i])), F["terms"][i], False) for i in range(len(F["token"]))]
        doc = []
    else:
        F, lost = D.read_fans(a.work, s)
        import r10rl_probe as P
        mc = P.index_metric_cache(a.metric_cache, set(F["token"].tolist()))
        jobs = [(str(t), str(l), mc[str(t)][1], F["fan"][i], F["terms"][i], True) for i, (t, l) in enumerate(zip(F["token"], F["log"]))]
        doc = [site["inputs"] if site else D.NT + "inputs/a1_inputs.json.gz"]
    order = sorted(range(len(jobs)), key=lambda i: jobs[i][1])
    if a.limit:
        order = order[: a.limit]
    with mp.get_context("fork").Pool(a.workers, _init2, (a.probe_dir, a.taniteval, doc, logs, a.extras.split(","))) as pool:
        rows = {r["token"]: r for r in pool.imap_unordered(_two, (jobs[i] for i in order), chunksize=16)}
    bad = {}
    for r in rows.values():
        if "why" in r:
            bad[r["why"]] = bad.get(r["why"], 0) + 1
    if bad and not a.allow_missing:
        raise SystemExit(f"ZZREFUSE_pack2 {s}: {bad}")
    keep = np.array([i for i in range(len(jobs)) if jobs[i][0] in rows and "why" not in rows[jobs[i][0]]])
    F = {k: v[keep] for k, v in F.items()}
    G = {k: np.stack([rows[str(t)][k] for t in F["token"]]) for k in next(r for r in rows.values() if "why" not in r) if k not in ("token", "log")}
    keys = {(k[0], k[1]): i for i, k in enumerate(json.load(open(os.path.join(a.frames, "keys.json" if a.own_frames else "frames.json"), encoding="utf-8"))["keys" if a.own_frames else "items"])} if a.own_frames else \
        {(k[0], k[1]): i for i, (k, _) in enumerate(json.load(open(os.path.join(a.frames, "frames.json"), encoding="utf-8"))["items"])}
    ix = None if a.own_frames else D.token_index()
    fr = np.full((len(F["token"]), len(STEPS)), -1, np.int64)
    for i, t in enumerate(F["token"].tolist()):
        for h, j in enumerate(STEPS):
            if a.own_frames:
                fr[i, h] = keys.get((f"{base}:{t}", j), -1)
            elif G["pose_ok"][i, h]:
                fr[i, h] = keys.get((ix[t]["log"], ix[t]["pos"] + j), -1)
    if (fr[:, 1] < 0).any():
        raise SystemExit("ZZREFUSE_pack2: a scene has no present frame")
    names = [k for k, _ in sorted(keys.items(), key=lambda q: q[1])]
    np.savez(a.out, **F, **G, frames=fr, frames_sha=hashlib.sha256(json.dumps([[*k] for k in names]).encode()).hexdigest())     # which frame list the rows count in: the cell file carries the same
    ok = G["box_ok"]
    rec = {"set": s, "scenes": len(keep), "logs": len(set(F["log"].tolist())), "left_out": bad, "frames_there": (fr >= 0).mean(0).round(3).tolist(), "road_users_now": float(ok[:, :, 0].sum(1).mean()),
           "scenes_with_users_cut": float((G["box_cut"] > 0).mean()), "cities": {str(c): int(n) for c, n in zip(*np.unique(G["city"], return_counts=True))}, "ref_m": [float(q) for q in np.percentile(G["ref"], [5, 50, 95])],
           "ddc_mean": float(G["ddc"].mean()), "off_cmd_mean": float(G["off_cmd"].mean()), "wall_s": round(time.time() - t0)}
    json.dump(rec, open(a.out.replace(".npz", ".json"), "w", encoding="utf-8"), indent=1)
    print("ZZH2_PACK", json.dumps(rec))
    return 0


def _places(job) -> list:
    """For scenes of one log: where the car stood at :data:`OLDER`, by the recording, in the frame of t0; None = the recording does not reach back that far."""
    log, toks, logs = job
    row, tab, out = {f["token"]: i for i, f in enumerate(pickle.load(open(os.path.join(logs, log + ".pkl"), "rb")))}, D.log_table(log, logs), []
    for t in toks:
        i, p = row[t], []
        for j in OLDER:
            k = i + j
            if k < 0 or abs((tab["t"][k] - tab["t"][i]) / 1e6 - 0.5 * j) > 0.06:
                p.append(None)
                continue
            d = tab["yaw"][k] - tab["yaw"][i]
            p.append([*D.se2_rel(tab["xy"][i], tab["yaw"][i], tab["xy"][k]), float(np.arctan2(np.sin(d), np.cos(d)))])
        out.append(p)
    return out


def cmd_older(a):
    """A pack with two more columns: the rows of the pictures 1.0 and 1.5 s before t0 (``older``, -1 = not stored) and where the car stood then (``older_pose``). ``--into``: the cell folder the new pack counts in,
    when it is another one than the old pack's (``--frames``)."""
    import multiprocessing as mp
    rd = lambda d, f: json.load(open(os.path.join(d, f), encoding="utf-8"))
    z, into = dict(np.load(a.pack)), a.into or a.frames
    if str(z["frames_sha"]) != rd(a.frames, "state.json")["sha"] or "older" in z:
        raise SystemExit("ZZREFUSE_older: the pack counts in another folder, or has them already")
    was = [(k[0], k[1]) for k in rd(a.frames, "keys.json")["keys"]]
    now = {(k[0], k[1]): i for i, k in enumerate(rd(into, "keys.json")["keys"])}
    f = z["frames"]
    z["frames"] = np.array([[now[was[q]] if q >= 0 else -1 for q in r] for r in f.tolist()], np.int64).reshape(f.shape)
    logs = {}
    for i, g in enumerate(z["log"].tolist()):
        logs.setdefault(g, []).append(i)
    order = sorted(logs)
    old, pose = np.full((len(f), len(OLDER)), -1, np.int64), np.zeros((len(f), len(OLDER), 3), np.float32)
    with mp.get_context("fork" if os.name != "nt" else "spawn").Pool(a.workers) if a.workers else contextlib.nullcontext() as pool:
        for g, ps in zip(order, (pool.imap if pool else map)(_places, [(g, [str(z["token"][i]) for i in logs[g]], a.logs) for g in order])):
            for i, p in zip(logs[g], ps):
                n, at = was[f[i, 1]]
                for h, j in enumerate(OLDER):
                    if p[h] is not None:
                        pose[i, h], old[i, h] = p[h], now.get((n, at + j), -1)
    np.savez(a.out, **{**z, "older": old, "older_pose": pose, "frames_sha": rd(into, "state.json")["sha"]})
    print("ZZH2_OLDER", json.dumps({"out": a.out, "scenes": len(f), "there": (old >= 0).mean(0).round(4).tolist()}))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("frames")
    p.add_argument("--out", required=True)
    p.add_argument("--sets", required=True)
    p = sp.add_parser("feats")
    for f in ("out", "weights", "tap"):
        p.add_argument("--" + f, required=True)
    for f in ("basis", "site", "work", "yield-file"):
        p.add_argument("--" + f, default="")
    p.add_argument("--r1", action="store_true")
    p.add_argument("--eyes", default="", help="final.pt of a run whose encoder learned: the pictures are looked at with its corrections, and only that run can read the result")
    p.add_argument("--back", type=int, default=2, choices=(2, 4), help="pictures per scene of a set that keeps its own (R1, navtest): the last two, or all four")
    p.add_argument("--workers", type=int, default=6)
    p = sp.add_parser("pack")
    for f in ("set", "work", "frames", "extras", "out", "probe-dir", "taniteval", "metric-cache"):
        p.add_argument("--" + f, required=True)
    p.add_argument("--site", default="")
    p.add_argument("--own-frames", action="store_true", help="the frames belong to their scene (R1, navtest)")
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("older")
    for f in ("pack", "frames", "out"):
        p.add_argument("--" + f, required=True)
    p.add_argument("--into", default="")
    p.add_argument("--logs", default=D.NTR + "navsim_logs/trainval")
    p.add_argument("--workers", type=int, default=5)
    p = sp.add_parser("join")
    for f, h in (("parts", "folders of finished archives"), ("out", "the pack"), ("cells", "the folder of its list of pictures"), ("like", "a cell file of the other sets"), ("keep-out", "packs whose drives must not be in it"), ("beside", "packs it is used with")):
        p.add_argument("--" + f, required=True, help=h)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--only", default="", help="these archives alone")
    p.add_argument("--without", default="", help="archives held back")
    p.add_argument("--real", action="store_true", help="archives of recorded moments: the record after 4 s stays")
    a = ap.parse_args(argv)
    return {"join": cmd_join, "older": cmd_older, "frames": cmd_frames, "feats": cmd_feats, "pack": cmd_pack}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
