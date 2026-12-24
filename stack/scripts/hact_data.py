#!/usr/bin/env python3
"""HAct data, steps 0, 2 and 3 (Thor): which scenes, the image features, and one packed file per set.

    hact_data.py split   --out DIR                                      the card's draw (PREREG_HACT sec. 3): train / R2 = whole logs at random (seed 0), R1 = the held-out sample
    hact_data.py feats   --work DIR --weights DINOV3_DIR --grid 4x10 --out DIR [--limit N]    DINOv3-L tokens, averaged to the named cells, one row per camera frame (GPU, resumable)
                         [--patches 96]    in the same pass: every one of the 26 x 64 patches in 96 numbers (pfeats.npy, basis.npz) and the camera of every frame (rig.npy)
    hact_data.py pack    --work DIR --set train|r2|r1s0|r1s1            plans, key, true scores, driven path, ego, nav, lead track, frame rows -> pack_<set>.npz (CPU)
    hact_data.py check   --work DIR --dump DIR --set r1s0               plans and scores against the banked stage-2 dump of the same planner

Frames: a scene's future frames ARE the present frames of later scenes of the same log (2 Hz). A frame that does not exist is row -1 and never enters a loss.
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import hashlib
import json
import os
import pickle
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NT = "/home/nvidia/r8ns/nt/"
NTR = "/home/nvidia/r8ns/navtrain/"
D_IN, N_FUT = 1024, 16                                     # token width, future steps at 0.5 s (8 s)
NO_FRAME = -2
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # the DINOv3 LVD-1689M normalisation (its preprocessor_config.json)


def v2ep(tok):
    return NT + f"v2ep_a1/navtrain-{tok}.v2ep.pt"


def token_index():
    return json.load(gzip.open(NT + "TOKEN_INDEX_A1.json.gz"))["index"]


def sample_tokens():
    s = json.load(open(NTR + "NAVTRAIN_SAMPLE_TOKENS.json", encoding="utf-8"))
    return sorted(s["tokens"] if isinstance(s, dict) else s)


# ------------------------------------------------------------------------------------------------ split
def draw(ix: dict, heldout: set, n_train: int = 25000, n_r2: int = 8000):
    """Whole logs, shuffled with seed 0, until each set has its scenes. -> (train logs, R2 logs, {log: [tokens]})"""
    bl = collections.defaultdict(list)
    for t, r in ix.items():
        bl[r["log"]].append(t)
    rest = sorted(l for l in bl if l not in heldout)
    random.Random(0).shuffle(rest)
    n = k = 0
    while n < n_train:
        n += len(bl[rest[k]])
        k += 1
    tr, r2, m = rest[:k], [], 0
    for l in rest[k:]:
        if m >= n_r2:
            break
        r2.append(l)
        m += len(bl[l])
    return tr, r2, bl


def cmd_split(a):
    ix = token_index()
    h = json.load(open(NT + "launch_tree/stack/tanitad/configs/refcv8_nt/nt_heldout.json", encoding="utf-8"))
    tr, r2, bl = draw(ix, set(h["heldout_logs"]))
    r1 = sample_tokens()
    out = {"train": sorted(t for l in tr for t in bl[l]), "r2": sorted(t for l in r2 for t in bl[l]), "r1": r1}
    cnt = {"train": (len(out["train"]), len(tr)), "r2": (len(out["r2"]), len(r2)), "r1": (len(r1), None)}
    if cnt["train"] != (25236, 305) or cnt["r2"] != (8039, 90) or len(r1) != 2089:
        raise SystemExit(f"ZZREFUSE_split {cnt}: not the card's draw")
    bank = json.load(open(NTR + "frame_bank/index.json", encoding="utf-8"))["tokens"]
    r1l = {bank[t]["log_name"] for t in r1}
    if set(tr) & set(r2) or r1l & (set(tr) | set(r2)):
        raise SystemExit("ZZREFUSE_split: sets share a log")
    miss = {k: [t for t in out[k] if not os.path.exists(v2ep(t))] for k in ("train", "r2")}
    os.makedirs(a.out, exist_ok=True)
    for k, v in out.items():
        have = [t for t in v if t not in set(miss.get(k, []))]
        json.dump({"tokens": have}, open(os.path.join(a.out, f"tokens_{k}.json"), "w", encoding="utf-8"))
    drive = lambda l: "_".join(l.split("_")[:2])
    rec = {"counts": {**cnt, "r1": (len(r1), len(r1l))}, "no_frame_file": {k: len(v) for k, v in miss.items()}, "logs": {"train": sorted(tr), "r2": sorted(r2), "r1": sorted(r1l)},
           "recordings": {"train": len({drive(l) for l in tr}), "r2": len({drive(l) for l in r2}), "r1": len({drive(l) for l in r1l}),
                          "r2_logs_whose_recording_is_also_in_train": sum(drive(l) in {drive(x) for x in tr} for l in r2),
                          "r1_logs_whose_recording_is_also_in_train": sum(drive(l) in {drive(x) for x in tr} for l in r1l)}}
    json.dump(rec, open(os.path.join(a.out, "SPLIT.json"), "w", encoding="utf-8"), indent=1)
    print("ZZHACT_SPLIT", json.dumps({k: rec[k] for k in ("counts", "no_frame_file", "recordings")}))


# ------------------------------------------------------------------------------------------------ frames
def frame_list(work: str) -> list:
    """Every camera frame the three sets need, as keys 'log|pos' -> (source, token, which). A1 files hold the frame at t0 and, 0.5 s later, one more."""
    ix = token_index()
    need, src = {}, {}
    want = [t for s in ("train", "r2") for t in json.load(open(os.path.join(work, f"tokens_{s}.json"), encoding="utf-8"))["tokens"]]
    for t in want:
        r = ix[t]
        src[(r["log"], r["pos"])] = ("v2ep", t, 0)
    for t in want:
        r = ix[t]
        k = (r["log"], r["pos"] + 1)
        if k not in src and r["next_token"]:
            src[k] = ("v2ep", t, 1)
    for t in json.load(open(os.path.join(work, "tokens_r1.json"), encoding="utf-8"))["tokens"]:
        for j in (2, 3):                                                   # the bank's rows are t0 - 1.5, - 1.0, - 0.5, t0
            src[("r1:" + t, j - 3)] = ("bank", t, j)
    return sorted((k, v) for k, v in src.items())


class Frames:
    """A torch dataset over ``frame_list``: decoded uint8 [H, W, 3] plus the frame's time stamp (microseconds; -1 = not carried by the file)."""

    def __init__(self, items):
        self.items = items
        self.bank = json.load(open(NTR + "frame_bank/index.json", encoding="utf-8"))["tokens"]
        self.arr = {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import torch
        (_, _), (kind, tok, w) = self.items[i]
        if kind == "bank":
            r = self.bank[tok]
            if r["file"] not in self.arr:
                self.arr[r["file"]] = np.load(NTR + "frame_bank/" + r["file"], mmap_mode="r")
            return i, torch.from_numpy(np.array(self.arr[r["file"]][r["rows"][w]])), -1
        from torchvision.io import decode_png
        d = torch.load(v2ep(tok), map_location="cpu", weights_only=True)
        if w >= len(d["jpeg_len"]):                                        # the file has no later frame (end of a log): an all-zero row, stamped NO_FRAME
            return i, torch.zeros(416, 1024, 3, dtype=torch.uint8), NO_FRAME
        n0, n1 = int(d["jpeg_len"][0]), int(d["jpeg_len"][w])
        buf = d["jpeg_buf"][:n0] if w == 0 else d["jpeg_buf"][n0:n0 + n1]
        return i, decode_png(buf.contiguous()).permute(1, 2, 0), int(d["nt"]["t0_timestamp_us"]) if w == 0 else -1


def dinov3_l(weights: str):
    """timm's ViT-L/16 DINOv3 filled from the published transformers checkpoint. Every tensor of both sides must be used."""
    import timm
    import torch
    from safetensors.torch import load_file
    m = timm.create_model("vit_large_patch16_dinov3", pretrained=False, dynamic_img_size=True, num_classes=0)
    sd, new, used = load_file(os.path.join(weights, "model.safetensors")), {}, set()

    def take(k):
        used.add(k)
        return sd[k]
    tgt = m.state_dict()
    new["cls_token"], new["reg_token"] = take("embeddings.cls_token"), take("embeddings.register_tokens")
    new["patch_embed.proj.weight"], new["patch_embed.proj.bias"] = take("embeddings.patch_embeddings.weight"), take("embeddings.patch_embeddings.bias")
    new["norm.weight"], new["norm.bias"] = take("norm.weight"), take("norm.bias")
    for i in range(24):
        s, t = f"layer.{i}.", f"blocks.{i}."
        for q in ("weight", "bias"):
            new[t + f"norm1.{q}"], new[t + f"norm2.{q}"] = take(s + f"norm1.{q}"), take(s + f"norm2.{q}")
            new[t + f"mlp.fc1.{q}"], new[t + f"mlp.fc2.{q}"] = take(s + f"mlp.up_proj.{q}"), take(s + f"mlp.down_proj.{q}")
            new[t + f"attn.proj.{q}"] = take(s + f"attention.o_proj.{q}")
        new[t + "attn.qkv.weight"] = torch.cat([take(s + f"attention.{c}_proj.weight") for c in "qkv"])
        b = {c: sd.get(s + f"attention.{c}_proj.bias") for c in "qkv"}
        used.update(s + f"attention.{c}_proj.bias" for c in "qkv" if b[c] is not None)
        if t + "attn.q_bias" in tgt:                                       # timm keeps q and v bias apart and has no key bias (DINOv3 masks it to zero)
            new[t + "attn.q_bias"], new[t + "attn.v_bias"] = b["q"], b["v"]
        elif t + "attn.qkv.bias" in tgt:
            new[t + "attn.qkv.bias"] = torch.cat([b["q"], b["k"] if b["k"] is not None else torch.zeros_like(b["q"]), b["v"]])
        new[t + "gamma_1"], new[t + "gamma_2"] = take(s + "layer_scale1.lambda1"), take(s + "layer_scale2.lambda1")
    left = sorted(set(sd) - used - {"embeddings.mask_token"})
    r = m.load_state_dict(new, strict=False)
    miss = [k for k in r.missing_keys if not k.endswith("k_bias")]
    if left or miss or r.unexpected_keys:
        raise SystemExit(f"ZZREFUSE_dinov3 unused {left[:5]} missing {miss[:5]} unexpected {r.unexpected_keys[:5]}")
    return m.eval()


def grid_of(name: str) -> tuple:
    """'4x10' -> (4, 10): rows, columns of the cells a frame is averaged to."""
    r, c = (int(v) for v in name.split("x"))
    return r, c


def cells_of(y, grid, src=(26, 64)):
    """[B, src rows * src cols, d] averaged to ``grid`` cells, row by row."""
    import torch.nn.functional as F
    return F.adaptive_avg_pool2d(y.transpose(1, 2).reshape(len(y), -1, *src), grid).flatten(2).transpose(1, 2)


def pooled(m, x, grid):
    """[B, 3, H, W] normalised -> [B, rows * cols, 1024]: the patch tokens on their H/16 x W/16 grid, averaged to ``grid`` cells, row by row."""
    y = m.forward_features(x)
    h, w = x.shape[-2] // 16, x.shape[-1] // 16
    y = y[:, y.shape[1] - h * w:].float()
    return y if grid == (h, w) else cells_of(y, grid, (h, w))


PATCH_GRID = (26, 64)                                      # DINOv3's own patches of a 416 x 1024 frame


def rig_rows(items: list) -> np.ndarray:
    """[n, 12]: the camera of every frame: rotation camera -> vehicle (9 numbers, row by row) and position in the vehicle (3), from the planner's own rig records."""
    rigs = json.load(open(NT + "RIGS_A1.json", encoding="utf-8"))
    key = {}
    for line in open(NT + "MANIFEST_A1.jsonl", encoding="utf-8"):
        r = json.loads(line)
        key[r["token"]] = r["rig_key"]
    bank = json.load(open(NTR + "frame_bank/index.json", encoding="utf-8"))["tokens"]
    out = np.zeros((len(items), 12), np.float32)
    for i, (_, (kind, tok, _)) in enumerate(items):
        r = rigs[bank[tok]["rig_key"] if kind == "bank" else key[tok]]
        out[i] = [*np.ravel(r["virtual_R_cam_to_lidar"]), *r["f0_sensor2lidar_translation"]]
    return out


def basis_of(x, k: int):
    """The ``k`` main directions of the patches ``x`` [n, d]: mean, directions [d, k], spread along each, share of the variance they hold."""
    import torch
    mu = x.mean(0)
    ev, v = torch.linalg.eigh(((x - mu).T @ (x - mu) / len(x)).double())
    ev, v = ev.flip(0), v.flip(1)
    v = v * torch.where(v.gather(0, v.abs().argmax(0, keepdim=True)) < 0, -1.0, 1.0)              # a direction and its mirror are the same: the largest entry is made positive
    return mu, v[:, :k].float(), ev[:k].sqrt().float(), float(ev[:k].sum() / ev.sum())


def reduced(y, mu, v, sd):
    return ((y - mu) @ v) / sd


def cmd_feats(a):
    import torch
    items = frame_list(a.work)
    if a.limit:
        items = items[:: max(len(items) // a.limit, 1)][:a.limit]
    os.makedirs(a.out, exist_ok=True)
    grid = grid_of(a.grid)
    n, fp, sp = len(items), os.path.join(a.out, "feats.npy"), os.path.join(a.out, "feats_state.json")
    keys = [[k[0], k[1]] for k, _ in items]
    sha = hashlib.sha256(json.dumps(keys).encode()).hexdigest()
    new = {"n": n, "sha": sha, "grid": a.grid, "done": 0, **({"patches": a.patches, "patch_grid": "%dx%d" % PATCH_GRID} if a.patches else {})}
    st = json.load(open(sp, encoding="utf-8")) if os.path.exists(sp) else new
    if {k: v for k, v in st.items() if k != "done"} != {k: v for k, v in new.items() if k != "done"}:
        raise SystemExit("ZZREFUSE_feats: another frame list or grid is in this folder")
    arr = np.lib.format.open_memmap(fp, mode="r+" if st["done"] else "w+", dtype=np.float16, shape=(n, grid[0] * grid[1], D_IN))
    tp = os.path.join(a.out, "feats_ts.npy")
    ts = np.load(tp) if st["done"] else np.full(n, -1, np.int64)
    json.dump({"keys": keys}, open(os.path.join(a.out, "feats_keys.json"), "w", encoding="utf-8"))
    m = dinov3_l(a.weights).cuda().to(torch.bfloat16)
    mean, std = torch.tensor(MEAN).view(1, 3, 1, 1).cuda(), torch.tensor(STD).view(1, 3, 1, 1).cuda()
    if a.patches:
        pp, bp = os.path.join(a.out, "pfeats.npy"), os.path.join(a.out, "basis.npz")
        par = np.lib.format.open_memmap(pp, mode="r+" if st["done"] else "w+", dtype=np.float16, shape=(n, PATCH_GRID[0] * PATCH_GRID[1], a.patches))
        np.save(os.path.join(a.out, "rig.npy"), rig_rows(items))
        if not st["done"]:                                                  # the directions come from training frames only: 400 frames, 200 patches of each
            tr = set(json.load(open(os.path.join(a.work, "tokens_train.json"), encoding="utf-8"))["tokens"])
            rows = [i for i, (_, (kind, tok, w)) in enumerate(items) if kind == "v2ep" and w == 0 and tok in tr]
            rows = sorted(np.random.default_rng(20261224).choice(rows, min(400, len(rows)), replace=False).tolist())
            g, xs = torch.Generator().manual_seed(20261224), []
            with torch.inference_mode():
                for _, im, _ in torch.utils.data.DataLoader(torch.utils.data.Subset(Frames(items), rows), batch_size=a.batch, num_workers=a.workers):
                    y = pooled(m, ((im.permute(0, 3, 1, 2).cuda().float() / 255 - mean) / std).to(torch.bfloat16), PATCH_GRID)
                    xs.append(torch.stack([q[torch.randperm(q.shape[0], generator=g)[:200].cuda()] for q in y]).flatten(0, 1))
                mu, v, sd, share = basis_of(torch.cat(xs), a.patches)
            np.savez(bp, mu=mu.cpu().numpy(), v=v.cpu().numpy(), sd=sd.cpu().numpy(), share=share, frames=np.array(rows))
            print(f"ZZHACT_BASIS {a.patches} directions of {len(rows)} training frames hold {share:.4f} of the variance", flush=True)
        q = np.load(bp)
        mu, v, sd = (torch.from_numpy(q[k]).cuda() for k in ("mu", "v", "sd"))
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(Frames(items), range(st["done"], n)), batch_size=a.batch, num_workers=a.workers, prefetch_factor=4)
    t0, c = time.time(), 0

    def bank(done):
        arr.flush()
        if a.patches:
            par.flush()
        np.save(tp, ts)
        json.dump({**new, "done": done}, open(sp + ".tmp", "w", encoding="utf-8"))
        os.replace(sp + ".tmp", sp)
    with torch.inference_mode():
        for i, im, t in dl:
            x = ((im.permute(0, 3, 1, 2).cuda(non_blocking=True).float() / 255 - mean) / std).to(torch.bfloat16)
            full = pooled(m, x, PATCH_GRID)
            y = cells_of(full, grid).cpu().numpy()
            if not np.isfinite(y).all() or np.abs(y).max() > 6e4:
                raise SystemExit("ZZREFUSE_feats: a value does not fit half precision")
            arr[int(i[0]):int(i[-1]) + 1] = y.astype(np.float16)
            if a.patches:
                y = reduced(full, mu, v, sd).cpu().numpy()
                if not np.isfinite(y).all() or np.abs(y).max() > 6e4:
                    raise SystemExit("ZZREFUSE_feats: a patch value does not fit half precision")
                par[int(i[0]):int(i[-1]) + 1] = y.astype(np.float16)
            ts[i.numpy()] = t.numpy()
            c += len(i)
            if c % (a.batch * 40) == 0:
                bank(int(i[-1]) + 1)
                print(f"ZZHACT_FEATS {st['done'] + c}/{n} {(time.time() - t0) / c:.4f} s/frame", flush=True)
            if a.yield_file and os.path.exists(a.yield_file):
                bank(int(i[-1]) + 1)
                print("ZZHACT_YIELD feats", flush=True)
                return 7
    bank(n)
    print(f"ZZHACT_FEATS_DONE {n} frames ({int((ts == NO_FRAME).sum())} do not exist) wall_s={time.time() - t0:.0f}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ pack
def se2_rel(p0, yaw0, xy):
    d = np.asarray(xy, np.float64) - p0
    c, s = np.cos(yaw0), np.sin(yaw0)
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)


def log_table(log: str) -> dict:
    """One OpenScene log at 2 Hz: token -> row, ego position and yaw (rear axle, global), time stamps."""
    p = NTR + f"navsim_logs/trainval/{log}.pkl"
    fr = pickle.load(open(p, "rb"))
    q = np.array([f["ego2global_rotation"] for f in fr], np.float64)
    yaw = np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    return {"row": {f["token"]: i for i, f in enumerate(fr)}, "xy": np.array([f["ego2global_translation"][:2] for f in fr], np.float64), "yaw": yaw,
            "t": np.array([f["timestamp"] for f in fr], np.int64)}


def driven(tab: dict, tok: str, n: int = N_FUT, tol: float = 0.06):
    """The driven path at 0.5 .. n/2 s in the frame of t0 -> xy [n, 2], yaw [n], ok [n]. A step whose time stamp is off by more than ``tol`` ends the path."""
    i, m = tab["row"][tok], len(tab["t"])
    xy, yw, ok = np.zeros((n, 2), np.float32), np.zeros(n, np.float32), np.zeros(n, bool)
    for j in range(1, n + 1):
        if i + j >= m or abs((tab["t"][i + j] - tab["t"][i]) / 1e6 - 0.5 * j) > tol:
            break
        xy[j - 1] = se2_rel(tab["xy"][i], tab["yaw"][i], tab["xy"][i + j])
        d = tab["yaw"][i + j] - tab["yaw"][i]
        yw[j - 1], ok[j - 1] = np.arctan2(np.sin(d), np.cos(d)), True
    return xy, yw, ok


def lead_track(RF, path: str, human: np.ndarray):
    """The lead vehicle of the DRIVEN path (``r10rl_families.select_lead``: in its corridor at t0 within 40 m, else the first to enter within 4 s) at 0, 1 .. 5 s in the frame of
    t0. -> xy [7, 2], ok [7], length, and the tracks the four-family reader needs."""
    tr = RF.scene_tracks_ego(RF.load_scene(path))
    xy, ok, ln = np.zeros((7, 2), np.float32), np.zeros(7, bool), np.float32(np.nan)
    comp = RF.compact_tracks(tr)
    if np.isfinite(human).all() and len(tr["ids"]):
        sel = RF.select_lead(human[:, :2], tr)
        if sel["idx"] is not None:
            c = np.asarray(tr["centers"])[sel["idx"]]
            for j in range(6):
                if 10 * j < len(c) and np.isfinite(c[10 * j]).all():
                    xy[j], ok[j] = c[10 * j], True
            ln = np.float32(tr["lens"][sel["idx"]])
    return xy, ok, ln, comp


_W = {}


def _init(probe, taniteval, docs):
    sys.path[:0] = [os.path.dirname(probe), probe, taniteval]
    from tanitad.eval import r10rl_families as RF
    RF._taniteval_path(taniteval)
    _W["RF"], _W["tab"], _W["doc"] = RF, {}, {}
    for d in docs:
        _W["doc"].update(json.load(gzip.open(d, "rt", encoding="utf-8"))["tokens"])


def _one(job):
    tok, log, path = job
    RF, doc = _W["RF"], _W["doc"][tok]
    if log not in _W["tab"]:
        _W["tab"] = {log: log_table(log)}
    tab = _W["tab"][log]
    xy, yw, ok = driven(tab, tok)
    st = doc["ego_statuses"]
    e = st[-1]
    human = np.asarray(doc["human_future_poses"], np.float64)
    v0, a0 = float(np.hypot(*e["ego_velocity"][:2])), float(e["ego_acceleration"][0])
    dy = st[-1]["ego_pose"][2] - st[-2]["ego_pose"][2]
    dt = (doc["timestamps_us"][-1] - doc["timestamps_us"][-2]) / 1e6
    yr = float(np.arctan2(np.sin(dy), np.cos(dy)) / dt)
    cmd = RF.parse_command(e["driving_command"])
    lxy, lok, ln, comp = lead_track(RF, path, human)
    return dict(token=tok, log=log, row=tab["row"][tok], t_us=int(tab["t"][tab["row"][tok]]), log_xy=xy, log_yaw=yw, log_ok=ok, human=human.astype(np.float32), v0=np.float32(v0),
                a0=np.float32(a0), yr=np.float32(yr), cmd=np.int8(cmd), lead=lxy, lead_ok=lok, lead_length=ln, **comp)


def read_fans(work: str, name: str) -> tuple[dict, int]:
    """Plans, keys and scores of one set, sorted by token, from the shard folders ``fan_sh/<set>.<i>`` of the build. Every wanted scene must be there once, or be named as
    without a metric cache; all shards must come from one checkpoint, one configuration and one inference seed."""
    dirs = sorted(d for d in glob.glob(os.path.join(work, "fan_sh", name + ".*")) if os.path.isdir(d))
    metas = [json.load(open(p, encoding="utf-8")) for d in dirs for p in glob.glob(os.path.join(d, "meta_*.json"))]
    same = {json.dumps({k: m.get(k) for k in ("schema", "arm", "ckpt", "ckpt_bytes", "config")}, sort_keys=True) for m in metas}
    if not dirs or len(metas) != len(dirs) or len(same) != 1:
        raise SystemExit(f"ZZREFUSE_fans {name}: {len(dirs)} shards, {len(metas)} records, {len(same)} different sources")
    z = [np.load(p) for d in dirs for p in sorted(glob.glob(os.path.join(d, "part_*.npz")))]
    F = {k: np.concatenate([q[k] for q in z]) for k in ("token", "log", "fan", "key", "pick", "terms")}
    o = np.argsort(F["token"])
    F = {k: v[o] for k, v in F.items()}
    want = json.load(open(os.path.join(work, f"tokens_{'r1' if name.startswith('r1') else name}.json"), encoding="utf-8"))["tokens"]
    have = F["token"].tolist()
    lost = sorted(set(want) - set(have))
    if lost != sorted(t for m in metas for t in m["no_metric_cache"]) or len(set(have)) != len(have) or set(have) - set(want):
        raise SystemExit(f"ZZREFUSE_fans {name}: {len(have)} fans for {len(want)} tokens, {len(lost)} missing")
    return F, len(lost)


def cmd_pack(a):
    import multiprocessing as mp
    s = "r1" if a.set.startswith("r1") else a.set
    F, lost = read_fans(a.work, a.set)
    want = json.load(open(os.path.join(a.work, f"tokens_{s}.json"), encoding="utf-8"))["tokens"]
    sys.path.insert(0, a.probe_dir)
    import r10rl_probe as P
    mc = P.index_metric_cache(a.metric_cache, set(want))
    jobs = sorted(((str(t), str(l), mc[str(t)][1]) for t, l in zip(F["token"], F["log"])), key=lambda j: j[1])
    doc = NTR + "inputs/navtrain_sample_inputs.json.gz" if s == "r1" else NT + "inputs/a1_inputs.json.gz"
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers, _init, (a.probe_dir, a.taniteval, [doc])) as pool:
        rows = {r["token"]: r for r in pool.imap_unordered(_one, jobs, chunksize=32)}
    G = {k: np.stack([rows[str(t)][k] for t in F["token"]]) for k in next(iter(rows.values())) if k != "token"}
    if not np.array_equal(G["log"], F["log"]) or (G["cmd"] < 0).any():
        raise SystemExit("ZZREFUSE_pack: log or command mismatch")
    # frame rows: t0 - 0.5 s, t0, + 0.5 s ... + 8 s
    keys = {tuple(k): i for i, k in enumerate(json.load(open(os.path.join(a.work, "feats_keys.json"), encoding="utf-8"))["keys"])}
    ts = np.load(os.path.join(a.work, "feats_ts.npy"))
    ix = token_index() if s != "r1" else None
    fr = np.full((len(F["token"]), N_FUT + 2), -1, np.int64)
    bad = 0
    for i, t in enumerate(F["token"].tolist()):
        for j in range(-1, N_FUT + 1):
            k = ("r1:" + t, j) if s == "r1" else (ix[t]["log"], ix[t]["pos"] + j)
            r = keys.get(k, -1)
            if r >= 0 and ts[r] == NO_FRAME:
                r = -1
            if r >= 0 and s != "r1" and j and (j > 0 and not G["log_ok"][i, j - 1] or ts[r] >= 0 and abs((ts[r] - G["t_us"][i]) / 1e6 - 0.5 * j) > 0.06):
                r, bad = -1, bad + 1                                       # same position in the log, but not at that time
            fr[i, j + 1] = r
    if (fr[:, 1] < 0).any():
        raise SystemExit("ZZREFUSE_pack: a scene has no present frame")
    out = {**F, **G, "frames": fr}
    np.savez(os.path.join(a.work, f"pack_{a.set}.npz"), **out)
    hum = np.abs(G["log_xy"][:, :8] - G["human"][:, :, :2]).max(-1)[G["log_ok"][:, :8]]
    pd = pdms(F["terms"])
    rec = {"set": a.set, "scenes": len(F["token"]), "logs": len(set(F["log"].tolist())), "lost_no_metric_cache": lost, "prev_frame": float((fr[:, 0] >= 0).mean()),
           "future_to_2s": int((fr[:, 2:6] >= 0).all(1).sum()), "future_to_4s": int((fr[:, 2:10] >= 0).all(1).sum()), "any_future": int((fr[:, 2:] >= 0).any(1).sum()),
           "rows_dropped_on_time": bad, "driven_to_6s": int(G["log_ok"][:, :12].all(1).sum()), "driven_to_8s": int(G["log_ok"].all(1).sum()),
           "driven_vs_devkit_human_max_m": float(hum.max()), "lead_now": float(G["lead_ok"][:, 0].mean()), "lead_at_5s": float(G["lead_ok"][:, 5].mean()),
           "cmd": np.bincount(G["cmd"], minlength=4).tolist(), "kept_plans_mean": float(np.isfinite(F["key"]).sum(1).mean()),
           "pdms_pick": float(100 * pd[np.arange(len(pd)), F["pick"]].mean()), "pdms_best": float(100 * np.where(np.isfinite(F["key"]), pd, 0).max(1).mean()),
           "pick_is_best_share": float((pd[np.arange(len(pd)), F["pick"]] >= np.where(np.isfinite(F["key"]), pd, 0).max(1) - 1e-9).mean()), "wall_s": round(time.time() - t0)}
    json.dump(rec, open(os.path.join(a.work, f"pack_{a.set}.json"), "w", encoding="utf-8"), indent=1)
    print("ZZHACT_PACK", json.dumps(rec))


def pdms(t):
    """NAVSIM v1.1 PDMS from [..., 5] = NC, DAC, TTC, C, EP (driving direction compliance has weight 0)."""
    t = np.asarray(t, np.float64)
    return t[..., 0] * t[..., 1] * (5 * t[..., 4] + 5 * t[..., 2] + 2 * t[..., 3]) / 12


def cmd_check(a):
    """Plans and scores against the stage-2 dump of the same checkpoint and inference seed (made on 2026-12-23 by other code): end points, picks and every sub-score."""
    z = [np.load(p) for p in sorted(glob.glob(os.path.join(a.dump, "part_*.npz")))]
    B = {k: np.concatenate([q[k] for q in z]) for k in ("token", "fan_end_xy", "pick", "fan_terms", "feat_plan")}
    o = np.argsort(B["token"])
    B = {k: v[o] for k, v in B.items()}
    M = read_fans(a.work, a.set)[0] if a.from_fans else np.load(os.path.join(a.work, f"pack_{a.set}.npz"))
    if not np.array_equal(B["token"], M["token"]):
        raise SystemExit("ZZREFUSE_check tokens")
    i = np.arange(len(M["token"]))
    r = {"set": a.set, "n": len(i), "end_points_equal": bool(np.array_equal(B["fan_end_xy"], M["fan"][:, :, -1])), "picks_equal": bool(np.array_equal(B["pick"], M["pick"])),
         "pick_plans_equal": bool(np.array_equal(B["feat_plan"], M["fan"][i, M["pick"]].reshape(len(i), -1))), "terms_max_abs": float(np.abs(B["fan_terms"] - M["terms"]).max()),
         "pick_pdms": float(100 * pdms(M["terms"][i, M["pick"]]).mean()), "banked_pick_pdms": float(100 * pdms(B["fan_terms"][i, B["pick"]]).mean())}
    r["pass"] = bool(r["end_points_equal"] and r["picks_equal"] and r["pick_plans_equal"] and r["terms_max_abs"] <= 1e-6)
    json.dump(r, open(os.path.join(a.work, f"check_{a.set}{'_fans' if a.from_fans else ''}.json"), "w", encoding="utf-8"), indent=1)
    print("ZZHACT_CHECK", json.dumps(r))
    return 0 if r["pass"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("split")
    p.add_argument("--out", required=True)
    p = sp.add_parser("feats")
    p.add_argument("--work", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--grid", required=True, help="rows x columns, e.g. 8x20")
    p.add_argument("--out", required=True, help="folder of feats.npy, feats_ts.npy, feats_keys.json, feats_state.json")
    p.add_argument("--patches", type=int, default=0, help="numbers kept per patch in pfeats.npy; 0 = no such file")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--yield-file", default="")
    p = sp.add_parser("pack")
    p.add_argument("--work", required=True)
    p.add_argument("--set", required=True, choices=("train", "r2", "r1s0", "r1s1"))
    p.add_argument("--probe-dir", required=True)
    p.add_argument("--taniteval", required=True)
    p.add_argument("--metric-cache", required=True)
    p.add_argument("--workers", type=int, default=8)
    p = sp.add_parser("check")
    p.add_argument("--work", required=True)
    p.add_argument("--set", required=True)
    p.add_argument("--dump", required=True)
    p.add_argument("--from-fans", action="store_true", help="check the planner dumps before they are packed")
    a = ap.parse_args(argv)
    return {"split": cmd_split, "feats": cmd_feats, "pack": cmd_pack, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
