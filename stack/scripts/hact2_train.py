#!/usr/bin/env python3
"""Trains one arm of HAct 2 (``tanitad/models/hact2.py``). Every option must be named in the argv: no option has a default, so nothing can be on or off by silence. A real run starts only with a
launch-gate PASS for this commit, argv and data (``hact2_gate.py``); ``--probe-steps`` runs are the gate's own smoke.

Data: ``pack2_<set>.npz`` files (comma separated), ``cells.npy`` with ``rig.npy`` and ``state.json`` beside it; all from ``hact2_data.py``."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(HERE) not in sys.path:
    sys.path.insert(0, os.path.dirname(HERE))
from tanitad.models import hact as H1  # noqa: E402
from tanitad.models import hact2 as H  # noqa: E402

PATHS = ("packs", "cells", "out", "yield-file")
MODEL = ("future", "say", "path", "ahead", "d", "wm_depth", "enc_depth", "p_cmd", "p_dir", "p_hum", "base_drop", "w_sel", "w_haz", "w_occ", "w_jepa", "w_goal", "w_ref", "w_sig", "w_idm", "mirror", "turn", "shift", "drop", "older", "w_gap")


@dataclasses.dataclass(frozen=True, slots=True)
class FitConfig:
    """Every lever of a run. No defaults: a missing or unknown key is refused."""
    future: str                # imagined | copy
    say: str                   # free | factors: how the levels speak
    path: str                  # drawn | driven: a plan as its points, or as the drive the car makes of it
    ahead: str                 # middle | corners: where a plan looks ahead of the car
    d: int                     # width of the ground state
    wm_depth: int
    enc_depth: int
    p_cmd: float               # price of not following the turn command (score / 100)
    p_dir: float               # price of driving against the traffic direction
    p_hum: float               # price per metre from the human's place after 4 s
    base_drop: float           # share of training scenes whose planner ranking is hidden
    w_sel: float               # choosing the plan: points left on the table by the pick
    w_haz: float               # when and how a plan fails
    w_occ: float               # where road users are, now and imagined
    w_jepa: float              # imagined map against what the later frame shows
    w_goal: float              # typed goals of the three levels
    w_ref: float               # belief over the reference driver's distance
    w_sig: float
    w_idm: float
    mirror: float              # share of training scenes seen in a mirror
    turn: float                # degrees by which the ground map of a training scene may lie turned
    shift: float               # metres by which it may lie moved
    drop: float                # share of values left out while training
    older: int                 # 0 | 2: pictures of 1.0 and 1.5 s ago beside those of now and 0.5 s ago
    w_gap: float               # metres a plan leaves to the nearest road user, per step
    tap: str                   # the encoder block the image cells come from; must be what the cell file holds
    seed: int
    passes: int
    batch: int
    k_top: int
    k_rand: int
    lr: float
    wd: float
    warmup: int
    clip: float
    ema: float
    precision: str             # bf16 | fp32

    @classmethod
    def from_dict(cls, d: dict) -> "FitConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        if set(d) != names:
            raise ValueError(f"levers unknown {sorted(set(d) - names)}, missing {sorted(names - set(d))}")
        return cls(**d)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="HAct 2 trainer", allow_abbrev=False)
    for p in PATHS:
        ap.add_argument("--" + p, required=True)
    conv = {"str": str, "float": float, "int": int}
    for f in dataclasses.fields(FitConfig):
        ap.add_argument("--" + f.name.replace("_", "-"), required=True, type=conv[f.type])
    ap.add_argument("--device", required=True)
    ap.add_argument("--probe-steps", type=int, default=0, help="gate smoke only: stop after this many steps; never part of a launch argv")
    return ap


def fit_config(a) -> FitConfig:
    return FitConfig.from_dict({f.name: getattr(a, f.name) for f in dataclasses.fields(FitConfig)})


def model_config(c: FitConfig) -> H.HAct2Config:
    if c.precision not in ("bf16", "fp32"):
        raise ValueError(f"bad value in {c}")
    return H.HAct2Config(**{k: getattr(c, k) for k in MODEL})


def cells_record(cells: str) -> dict:
    """What the cell files hold (one, or one per pack, comma separated), by the record their builder left beside them. An unfinished file is refused, and so are files of different encoder blocks or directions."""
    out = []
    for q in cells.split(","):
        st, b = json.load(open(os.path.join(os.path.dirname(q), "state.json"), encoding="utf-8")), os.path.join(os.path.dirname(q), "basis.npz")
        if st["done"] != st["n"] or st["patch_grid"] != "26x64" or len(np.load(q, mmap_mode="r")) != st["n"]:
            raise SystemExit(f"ZZREFUSE_cells: {st}")
        h = hashlib.sha256()
        if os.path.exists(b):
            with np.load(b) as z:
                for k in ("mu", "v", "sd"):
                    h.update(np.ascontiguousarray(z[k]).tobytes())
        out.append({**st, "directions": h.hexdigest()[:16]})
    if len({(r["tap"], r["directions"]) for r in out}) != 1:
        raise SystemExit(f"ZZREFUSE_cells: the files do not belong together: {out}")
    return {**out[0], "n": [r["n"] for r in out]}


class Scenes:
    """Packed sets on the device; ``cells`` = one cell file for all packs, or one per pack. ``batch(rows, cols)`` gives what ``HAct2.loss`` reads; ``cols`` [B, K] = which plans, None = all 149."""

    def __init__(self, packs: str, cells: str, device: str, limit: int = 0, older: int = 0):
        zs = [np.load(p) for p in packs.split(",")]
        if older and not all("older" in z.files and z["older"].shape[1] == older for z in zs):
            raise SystemExit(f"ZZREFUSE_older: {older} older pictures are asked for, a pack does not name them (hact2_data.py older)")
        cut = lambda v: v[:limit] if limit else v
        A = {k: cut(np.concatenate([z[k] for z in zs])) for k in ("token", "log", "fan", "key", "terms", "log_xy", "log_ok", "v0", "a0", "yr", "cmd", "box", "box_t", "box_ok", "kind", "pose", "off_cmd", "ddc", "t_fail", "prog", "ref", "frames")}
        n = len(A["token"])
        self.n, self.device, self.token, self.log = n, device, A["token"], A["log"]
        to = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x)).to(device, dt)
        key = torch.from_numpy(A["key"].astype(np.float64))
        ok = torch.isfinite(key)
        self.key, self.ok = key.to(device), ok.to(device)
        self.base = H1.HAct.standardise(key, ok).to(device, torch.float32)
        t = to(A["terms"])
        self.terms, self.pdms = t, t[..., 0] * t[..., 1] * (5 * t[..., 4] + 5 * t[..., 2] + 2 * t[..., 3]) / 12
        self.cand = H1.resample_knots(torch.from_numpy(A["fan"].astype(np.float32))).to(device)
        self.log_xy, self.log_ok = to(A["log_xy"]), to(A["log_ok"], torch.bool)
        self.ego = torch.stack([to(A["v0"]) / 10, to(A["a0"]) / 3, to(A["yr"]) / 0.3], -1)
        self.nav = torch.eye(4, device=device)[to(A["cmd"], torch.long)]
        self.box, self.box_t, self.box_ok, self.kind = to(A["box"], torch.float16), to(A["box_t"], torch.bool), to(A["box_ok"], torch.bool), to(A["kind"], torch.int8)
        self.pose, self.off_cmd, self.ddc = to(A["pose"]), to(A["off_cmd"]), to(A["ddc"])
        self.t_fail, self.prog, self.ref = to(A["t_fail"], torch.int16), to(A["prog"]), to(A["ref"])
        self.frames, self.older = to(A["frames"], torch.long), older
        rows = A["frames"]
        if older:                                                          # their rows stand behind the scene's own
            O = {k: cut(np.concatenate([z[k] for z in zs])) for k in ("older", "older_pose")}
            rows, self.older_pose = np.concatenate([rows, O["older"]], 1), to(O["older_pose"])
        self.rec, cf = cells_record(cells), cells.split(",")
        cf = cf * len(zs) if len(cf) == 1 else cf
        if len(cf) != len(zs):
            raise SystemExit("ZZREFUSE_cells: neither one cell file nor one per pack")
        for z, q in zip(zs, cf):
            if str(z["frames_sha"]) != json.load(open(os.path.join(os.path.dirname(q), "state.json"), encoding="utf-8"))["sha"]:
                raise SystemExit(f"ZZREFUSE_cells: a pack counts its frames in another list than {q}")
        pack = cut(np.repeat(np.arange(len(zs)), [len(z["token"]) for z in zs]))
        slot, rig, use, at = np.full(rows.shape, -1, np.int64), [], [], 0
        for q in sorted(set(cf)):                                          # only the rows these scenes need, read front to back
            w = np.isin(pack, [i for i, x in enumerate(cf) if x == q])
            fr = rows[w]
            u = np.unique(fr[fr >= 0])
            slot[w] = np.where(fr >= 0, at + np.searchsorted(u, fr), -1)
            use.append((q, u))
            rig.append(np.load(os.path.join(os.path.dirname(q), "rig.npy"))[u])
            at += len(u)
        self.cell, at = torch.empty((at, 26 * 64, H.HAct2Config().d_cell), dtype=torch.float16, device=device), 0
        for q, u in use:
            f = np.load(q, mmap_mode="r")
            for i in range(0, len(u), 2048):
                x = torch.from_numpy(np.asarray(f[u[i:i + 2048]]))
                self.cell[at + i:at + i + len(x)] = x.to(device)
            at += len(u)
        self.slot, self.rig = to(slot, torch.long), to(np.concatenate(rig))

    def choose(self, rows: torch.Tensor, k_top: int, k_rand: int, g: torch.Generator) -> torch.Tensor:
        """The ``k_top`` best plans by the planner's own key plus ``k_rand`` drawn from the rest it keeps."""
        key = self.key[rows]
        top = key.topk(k_top, -1).indices
        r = torch.rand(key.shape, generator=g, device=key.device, dtype=torch.float64).masked_fill(~self.ok[rows], -1.0).scatter(1, top, -2.0)
        return torch.cat([top, r.topk(k_rand, -1).indices], 1)

    def batch(self, rows: torch.Tensor, cols: torch.Tensor | None = None, frames: int = len(H.FRAME_T)) -> dict:
        take = lambda x: x[rows] if cols is None else x[rows].gather(1, cols.view(*cols.shape, *[1] * (x.dim() - 2)).expand(*cols.shape, *x.shape[2:]))
        has = self.frames[rows][:, :frames] >= 0
        sl = self.slot[rows][:, :frames].clamp_min(0)
        c = self.cell[sl].float().transpose(-1, -2).reshape(len(rows), frames, -1, 26, 64) * has[..., None, None, None]
        rig = torch.where(has[..., None], self.rig[sl], self.rig[sl[:, 1:2]])
        t = take(self.terms)
        old = {}
        if self.older:
            so = self.slot[rows][:, self.frames.shape[1]:]
            there, so = so >= 0, so.clamp_min(0)
            old = dict(cells_old=self.cell[so].float().transpose(-1, -2).reshape(len(rows), self.older, -1, 26, 64) * there[..., None, None, None], has_old=there,
                       rig_old=torch.where(there[..., None], self.rig[so], self.rig[sl[:, 1:2]]), pose_old=self.older_pose[rows])
        return dict(**old, cells=c, has=has, rig=rig, pose=self.pose[rows], nav=self.nav[rows], ego=self.ego[rows], cand=take(self.cand), base=take(self.base), off_cmd=take(self.off_cmd), pdms=take(self.pdms), ddc=take(self.ddc),
                    t_fail=take(self.t_fail), prog=take(self.prog), ref=self.ref[rows], com=t[..., 3], cand_ok=take(self.ok).float(), log_xy=self.log_xy[rows], log_ok=self.log_ok[rows],
                    box=self.box[rows], box_t=self.box_t[rows], box_ok=self.box_ok[rows], kind=self.kind[rows], terms=t)


INPUTS = ("cells", "rig", "nav", "ego", "cand", "base", "off_cmd")


def score_inputs(b: dict) -> dict:
    """What inference may see of a batch: two frames (with ``older`` two more, and where the car stood then), camera, command, measured motion, plans, key, and the command rule on the plans."""
    return dict(cells=b["cells"][:, :2], rig=b["rig"][:, :2], has_prev=b["has"][:, 0], **{k: b[k] for k in INPUTS[2:]}, **({"older": tuple(b[k] for k in H.OLDER)} if "cells_old" in b else {}))


# ------------------------------------------------------------------------------------------------ building
def dead_by_design(name: str, c: FitConfig) -> bool:
    """Parameters an arm does not use at all: without imagination there are no dynamics and nothing to compare with later frames; without the free say its weights have no use. They are frozen, not trained on nothing."""
    return (c.future == "copy" and name.startswith(("wm.", "see."))) or (c.say == "factors" and name.startswith(("res.", "w_cmd.", "mix")))


def build(c: FitConfig, device: str):
    torch.manual_seed(c.seed)
    m = H.HAct2(model_config(c)).to(device)
    for n, p in m.named_parameters():
        p.requires_grad_(not dead_by_design(n, c))
    plain = [p for n, p in m.named_parameters() if p.requires_grad and p.dim() >= 2 and not n.startswith("pos") and not n.endswith(".at")]
    ids = {id(p) for p in plain}
    rest = [p for p in m.parameters() if p.requires_grad and id(p) not in ids]
    opt = torch.optim.AdamW([{"params": plain, "weight_decay": c.wd}, {"params": rest, "weight_decay": 0.0}], lr=c.lr, fused=device.startswith("cuda"))
    ema = {n: p.detach().clone() for n, p in m.state_dict().items()}
    return m, opt, ema


def lr_at(step: int, total: int, c: FitConfig) -> float:
    """Linear warm-up, then a half cosine down to a twentieth."""
    w = max(c.warmup, 1)
    return c.lr * (step + 1) / w if step < w else c.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - w) / max(total - w, 1)))))


@torch.no_grad()
def ema_update(ema: dict, m, decay: float, step: int) -> None:
    d = min(decay, (step + 1) / (step + 10))
    s = m.state_dict()
    fl = [n for n in s if s[n].dtype.is_floating_point]
    torch._foreach_lerp_([ema[n] for n in fl], [s[n] for n in fl], 1 - d)


def steps_total(n: int, c: FitConfig) -> int:
    return n // c.batch * c.passes


def order(n: int, c: FitConfig, ep: int) -> torch.Tensor:
    return torch.randperm(n, generator=torch.Generator().manual_seed(1_000_003 * (c.seed + 1) + ep))[: n // c.batch * c.batch]


def train_step(m, opt, ema, data: Scenes, c: FitConfig, step: int, observe=None, _ord={}) -> dict:
    ep, i = divmod(step, data.n // c.batch)
    if _ord.get("k") != (data.n, c.seed, c.batch, ep):
        _ord.update(k=(data.n, c.seed, c.batch, ep), v=order(data.n, c, ep))
    rows = _ord["v"][i * c.batch:(i + 1) * c.batch].to(data.device)
    g = torch.Generator(device=data.device).manual_seed(7_919 * (step + 1) + c.seed)
    b = data.batch(rows, data.choose(rows, c.k_top, c.k_rand, g), 2 if c.future == "copy" else len(H.FRAME_T))
    torch.manual_seed(104_729 * (step + 1) + c.seed)                       # hidden rankings, SIGReg directions: a function of (seed, step), so a resumed run continues the same stream
    lr = lr_at(step, steps_total(data.n, c), c)
    for gr in opt.param_groups:
        gr["lr"] = lr
    with torch.autocast(data.device.split(":")[0], torch.bfloat16, enabled=c.precision == "bf16"):
        lo = m.loss(b)
    opt.zero_grad(set_to_none=True)
    lo["total"].backward()
    gn = torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], c.clip)
    if observe is not None:
        observe(m, lo, step)
    if step % 20 == 0 and not bool(torch.isfinite(gn)):
        raise SystemExit(f"ZZHACT_NONFINITE step {step}: gradient norm {float(gn)}")
    opt.step()
    ema_update(ema, m, c.ema, step)
    return {**{k: v.detach() for k, v in lo.items() if k != "out"}, "grad_norm": gn.detach()}


def save(path: str, m, opt, ema, c: FitConfig, step: int, rec: dict) -> None:
    """``opt`` None = the finished model, without the optimiser."""
    torch.save({"schema": "hact2-ckpt/1", "model": m.state_dict(), "ema": ema, "opt": opt.state_dict() if opt is not None else None, "fit": dataclasses.asdict(c),
                "hact2": dataclasses.asdict(m.cfg), "step": step, "built": m.built_levers(), "cells": rec}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_model(path: str, device: str, which: str = "ema"):
    """THE loader: the reader and the gate use this one. -> (model in eval mode, checkpoint)"""
    k = torch.load(path, map_location="cpu", weights_only=False)
    m = H.HAct2(H.HAct2Config(**k["hact2"]))
    m.load_state_dict(k[which], strict=True)
    return m.to(device).eval(), k


#: layouts in which the reader may look at one scene: seen in a mirror or not, metres the ground map is moved ahead and left, degrees it is turned
VIEWS = {"o": (0, 0.0, 0.0, 0.0), "m": (1, 0.0, 0.0, 0.0), "a": (0, 1.5, 0.7, 0.0), "b": (0, -1.0, -0.7, 0.0), "l": (0, 0.0, 0.0, 4.0), "r": (0, 0.0, 0.0, -4.0), "ma": (1, 1.5, 0.7, 0.0), "mb": (1, -1.0, -0.7, 0.0)}


def seen_as(b: dict, view: str) -> tuple[dict, torch.Tensor | None]:
    """A batch laid out as ``view`` says -> (what inference may see of it, where the ground map lies or None)."""
    mirror, *f = VIEWS[view]
    n, dev = len(b["base"]), b["base"].device
    if mirror:
        b = H.mirrored(b, torch.ones(n, dtype=torch.bool, device=dev))
    return score_inputs(b), torch.tensor([f[0], f[1], math.radians(f[2])], device=dev).expand(n, 3) if any(f) else None


@torch.inference_mode()
def infer(m, data: Scenes, *, precision: str = "bf16", batch: int = 16, off: tuple = (), swap: bool = False, views: tuple = ("o",)) -> dict:
    """Every scene with all 149 plans -> score [n, 149] (dropped plans -inf) and the model's own beliefs. ``swap``: a control, every scene reads the imagined future of a scene drawn at random (not of its neighbour in the
    file, which may be the same drive half a second later), its own present. ``views``: the scene is judged in each of these layouts (:data:`VIEWS`) and scores and beliefs are averaged."""
    o_ = torch.randperm(data.n, generator=torch.Generator().manual_seed(0)) if swap else torch.arange(data.n)
    n = data.n - 1 if swap and data.n % batch == 1 else data.n               # a batch of one has nobody to swap with: it joins the one before
    out = {k: [] for k in ("score", "ok", "ep", "prog", "p_ref")}
    for i in range(0, n, batch):
        rows = o_[i:data.n if i + batch >= n else i + batch].to(data.device)
        with torch.autocast(data.device.split(":")[0], torch.bfloat16, enabled=precision == "bf16"):
            every = []
            for x, f in (seen_as(data.batch(rows, None, 2), v) for v in views):
                every.append(m.score(**x, off=off, swap=torch.arange(len(rows), device=data.device).roll(1) if swap else None, _f=f))
            o = every[0] if len(every) == 1 else {k: torch.stack([q[k].float() for q in every]).mean(0) if every[0][k] is not None else None for k in ("score", "ok", "ep", "prog", "p_ref", "gap")}
        out["score"].append(o["score"].double().masked_fill(~data.ok[rows], float("-inf")).cpu())
        for k in ("ok", "ep", "prog", "p_ref") + (("gap",) if o["gap"] is not None else ()):
            out.setdefault(k, []).append(o[k].float().cpu())
    return {k: torch.cat(v)[o_.argsort()].numpy() for k, v in out.items()}


def run(a, observe=None) -> dict:
    c = fit_config(a)
    rec = cells_record(a.cells)
    if rec["tap"] != c.tap:
        raise SystemExit(f"ZZREFUSE_tap: the cell file holds block {rec['tap']}, the run declares {c.tap}")
    os.makedirs(a.out, exist_ok=True)
    if a.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    data = Scenes(a.packs, a.cells, a.device, older=c.older)
    m, opt, ema = build(c, a.device)
    total, step = steps_total(data.n, c), 0
    ck = os.path.join(a.out, "ckpt.pt")
    if os.path.exists(ck):
        k = torch.load(ck, map_location=a.device, weights_only=False)
        if k["fit"] != dataclasses.asdict(c):
            raise SystemExit("ZZREFUSE_resume: the checkpoint belongs to another configuration")
        m.load_state_dict(k["model"])
        opt.load_state_dict(k["opt"])
        ema, step = {n: v.to(a.device) for n, v in k["ema"].items()}, k["step"]
    json.dump({"argv": sys.argv[1:], "fit": dataclasses.asdict(c), "built": m.built_levers(), "cells": rec, "scenes": data.n, "steps": total, "resumed_at": step}, open(os.path.join(a.out, "config.json"), "w", encoding="utf-8"), indent=1)
    end = min(total, step + a.probe_steps) if a.probe_steps else total
    t0, s0, acc = time.time(), step, []
    print(f"ZZHACT_TRAIN start step {step}/{total} scenes {data.n} trainable {sum(p.numel() for p in m.parameters() if p.requires_grad)}", flush=True)
    with open(os.path.join(a.out, "metrics.jsonl"), "a", encoding="utf-8") as fh:
        while step < end:
            acc.append(train_step(m, opt, ema, data, c, step, observe))
            step += 1
            if step % 50 == 0 or step == end:
                row = {k: round(float(torch.stack([x[k].float() for x in acc]).mean()), 6) for k in acc[0]}
                bad = [k for k, v in row.items() if not math.isfinite(v)]
                fh.write(json.dumps({"step": step, "lr": lr_at(step - 1, total, c), "s_per_step": round((time.time() - t0) / (step - s0), 4), **row}) + "\n")
                fh.flush()
                acc = []
                if bad:
                    raise SystemExit(f"ZZHACT_NONFINITE step {step}: {bad}")
                if step % 500 == 0:
                    print(f"ZZHACT_STEP {step}/{total} {(time.time() - t0) / (step - s0):.3f} s/step sel {row['sel']:.4f} miss {100 * row['m_pdms_miss']:.2f}", flush=True)
            if a.probe_steps:
                continue
            stop = os.path.exists(a.yield_file)
            if step % (data.n // c.batch) == 0 or stop:
                save(ck, m, opt, ema, c, step, rec)
            if stop:
                print(f"ZZHACT_YIELD step {step}", flush=True)
                return {"step": step, "yield": True}
    save(ck if not a.probe_steps else os.path.join(a.out, "probe.pt"), m, opt, ema, c, step, rec)
    if step == total and not a.probe_steps:
        save(os.path.join(a.out, "final.pt"), m, None, ema, c, step, rec)
        h = hashlib.sha256(open(os.path.join(a.out, "final.pt"), "rb").read()).hexdigest()
        json.dump({"done": True, "step": step, "sha256": h, "wall_s_last_launch": round(time.time() - t0)}, open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8"), indent=1)
        os.remove(ck)
        print(f"ZZHACT_TRAIN_DONE step {step} sha256 {h[:16]}", flush=True)
    return {"step": step, "yield": False, "s_per_step": (time.time() - t0) / max(step - s0, 1)}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parser().parse_args(argv)
    if not a.probe_steps:                                                  # a real run needs the gate's PASS for exactly this argv, tree and data
        import hact2_gate as G
        why = G.token_refusals(os.environ.get("HACT_GATE_TOKEN", ""), argv)
        if why:
            print("ZZREFUSE_no_gate_pass " + " | ".join(why[:4]))
            return 5
    random.seed(0)
    np.random.seed(0)
    r = run(a)
    return 7 if r["yield"] else 0


if __name__ == "__main__":
    sys.exit(main())
