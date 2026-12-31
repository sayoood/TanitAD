#!/usr/bin/env python3
"""Trains one arm of the HAct tests (cards ``PREREG_HACT.md``, ``PREREG_HACT_VIEW.md``, ``PREREG_HACT_PATH.md``; choices the first card leaves open: ``IMPL_CHOICES_HACT.md``).

Every option must be named in the argv: no option has a default, so nothing can be on or off by silence. A real run starts only through ``hact_gate.py exec`` (a launch-gate
PASS for this commit, argv and data); ``--probe-steps`` runs are the gate's own smoke and are refused by the gate as a launch argv.

Data: ``pack_train.npz`` (plans, key, true scores, driven path, ego, nav, lead), ``feats.npy`` (DINOv3-L tokens on ``--grid`` cells per frame) and, for ``--path``, ``pfeats.npy`` (all
patches of a frame, reduced) with ``rig.npy`` beside it (the camera of every frame); all from ``hact_data.py``. ``--pfeats none`` for an arm without ``--path``."""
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
from tanitad.models import hact as H  # noqa: E402

PATHS = ("pack", "feats", "pfeats", "out", "yield-file")
TERMS = ("NC", "DAC", "TTC", "C", "EP")                    # the labeller's column order


@dataclasses.dataclass(frozen=True, slots=True)
class FitConfig:
    """Every lever of a run. No defaults: a missing or unknown key is refused."""
    future: str                # imagined | copy
    w_fut: float               # weight of "imagined state against the real later frame", all levels
    w_lead: float
    base_drop: float
    shuffle_scores: int        # 1 = arm X: the true scores are dealt to the wrong plans of the same scene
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
    grid: str                  # rows x columns of image cells the model sees, e.g. 4x10; must be what the feature file holds
    path: str                  # off | rows x columns of the cells every plan reads along its own path; must be what the patch file holds
    w_reg: float               # the world-model terms (inverse dynamics, spread of states and of actions) as a share of v8F's weights

    @classmethod
    def from_dict(cls, d: dict) -> "FitConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        if set(d) != names:
            raise ValueError(f"levers unknown {sorted(set(d) - names)}, missing {sorted(names - set(d))}")
        return cls(**d)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="HAct trainer", allow_abbrev=False)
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


def grid_of(name: str) -> tuple:
    r, c = (int(v) for v in name.split("x"))
    return r, c


def feats_grid(feats: str) -> str:
    """The cells a feature file holds, by the record its builder left beside it. Files from before that record existed hold 4 x 10. An unfinished file is refused."""
    p, n = os.path.join(os.path.dirname(feats), "feats_state.json"), np.load(feats, mmap_mode="r").shape[1]
    st = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    g = st.get("grid") or ("4x10" if n == 40 else "?")
    if g == "?" or grid_of(g)[0] * grid_of(g)[1] != n or st.get("done", 0) != st.get("n", 0):
        raise SystemExit(f"ZZREFUSE_feats: {n} cells per frame, record {st}")
    return g


def path_grid(pfeats: str) -> str:
    """The cells the patch file holds ("off" without one), by the record its builder left beside it. An unfinished file is refused."""
    if pfeats == "none":
        return "off"
    n, st = np.load(pfeats, mmap_mode="r").shape[1], json.load(open(os.path.join(os.path.dirname(pfeats), "feats_state.json"), encoding="utf-8"))
    g = st.get("patch_grid", "?")
    if g == "?" or grid_of(g)[0] * grid_of(g)[1] != n or st.get("done", 0) != st.get("n", 0):
        raise SystemExit(f"ZZREFUSE_pfeats: {n} cells per frame, record {st}")
    return g


def model_config(c: FitConfig) -> H.HActConfig:
    if c.future not in H.FUTURE_MODES or c.precision not in ("bf16", "fp32") or c.shuffle_scores not in (0, 1) or not c.w_reg > 0:
        raise ValueError(f"bad value in {c}")
    return H.HActConfig(grid=grid_of(c.grid), future=c.future, w_fut=(c.w_fut,) * 3, w_lead=c.w_lead, base_drop=c.base_drop, path=(0, 0) if c.path == "off" else grid_of(c.path),
                        beta=(0.08 * c.w_reg,) * 3, gamma=(100.0 * c.w_reg,) * 3, act_sigreg=0.005 * c.w_reg)


# ------------------------------------------------------------------------------------------------ data
class Scenes:
    """One packed set on the device. ``batch(rows, cols)`` gives what ``HAct.loss`` reads; ``cols`` [B, K] = which plans."""

    def __init__(self, pack: str, feats: str, device: str, shuffle_scores: int = 0, limit: int = 0, pfeats: str = "none"):
        z = np.load(pack)
        n = len(z["token"]) if not limit else min(limit, len(z["token"]))
        self.n, self.device = n, device
        self.token, self.log = z["token"][:n], z["log"][:n]
        key = torch.from_numpy(z["key"][:n].astype(np.float64))
        ok = torch.isfinite(key)
        terms = z["terms"][:n].astype(np.float32)
        if shuffle_scores:                                                 # arm X: one fixed wrong deal per scene, among the plans the planner keeps
            for i in range(n):
                j = np.flatnonzero(ok[i].numpy())
                terms[i, j] = terms[i, np.random.default_rng([20261224, i]).permutation(j)]
        t = torch.from_numpy(terms)
        pd = t[..., 0] * t[..., 1] * (5 * t[..., 4] + 5 * t[..., 2] + 2 * t[..., 3]) / 12
        to = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x)).to(device, dt)
        self.key, self.ok = key.to(device), ok.to(device)
        self.base = H.HAct.standardise(key, ok).to(device, torch.float32)
        self.terms, self.pdms = t.to(device), pd.to(device)
        self.cand = H.resample_knots(torch.from_numpy(z["fan"][:n].astype(np.float32))).to(device)
        self.log_xy, self.log_ok = to(z["log_xy"][:n]), to(z["log_ok"][:n])
        self.ego = torch.stack([to(z["v0"][:n]) / 10, to(z["a0"][:n]) / 3, to(z["yr"][:n]) / 0.3], -1)
        self.nav = torch.eye(4, device=device)[to(z["cmd"][:n], torch.long)]
        self.lead, self.lead_ok = to(z["lead"][:n]), to(z["lead_ok"][:n])
        self.frames = to(z["frames"][:n], torch.long)
        f = np.load(feats, mmap_mode="r")
        if device == "cpu" or limit:                                       # few scenes: keep the file mapped and take only their rows
            u, inv = np.unique(z["frames"][:n], return_inverse=True)
            self.feat = torch.from_numpy(np.stack([np.array(f[r]) if r >= 0 else np.zeros(f.shape[1:], np.float16) for r in u])).to(device)
            self.slot = torch.from_numpy(inv.reshape(n, -1)).to(device)
        else:
            self.feat, self.slot = torch.from_numpy(np.array(f)).to(device), self.frames.clamp_min(0)
        self.pgrid, now = path_grid(pfeats), z["frames"][:n, 1]              # column 1 = the frame at t0
        if self.pgrid != "off":
            if (now < 0).any():
                raise SystemExit("ZZREFUSE_pfeats: a scene without its present frame")
            p = np.load(pfeats, mmap_mode="r")
            if len(p) != len(f):
                raise SystemExit("ZZREFUSE_pfeats: the patch file and the cell file hold different frames")
            u, inv = np.unique(now, return_inverse=True)                   # sorted: the file is read front to back
            self.pfeat = torch.from_numpy(np.asarray(p[u])).to(device)
            self.pslot = torch.from_numpy(inv.reshape(-1)).to(device)
            self.rig = to(np.load(os.path.join(os.path.dirname(pfeats), "rig.npy"))[now])

    def choose(self, rows: torch.Tensor, k_top: int, k_rand: int, g: torch.Generator) -> torch.Tensor:
        """The ``k_top`` best plans by the planner's own key plus ``k_rand`` drawn from the rest it keeps."""
        key = self.key[rows]
        top = key.topk(k_top, -1).indices
        r = torch.rand(key.shape, generator=g, device=key.device, dtype=torch.float64).masked_fill(~self.ok[rows], -1.0).scatter(1, top, -2.0)
        return torch.cat([top, r.topk(k_rand, -1).indices], 1)

    def batch(self, rows: torch.Tensor, cols: torch.Tensor | None = None) -> dict:
        take = lambda x: x[rows] if cols is None else x[rows].gather(1, cols.view(*cols.shape, *[1] * (x.dim() - 2)).expand(*cols.shape, *x.shape[2:]))
        fr = self.frames[rows]
        x = self.feat[self.slot[rows]].float()
        x = x * (fr >= 0)[..., None, None]
        t = take(self.terms)
        more = {} if self.pgrid == "off" else dict(cells=self.pfeat[self.pslot[rows]].float().transpose(1, 2).reshape(len(rows), -1, *grid_of(self.pgrid)), rig=self.rig[rows])
        return dict(more, x=x, x_ok=(fr >= 0).float(), log_xy=self.log_xy[rows], log_ok=self.log_ok[rows], nav=self.nav[rows], ego=self.ego[rows], cand=take(self.cand),
                    base=take(self.base), pdms=take(self.pdms), sub={n: t[..., i] for i, n in enumerate(TERMS)}, cand_ok=take(self.ok).float(),
                    lead=self.lead[rows], lead_ok=self.lead_ok[rows])


# ------------------------------------------------------------------------------------------------ building
def dead_by_design(name: str, c: FitConfig) -> bool:
    """Parameters an arm does not use at all: the arm without imagination has no dynamics and no route action. They are frozen, not trained on nothing."""
    return c.future == "copy" and (name.startswith("wm.") or name.startswith("route."))


def build(c: FitConfig, device: str):
    torch.manual_seed(c.seed)
    m = H.HAct(model_config(c)).to(device)
    for n, p in m.named_parameters():
        p.requires_grad_(not dead_by_design(n, c))
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=c.lr, weight_decay=c.wd, fused=device.startswith("cuda"))
    ema = {n: p.detach().clone() for n, p in m.state_dict().items()}
    return m, opt, ema


def lr_at(step: int, c: FitConfig) -> float:
    return c.lr * min(1.0, (step + 1) / max(c.warmup, 1))


@torch.no_grad()
def ema_update(ema: dict, m, decay: float, step: int) -> None:
    d = min(decay, (step + 1) / (step + 10))
    for n, p in m.state_dict().items():
        if p.dtype.is_floating_point:
            ema[n].lerp_(p.detach(), 1 - d)
        else:
            ema[n].copy_(p)


def steps_total(n: int, c: FitConfig) -> int:
    return n // c.batch * c.passes


def order(n: int, c: FitConfig, ep: int) -> torch.Tensor:
    return torch.randperm(n, generator=torch.Generator().manual_seed(1_000_003 * (c.seed + 1) + ep))[: n // c.batch * c.batch]


def train_step(m, opt, ema, data: Scenes, c: FitConfig, step: int, observe=None) -> dict:
    ep, i = divmod(step, data.n // c.batch)
    rows = order(data.n, c, ep)[i * c.batch:(i + 1) * c.batch].to(data.device)
    g = torch.Generator(device=data.device).manual_seed(7_919 * (step + 1) + c.seed)
    b = data.batch(rows, data.choose(rows, c.k_top, c.k_rand, g))
    torch.manual_seed(104_729 * (step + 1) + c.seed)                       # base_drop, SIGReg directions: a function of (seed, step), so a resumed run continues the same stream
    for gr in opt.param_groups:
        gr["lr"] = lr_at(step, c)
    with torch.autocast(data.device.split(":")[0], torch.bfloat16, enabled=c.precision == "bf16"):
        lo = m.loss(b)
    opt.zero_grad(set_to_none=True)
    lo["total"].backward()
    gn = torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], c.clip)
    if observe is not None:
        observe(m, lo, step)
    if not bool(torch.isfinite(gn)):
        raise SystemExit(f"ZZHACT_NONFINITE step {step}: gradient norm {float(gn)}")
    opt.step()
    ema_update(ema, m, c.ema, step)
    return {**{k: v.detach() for k, v in lo.items() if k != "out"}, "grad_norm": gn.detach()}


def save(path: str, m, opt, ema, c: FitConfig, step: int) -> None:
    """``opt`` None = the finished model, without the optimiser."""
    torch.save({"schema": "hact-ckpt/1", "model": m.state_dict(), "ema": ema, "opt": opt.state_dict() if opt is not None else None, "fit": dataclasses.asdict(c),
                "hact": dataclasses.asdict(m.cfg), "step": step, "built": m.built_levers()}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_model(path: str, device: str, which: str = "ema"):
    """THE loader: the reader and the gate use this one. -> (model in eval mode, checkpoint)"""
    k = torch.load(path, map_location="cpu", weights_only=False)
    m = H.HAct(H.HActConfig(**k["hact"]))
    m.load_state_dict(k[which], strict=True)
    return m.to(device).eval(), k


def run(a, observe=None) -> dict:
    c = fit_config(a)
    if feats_grid(a.feats) != c.grid:
        raise SystemExit(f"ZZREFUSE_grid: the features hold {feats_grid(a.feats)}, the run declares {c.grid}")
    if path_grid(a.pfeats) != c.path:
        raise SystemExit(f"ZZREFUSE_path: the patch file holds {path_grid(a.pfeats)}, the run declares {c.path}")
    os.makedirs(a.out, exist_ok=True)
    if a.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
    data = Scenes(a.pack, a.feats, a.device, c.shuffle_scores, pfeats=a.pfeats)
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
    json.dump({"argv": sys.argv[1:], "fit": dataclasses.asdict(c), "built": m.built_levers(), "scenes": data.n, "steps": total, "resumed_at": step}, open(os.path.join(a.out, "config.json"), "w", encoding="utf-8"), indent=1)
    end = min(total, step + a.probe_steps) if a.probe_steps else total
    t0, s0, acc = time.time(), step, []
    print(f"ZZHACT_TRAIN start step {step}/{total} scenes {data.n} trainable {sum(p.numel() for p in m.parameters() if p.requires_grad)}", flush=True)
    with open(os.path.join(a.out, "metrics.jsonl"), "a", encoding="utf-8") as fh:
        while step < end:
            acc.append(train_step(m, opt, ema, data, c, step, observe))
            step += 1
            if step % 50 == 0 or step == end:
                keys = acc[0].keys()
                row = {k: round(float(torch.stack([x[k].float() for x in acc]).mean()), 6) for k in keys}
                bad = [k for k, v in row.items() if not math.isfinite(v)]
                fh.write(json.dumps({"step": step, "lr": lr_at(step - 1, c), "s_per_step": round((time.time() - t0) / (step - s0), 4), **row}) + "\n")
                fh.flush()
                acc = []
                if bad:
                    raise SystemExit(f"ZZHACT_NONFINITE step {step}: {bad}")
                if step % 500 == 0:
                    print(f"ZZHACT_STEP {step}/{total} {(time.time() - t0) / (step - s0):.3f} s/step sel {row['sel']:.4f}", flush=True)
            if a.probe_steps:
                continue
            stop = os.path.exists(a.yield_file)
            if step % (data.n // c.batch) == 0 or stop:
                save(ck, m, opt, ema, c, step)
            if stop:
                print(f"ZZHACT_YIELD step {step}", flush=True)
                return {"step": step, "yield": True}
    save(ck if not a.probe_steps else os.path.join(a.out, "probe.pt"), m, opt, ema, c, step)
    if step == total and not a.probe_steps:
        save(os.path.join(a.out, "final.pt"), m, None, ema, c, step)
        h = hashlib.sha256(open(os.path.join(a.out, "final.pt"), "rb").read()).hexdigest()
        json.dump({"done": True, "step": step, "sha256": h, "wall_s_last_launch": round(time.time() - t0)}, open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8"), indent=1)
        print(f"ZZHACT_TRAIN_DONE step {step} sha256 {h[:16]}", flush=True)
    return {"step": step, "yield": False, "s_per_step": (time.time() - t0) / max(step - s0, 1)}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parser().parse_args(argv)
    if not a.probe_steps:                                                  # a real run needs the gate's PASS for exactly this argv, tree and data
        import hact_gate as G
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
