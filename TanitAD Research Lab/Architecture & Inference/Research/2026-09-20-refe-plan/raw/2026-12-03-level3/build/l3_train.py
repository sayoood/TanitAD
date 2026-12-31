#!/usr/bin/env python3
"""LEVEL 3 trainer (PREREG_LEVEL2.md 8.2: "the same per-term loss through a LoRA copy of C1's trunk").  DRAFT BUILD, NOT FROZEN: no PREREG_LEVEL3 exists yet; the MM freezes the card.

WHAT IT IS.  Level 2's trainer (l2_train.py, imported, never edited) with the trunk UNFROZEN through its LoRA: per model (arm x (5 fold models + 1 full)) a PRIVATE copy of
  * C1's backbone LoRA adapters (rank 32 on Q and V of every ViT-L block: the same placement SCORER-FT's trunk path trained; the base ViT-L stays frozen), initialised from C1's own adapters,
  * C1's score_q_mlp / score_dec / score_head (initialised from C1),  [+ scene_proj if --train-scene-proj 1]
trained with Level 2's loss: quality focal (gamma 2.0) per output row against the TRACKED labels, equal row weights, mean over the 64 proposals and the batch.
A fold model must NOT see its own fold through ANY weight, so the LoRA cannot be shared across models: that is why there is no "one trunk pass serves every model" here, and why Level 3 costs ~15x
Level 2's trunk work.  The trunk runs WITH gradient: --grad-ckpt 1 recomputes each ViT block in the backward (8 GB-class GPUs), --micro-batch tokens per forward/backward (gradient accumulation to --batch).

    python l3_train.py        --index <index_l2.csv> --ckpt <C1 model_final.pt> --ckpt-sha256 <sha> --calib-table <calib_table_564.json> --calib table --out <new dir>
                              --seed 0 --arms s0,red --steps 2000 --lr 5e-5 --lora-lr 5e-5 --warmup 50 --weight-decay 0.01 --lora-weight-decay 0.0 --train-scene-proj 0
                              --batch 8 --micro-batch 1 --grad-ckpt 1 --gamma 2.0 --save-steps 0,250,500,1000,2000 --red-seed 20261127 --trunk-precision bf16 --scorer-precision fp32
                              --tf32 on --io-threads 6 --device cuda
    python l3_train.py oof    --runs <run0>,<run1> --index ... --ckpt ... --ckpt-sha256 ... --calib-table ... --calib table --oof-batch 4 --oof-steps 0,250,500,1000,2000 ... --out <new dir>
                              (writes the SAME oof_<arm>_step<S>.npy files as l2_train oof, so l2_cv.py reads them unchanged)

EVERY flag is REQUIRED (no default silently disables a lever).  A real `train` run is REFUSED without a launch-gate PASS token (TANITAD_L3_GATE_TOKEN).  NO GPU is used unless --device cuda.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE / "_ref" / "refe", HERE):                       # staged: the read-only parent exports sit in _ref/refe ; landed: everything is beside this file in refe/
    if (_p / "l2_common.py").is_file() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import l2_common as C  # noqa: E402
import l2_train as L2  # noqa: E402
import numpy as np  # noqa: E402

D = C.D
ARM_ENV = L2.ARM_ENV
TOKEN_ENV = "TANITAD_L3_GATE_TOKEN"
LOSS_NAME = L2.LOSS_NAME
OPT = L2.OPT
TERMS = L2.TERMS
FORMAT = "l3-v1"
STATE_FORMAT = "l3-state-v1"
STATE_DIR = "state"
REGRESSION_ARMS = tuple(L2.REGRESSION_ARMS) + ("l3_lora_dropped", "l3_lora_shared", "l3_trunk_leak", "l3_term_dropped", "l3_ckpt_lora_lost", "l3_lora_lr_drift", "l3_lora_wd_drift",
                                              "l3_scene_flag_ignored", "l3_ckpt_flag_ignored", "l3_state_every_ignored", "l3_unit_steps_ignored",
                                              "l3_resume_opt_lost", "l3_resume_rng_lost")


@dataclasses.dataclass(slots=True)
class L3Config:
    """Every lever of a run.  slots=True: an undeclared attribute is REFUSED (G-HYG)."""
    index: str
    ckpt: str
    ckpt_sha256: str
    calib_table: str
    calib: str
    out: str
    seed: int
    arms: tuple
    steps: int
    lr: float
    lora_lr: float
    warmup: int
    weight_decay: float
    lora_weight_decay: float
    train_scene_proj: int
    batch: int
    micro_batch: int
    grad_ckpt: int
    gamma: float
    save_steps: tuple
    red_seed: int
    trunk_precision: str
    scorer_precision: str
    tf32: str
    io_threads: int
    device: str
    smoke_steps: int
    build_only: bool
    state_every: int
    unit_steps: int


def build_train_parser() -> argparse.ArgumentParser:
    """Level 2's train parser (every flag required, no default) PLUS the Level 3 levers, all required."""
    t = L2.build_train_parser()
    t.prog = "l3_train.py"
    t.description = __doc__
    t.add_argument("--lora-lr", type=float, required=True, help="AdamW lr of the backbone LoRA adapters (the scorer keeps --lr)")
    t.add_argument("--lora-weight-decay", type=float, required=True, help="AdamW weight decay of the LoRA adapters. 0.0 is proposed: decay would pull C1's TRAINED adapters toward the base ViT-L")
    t.add_argument("--train-scene-proj", type=int, choices=(0, 1), required=True, help="1 = scene_proj also trains (a private copy per model); 0 = only LoRA + scorer")
    t.add_argument("--micro-batch", type=int, required=True, help="tokens per trunk forward/backward (4 cameras each); gradient accumulation up to --batch")
    t.add_argument("--grad-ckpt", type=int, choices=(0, 1), required=True, help="1 = recompute each ViT block in the backward (memory only; the arithmetic is the same)")
    t.add_argument("--state-every", type=int, required=True, help="write a full resumable state (all models, optimisers, RNG, schedule step) every N steps; 0 = never (then --unit-steps must be 0 too)")
    t.add_argument("--unit-steps", type=int, required=True, help="run at most N steps in THIS process, save the full state, exit 0 (the next invocation auto-resumes); 0 = all remaining steps")
    return t


build_parser = build_train_parser                 # launch_gate.profile_refusals parses an argv through <parser_module>.build_parser (l2_train keeps the same alias)


def build_oof_parser() -> argparse.ArgumentParser:
    return L2.build_oof_parser()


def build_config(a) -> L3Config:
    base = L2.build_config(a)
    kw = {f.name: getattr(base, f.name) for f in dataclasses.fields(L2.L2Config)}
    return L3Config(**kw, lora_lr=a.lora_lr, lora_weight_decay=a.lora_weight_decay, train_scene_proj=int(a.train_scene_proj), micro_batch=a.micro_batch, grad_ckpt=int(a.grad_ckpt),
                    state_every=a.state_every, unit_steps=a.unit_steps)


def check_config(cfg: L3Config) -> None:
    L2.check_config(cfg)
    if cfg.micro_batch < 1 or cfg.micro_batch > cfg.batch or cfg.lora_lr <= 0 or cfg.lora_weight_decay < 0:
        raise SystemExit("REFUSED: --micro-batch must be in [1, --batch]; --lora-lr > 0; --lora-weight-decay >= 0")
    if cfg.state_every < 0 or cfg.unit_steps < 0 or (cfg.unit_steps > 0 and cfg.state_every == 0):
        raise SystemExit("REFUSED: --state-every >= 0 and --unit-steps >= 0; a --unit-steps run needs --state-every > 0 (the unit ends by saving a state)")


# ============================================================================================ the trunk with gradient
def lora_modules(model) -> list:
    """[(qualified name, LoRALinear)] of the backbone in module order: the adapters SCORER-FT trained (Q and V of every block, rank = cfg.lora_rank)."""
    from model import LoRALinear
    return [(n, m) for n, m in model.backbone.named_modules() if isinstance(m, LoRALinear)]


def backbone_forward(bb, img, grad_ckpt: bool):
    """VitS16.forward (model.py:409-424), line for line, with each block optionally under torch.utils.checkpoint (recompute in the backward).  grad_ckpt=False IS bb(img)."""
    import torch
    if not grad_ckpt:
        return bb(img)
    from torch.utils.checkpoint import checkpoint
    B = img.shape[0]
    img = (img - bb.img_mean) / bb.img_std
    pe = bb.patch_embed(img)
    gh, gw = pe.shape[-2], pe.shape[-1]
    x = pe.flatten(2).transpose(1, 2)
    x = torch.cat([bb.cls_token.expand(B, -1, -1), bb.reg_token.expand(B, -1, -1), x], dim=1)
    rope = bb._rope(gh, gw, x.device, x.dtype)
    off = 1 + bb.N_DINOV3_REG
    for b in bb.blocks:
        x = checkpoint(b, x, rope, off, use_reentrant=False)
    x = bb.norm(x)
    return x[:, 1 + bb.N_DINOV3_REG:]


def trunk_ctx(model, img, calib=None, grad_ckpt: bool = False):
    """l2_common.trunk_visual_ctx (== REFe.forward's visual_ctx without the decoders) with the gradient kept: scene_proj(backbone(img) + pos3d)."""
    if img.dim() == 4:
        img = img.unsqueeze(1)
    B, N = img.shape[0], img.shape[1]
    if N != model.cfg.n_cameras:
        raise ValueError(f"the model is configured for {model.cfg.n_cameras} cameras, got {N}")
    tok = backbone_forward(model.backbone, img.reshape(B * N, *img.shape[2:]), grad_ckpt)
    visual = tok.reshape(B, N * tok.shape[1], tok.shape[2])
    visual = visual + model._pos3d(img, N, calib)
    return model.scene_proj(visual)


class Bank:
    """What `bind` swaps: the model's ORIGINAL adapters / scene_proj, kept so `unbind` restores C1 exactly (CTRL-FROZEN: trunk state sha256 before == after)."""

    def __init__(self, model):
        self.model = model
        self.mods = lora_modules(model)
        self.orig = [(m, m.A, m.B) for _, m in self.mods]
        self.orig_scene = model.scene_proj
        self.names = [n for n, _ in self.mods]


class Member:
    """ONE trained model: private LoRA tensors (A, B per adapter, from C1's), a private scorer copy, optionally a private scene_proj."""

    def __init__(self, model, bank: Bank, train_scene_proj: bool, device, shared_lora_from=None):
        import copy
        import torch
        self.torch, self.bank = torch, bank
        self.sc = C.ScorerCopy(model)
        self.sc.mods.to(device)
        if shared_lora_from is not None:                                                  # regression l3_lora_shared: the adapters are ALIASED across models (a CV leak)
            self.lora = shared_lora_from.lora
        else:
            self.lora = torch.nn.ParameterList()
            for _, m in bank.mods:
                for t in (m.A, m.B):
                    self.lora.append(torch.nn.Parameter(t.detach().clone().to(device), requires_grad=True))
        self.scene = copy.deepcopy(model.scene_proj).to(device) if train_scene_proj else None
        if self.scene is not None:
            for p in self.scene.parameters():
                p.requires_grad_(True)

    def bind(self):
        for i, (m, _, _) in enumerate(self.bank.orig):
            m.A, m.B = self.lora[2 * i], self.lora[2 * i + 1]
        if self.scene is not None:
            self.bank.model.scene_proj = self.scene

    def unbind(self):
        for m, A, B in self.bank.orig:
            m.A, m.B = A, B
        self.bank.model.scene_proj = self.bank.orig_scene

    def lora_params(self):
        return list(self.lora)

    def scene_params(self):
        return list(self.scene.parameters()) if self.scene is not None else []

    def all_params(self):
        return list(self.sc.parameters()) + self.lora_params() + self.scene_params()

    def state(self) -> dict:
        names = [f"{n}.{ab}" for n in self.bank.names for ab in ("A", "B")]
        return {"scorer": self.sc.state_dict(), "lora": {n: p.detach().clone().cpu() for n, p in zip(names, self.lora)},
                "scene_proj": ({k: v.detach().clone().cpu() for k, v in self.scene.state_dict().items()} if self.scene is not None else None)}

    def load_state(self, st: dict):
        names = [f"{n}.{ab}" for n in self.bank.names for ab in ("A", "B")]
        if set(st["lora"]) != set(names):
            raise SystemExit(f"REFUSED: checkpoint LoRA tensors {len(st['lora'])} != the model's {len(names)} (or different names)")
        with self.torch.no_grad():
            for n, p in zip(names, self.lora):
                p.copy_(st["lora"][n])
        self.sc.load_state_dict(st["scorer"])
        if (st["scene_proj"] is None) != (self.scene is None):
            raise SystemExit("REFUSED: checkpoint scene_proj presence != --train-scene-proj")
        if self.scene is not None:
            self.scene.load_state_dict(st["scene_proj"])


def fresh_member(model, bank: Bank, train_scene_proj, device) -> Member:
    return Member(model, bank, bool(train_scene_proj), device)


def trunk_grad_abs(model, member_ids=()) -> float:
    """Sum |grad| over every FROZEN trunk parameter (everything that is not one of the bound member's tensors).  The zero control: must read EXACTLY 0.0."""
    ids = set(member_ids)
    return float(sum(p.grad.abs().sum() for p in model.parameters() if id(p) not in ids and p.grad is not None))


# ============================================================================================ the trainer
class L3Trainer:
    """`model` = C1 (or a tiny REFe in tests).  Per arm and fold k a Member that updates only on tokens whose fold != k, plus a 'full' Member on every token.  `regress` = a gate regression arm."""

    def __init__(self, model, arms, *, lr, lora_lr, warmup, weight_decay, lora_weight_decay, gamma, micro_batch, grad_ckpt, train_scene_proj=0, n_folds=C.N_FOLDS, regress=None,
                 scorer_precision="fp32", trunk_precision="fp32", device="cpu"):
        import torch
        self.torch, self.model, self.arms, self.n_folds, self.regress = torch, model, tuple(arms), int(n_folds), regress
        self.device = torch.device(device)
        self.gamma = float(gamma) * (0.0 if regress == "l2_gamma_off" else 1.0)
        self.base_lr = float(lr) * (2.0 if regress == "l2_lr_drift" else 1.0)
        self.lora_lr = float(lora_lr) * (2.0 if regress == "l3_lora_lr_drift" else 1.0)
        self.warmup = 1 if regress == "l2_warmup_off" else int(warmup)
        self.wd = 0.0 if regress == "l2_wd_off" else float(weight_decay)
        self.lora_wd = float(lora_weight_decay) + (0.5 if regress == "l3_lora_wd_drift" else 0.0)
        self.train_scene_proj = int(train_scene_proj) if regress != "l3_scene_flag_ignored" else 0
        self.micro_batch = int(micro_batch)
        self.grad_ckpt = bool(grad_ckpt) and regress != "l3_ckpt_flag_ignored"
        self.scorer_precision, self.trunk_precision = scorer_precision, trunk_precision
        if regress == "l3_trunk_leak":                                                    # regression: the BASE trunk weights are armed (a leak the zero control must see)
            for p in model.parameters():
                p.requires_grad_(True)
        self.bank = Bank(model)
        self.keys = [L2.model_key(a, m) for a in self.arms for m in list(range(self.n_folds)) + ["full"]]
        self.members, self.opts = {}, {}
        first = None
        for k in self.keys:
            mb = Member(model, self.bank, bool(self.train_scene_proj), self.device, shared_lora_from=(first if regress == "l3_lora_shared" else None))
            first = first or mb
            self.members[k] = mb
            groups = [{"params": [p for n, p in mb.sc.named_parameters() if not (regress == "l2_row_dropped" and n.startswith("score_head.") and k.endswith("/f0"))],
                       "lr": self.base_lr, "weight_decay": self.wd, "name": "scorer", "base_lr": self.base_lr},
                      {"params": ([] if regress == "l3_lora_dropped" else mb.lora_params()), "lr": self.lora_lr, "weight_decay": self.lora_wd, "name": "lora", "base_lr": self.lora_lr}]
            if mb.scene is not None:
                groups.append({"params": mb.scene_params(), "lr": self.lora_lr, "weight_decay": self.lora_wd, "name": "scene", "base_lr": self.lora_lr})
            groups = [g for g in groups if g["params"]]
            self.opts[k] = torch.optim.AdamW(groups, betas=OPT["betas"], eps=OPT["eps"])
        self.n_updates = {k: 0 for k in self.keys}
        self.last = {}

    def _amp(self, kind: str):
        t = self.torch
        want = self.trunk_precision if kind == "trunk" else self.scorer_precision
        if want == "bf16" and self.device.type == "cuda":
            return t.autocast("cuda", dtype=t.bfloat16)
        return contextlib.nullcontext()

    def token_mask(self, key: str, tok_fold):
        m = key.split("/")[1]
        if m == "full" or self.regress == "l2_fold_leak":
            return self.torch.ones_like(tok_fold, dtype=self.torch.bool)
        return tok_fold != int(m[1:])

    def step(self, u: int, img, cal, props, Y_by_arm: dict, tok_fold, record: bool = True) -> dict:
        """One update of EVERY model.  img [B,4,3,H,W]; cal [B,4,16] or None; props [B,64,20,3]; Y_by_arm {arm: [B,64,6]}; tok_fold [B].  A model whose mask is empty skips the step."""
        torch = self.torch
        rec = {}
        for k in self.keys:
            arm = k.split("/")[0]
            idx = self.token_mask(k, tok_fold).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                rec[k] = {"n_tok": 0, "skipped": True}
                continue
            mb, opt = self.members[k], self.opts[k]
            mb.sc.train()
            opt.zero_grad(set_to_none=True)
            n_all = int(idx.numel())
            tsum, lsum = torch.zeros(len(TERMS), device=self.device), 0.0
            mb.bind()
            try:
                for c0 in range(0, n_all, self.micro_batch):
                    ch = idx[c0:c0 + self.micro_batch]
                    with self._amp("trunk"):
                        ctx = trunk_ctx(self.model, img[ch].to(self.device), None if cal is None else cal[ch].to(self.device), self.grad_ckpt)
                    ctx = ctx.float()
                    with self._amp("scorer"):
                        z = mb.sc(props[ch].to(self.device), ctx)
                    y = Y_by_arm[arm][ch].to(self.device)
                    if self.regress == "l2_ep_hard":
                        y = y.clone()
                        y[..., 2] = (y[..., 2] > 0.5).to(y.dtype)
                    terms = L2.qfocal_terms(z.float(), y, self.gamma)
                    w = len(ch) / n_all
                    loss_c = (terms[torch.tensor([0, 1, 2, 4, 5])].mean() if self.regress == "l3_term_dropped" else terms.mean()) * w   # L3_LOSS_LINE (the per-term loss)
                    loss_c.backward()
                    tsum += terms.detach() * w
                    lsum += float(loss_c.detach())
                member_ids = [id(p) for p in mb.all_params()]
                frozen_grad = trunk_grad_abs(self.model, member_ids)
                lr_scale = min(1.0, (u + 1) / self.warmup)
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * lr_scale
                if record:
                    sc_p, lo_p = list(mb.sc.parameters()), mb.lora_params()
                    head_w = dict(mb.sc.named_parameters())["score_head.weight"]
                    rec[k] = {"n_tok": n_all, "loss": lsum, **{TERMS[i]: float(tsum[i]) for i in range(len(TERMS))},
                              "grad_abs": float(sum(p.grad.abs().sum() for p in sc_p if p.grad is not None)),
                              "n_params_with_grad": int(sum(p.grad is not None for p in sc_p)),
                              "lora_grad_abs": float(sum(p.grad.abs().sum() for p in lo_p if p.grad is not None)),
                              "n_lora_with_grad": int(sum(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in lo_p)), "n_lora": len(lo_p),
                              "scene_grad_abs": float(sum(p.grad.abs().sum() for p in mb.scene_params() if p.grad is not None)),
                              "head_row_grad_abs": [float(head_w.grad[r].abs().sum()) if head_w.grad is not None else 0.0 for r in range(head_w.shape[0])],
                              "frozen_trunk_grad_abs": frozen_grad}
                    rec[k]["finite"] = bool(np.isfinite(rec[k]["loss"]) and np.isfinite(rec[k]["grad_abs"]) and np.isfinite(rec[k]["lora_grad_abs"]))
                opt.step()
            finally:
                mb.unbind()
            self.n_updates[k] += 1
        self.last = rec
        return rec

    def snapshot(self) -> dict:
        snap = {k: mb.state() for k, mb in self.members.items()}
        if self.regress == "l3_ckpt_lora_lost":                                           # regression: the saved checkpoint drops the adapters
            c1 = {f"{n}.{ab}": t.detach().cpu().clone() for n, (_, A, B) in zip(self.bank.names, self.bank.orig) for ab, t in (("A", A), ("B", B))}
            for k in snap:
                snap[k]["lora"] = dict(c1)
        return snap

    def zero_gradient_probe(self) -> dict:
        """ZG: every trainable parameter (scorer, LoRA, scene) of every model has a NON-ZERO exp_avg (Adam allocates state lazily: no entry = never received a gradient)."""
        out, bad = {}, []
        for k in self.keys:
            n_p = n_state = n_nonzero = 0
            mb = self.members[k]
            for n, p in list(mb.sc.named_parameters()) + [(f"lora.{i}", p) for i, p in enumerate(mb.lora_params())] + [(f"scene.{i}", p) for i, p in enumerate(mb.scene_params())]:
                n_p += 1
                st = self.opts[k].state.get(p)
                if st is not None and "exp_avg" in st:
                    n_state += 1
                    if float(st["exp_avg"].abs().sum()) > 0.0:
                        n_nonzero += 1
                    else:
                        bad.append(f"{k}:{n}")
                else:
                    bad.append(f"{k}:{n}")
            out[k] = {"n_params": n_p, "n_with_state": n_state, "n_exp_avg_nonzero": n_nonzero}
        return {"per_model": out, "all_nonzero": not bad, "zero_or_missing": bad[:20], "n_bad": len(bad)}


def reference_single_member(model, arm: str, m, *, steps: int, plan: list, get_inputs, Y_arm, tok_fold_all, pool_props, lr, lora_lr, warmup, weight_decay, lora_weight_decay, gamma,
                            micro_batch, grad_ckpt, train_scene_proj=0, device="cpu"):
    """CTRL-PASS (Level 3) reference: ONE member trained ALONE in its own trainer (own bank, own optimiser), written apart from L3Trainer.step's multi-member loop.  -> its Member.state()."""
    import torch
    keep_key = L2.model_key(arm, m)
    tr = L3Trainer(model, (arm,), lr=lr, lora_lr=lora_lr, warmup=warmup, weight_decay=weight_decay, lora_weight_decay=lora_weight_decay, gamma=gamma, micro_batch=micro_batch,
                   grad_ckpt=grad_ckpt, train_scene_proj=train_scene_proj, device=device)
    tr.keys = [keep_key]
    for k in list(tr.members):
        if k != keep_key:
            del tr.members[k], tr.opts[k], tr.n_updates[k]
    for u in range(steps):
        idx = np.asarray(plan[u])
        img, cal = get_inputs(idx)
        tr.step(u, img, cal, torch.from_numpy(pool_props[idx]), {arm: torch.from_numpy(Y_arm[idx])}, torch.from_numpy(tok_fold_all[idx]), record=False)
    return tr.members[keep_key].state()


# ============================================================================================ resumable state (PREREG_LEVEL3 sec 7: units of <= ~45 min under the pod GPU lock)
class RunControl:
    """The EFFECTIVE resume levers (what the run really uses; built.json records THESE, so G-DVB compares the argv to the object, not to itself).  A regression arm breaks one on purpose."""

    def __init__(self, state_every: int, unit_steps: int, regress=None):
        self.state_every = 0 if regress == "l3_state_every_ignored" else int(state_every)
        self.unit_steps = 0 if regress == "l3_unit_steps_ignored" else int(unit_steps)

    def stop_for(self, start: int, n_steps: int) -> int:
        return n_steps if self.unit_steps <= 0 else min(n_steps, start + self.unit_steps)

    def state_due(self, done: int, stop: int) -> bool:
        return (self.state_every > 0 or self.unit_steps > 0) and ((self.state_every > 0 and done % self.state_every == 0) or done == stop)


def argv_identity(argv: list) -> str:
    """sha256 of the argv WITHOUT --unit-steps (the unit length may differ between invocations; every other lever must not)."""
    out, skip = [], False
    for t in argv:
        if skip:
            skip = False
            continue
        if t == "--unit-steps":
            skip = True
            continue
        if t.startswith("--unit-steps="):
            continue
        out.append(t)
    return hashlib.sha256(json.dumps(out).encode()).hexdigest()


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def rng_snapshot() -> dict:
    import torch
    cuda = torch.cuda.get_rng_state_all() if (torch.cuda.is_available() and torch.cuda.is_initialized()) else None
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(), "cuda": cuda}


def rng_restore(st: dict) -> None:
    import torch
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def full_state(tr: "L3Trainer", step: int) -> dict:
    """EVERYTHING a resume needs: every model's trainable tensors (scorer, LoRA, scene_proj), every optimiser's state, the update counters, the RNGs.  The schedule step IS `step` (lr = f(step));
    the data order is a pure function of (n, batch, steps, seed) via batch_plan, so the sampler position IS `step`."""
    return {"format": STATE_FORMAT, "step": int(step), "members": {k: mb.state() for k, mb in tr.members.items()}, "opt": {k: o.state_dict() for k, o in tr.opts.items()},
            "n_updates": dict(tr.n_updates), "rng": rng_snapshot()}


def restore_full_state(tr: "L3Trainer", blob: dict, regress=None) -> int:
    if blob.get("format") != STATE_FORMAT or set(blob["members"]) != set(tr.members):
        raise SystemExit(f"REFUSED: the state is not an {STATE_FORMAT} state of these models")
    for k, mb in tr.members.items():
        mb.load_state(blob["members"][k])
        if regress != "l3_resume_opt_lost":
            tr.opts[k].load_state_dict(blob["opt"][k])
    tr.n_updates = {k: int(v) for k, v in blob["n_updates"].items()}
    if regress != "l3_resume_rng_lost":
        rng_restore(blob["rng"])
    return int(blob["step"])


def save_state(out: Path, step: int, tr: "L3Trainer", ident: str, trunk_sha: str, keep: int = 2) -> Path:
    """ATOMIC: payload to a .tmp, os.replace, THEN the manifest (tmp + os.replace) carrying its sha256.  A state without a manifest whose sha matches is not complete and is never read."""
    import torch
    sd = Path(out) / STATE_DIR
    sd.mkdir(parents=True, exist_ok=True)
    pt, tmp = sd / f"state_{step:05d}.pt", sd / f"state_{step:05d}.pt.tmp"
    torch.save({**full_state(tr, step), "argv_identity": ident, "trunk_state_sha256": trunk_sha}, tmp)
    with open(tmp, "rb+") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, pt)
    man = {"step": int(step), "sha256": _sha256_file(pt), "bytes": pt.stat().st_size, "argv_identity": ident, "trunk_state_sha256": trunk_sha, "format": STATE_FORMAT}
    mtmp = sd / f"state_{step:05d}.json.tmp"
    mtmp.write_text(json.dumps(man, indent=1), encoding="utf-8")
    os.replace(mtmp, sd / f"state_{step:05d}.json")
    done = sorted(int(p.stem.split("_")[1]) for p in sd.glob("state_*.json"))
    for old in done[:-keep]:                                                    # this run's own superseded states (the newest `keep` stay)
        for ext in (".json", ".pt"):
            (sd / f"state_{old:05d}{ext}").unlink(missing_ok=True)
    for t in sd.glob("*.tmp"):
        if t not in (tmp, mtmp):
            t.unlink(missing_ok=True)
    return pt


def latest_complete_state(out: Path, ident: str, trunk_sha: str):
    """-> (step, blob) of the newest COMPLETE state (manifest + payload sha256 verified), or None.  A complete state of ANOTHER argv / trunk is REFUSED, never silently skipped."""
    import torch
    sd = Path(out) / STATE_DIR
    if not sd.is_dir():
        return None
    for mf in sorted(sd.glob("state_*.json"), reverse=True):
        man = json.loads(mf.read_text(encoding="utf-8"))
        pt = mf.with_suffix(".pt")
        if not pt.is_file() or pt.stat().st_size != man["bytes"] or _sha256_file(pt) != man["sha256"]:
            print(f"RESUME: state step {man['step']} is INCOMPLETE or corrupt (sha256 mismatch): skipped", flush=True)
            continue
        if man["argv_identity"] != ident:
            raise SystemExit(f"REFUSED: the state at step {man['step']} was written under a different argv (identity {man['argv_identity'][:12]} != {ident[:12]}): a resume never changes a lever")
        if man["trunk_state_sha256"] != trunk_sha:
            raise SystemExit("REFUSED: the state was written over a different C1 trunk (state sha256 mismatch)")
        return int(man["step"]), torch.load(pt, map_location="cpu", weights_only=False)
    return None


def train_steps(tr: "L3Trainer", plan, get_inputs, props_t, Y_t, fold_t, start: int, stop: int, on_step) -> None:
    """Steps start..stop-1 of `plan` (decode of step u+1 overlaps step u).  on_step(u, rec, step_s) after each."""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    if start >= stop:
        return
    pre = ThreadPoolExecutor(max_workers=1)
    try:
        nxt = pre.submit(get_inputs, plan[start])
        for u in range(start, stop):
            ts = time.time()
            img, cal = nxt.result()
            if u + 1 < stop:
                nxt = pre.submit(get_inputs, plan[u + 1])
            idx = torch.from_numpy(np.asarray(plan[u]))
            rec = tr.step(u, img, cal, props_t[idx], {k: v[idx] for k, v in Y_t.items()}, fold_t[idx])
            on_step(u, rec, time.time() - ts)
    finally:
        pre.shutdown(wait=True)


# ============================================================================================ the run
def require_token(argv: list) -> dict:
    import gate_token as GT
    import l3_gate as LG
    tok = os.environ.get(TOKEN_ENV)
    if not tok:
        raise SystemExit(f"REFUSED: no launch-gate token ({TOKEN_ENV} unset). Run `launch_gate.py run --profile <refe_level3_s0 | refe_level3_s1 | refe_level3_red>` first (CLAUDE.md, PI 2026-09-26)")
    prof = LG.profile_name_for_argv(argv)
    key = GT.load_key(None, create=False)
    ok, reasons, info = GT.verify_token(tok, list(argv), HERE.parent, key=key, profile=prof, data_flags=LG.DATA_FLAGS)
    if not ok:
        raise SystemExit("REFUSED: the launch-gate token does not verify: " + " | ".join(r[:200] for r in reasons[:4]))
    return {"token": tok, "token_sha256": D.sha256_file(tok), "profile": prof, "binding": info.get("binding")}


def built_record(cfg: L3Config, tr: L3Trainer, pool, red_info: dict, trunk_sha: str, regress, dry: dict, ctl: "RunControl") -> dict:
    """built.json: what the BUILT objects hold (G-DVB compares each to its argv lever)."""
    k0 = tr.keys[0]
    g0 = tr.opts[k0].param_groups[0]
    by_name = lambda o, nm: next((g for g in o.param_groups if g["name"] == nm), None)          # noqa: E731
    mb0 = tr.members[k0]
    lora_rank = int(tr.bank.mods[0][1].A.shape[0])
    placement = sorted({n.rsplit(".", 1)[-1] for n in tr.bank.names})
    ids = [id(p) for mb in tr.members.values() for p in mb.lora_params()]
    base_trainable = sum(1 for p in tr.model.parameters() if p.requires_grad)
    return {"seed": cfg.seed, "arms": list(cfg.arms), "steps": cfg.steps, "batch": cfg.batch, "save_steps": list(cfg.save_steps), "gamma": tr.gamma, "warmup": tr.warmup,
            "lr": by_name(tr.opts[k0], "scorer")["lr"], "weight_decay": by_name(tr.opts[k0], "scorer")["weight_decay"], "betas": list(g0["betas"]), "eps": g0["eps"],
            "optimizer": type(tr.opts[k0]).__name__, "loss": LOSS_NAME, "live_terms": list(TERMS), "models": list(tr.keys), "n_models": len(tr.keys), "n_folds": tr.n_folds,
            "trainable_modules": list(C.SCORER_MODULES), "n_scorer_param_tensors": len(list(mb0.sc.parameters())), "n_trainable_params_per_model": int(sum(p.numel() for p in mb0.sc.parameters())),
            "n_params_in_optimizer_per_model": {k: int(sum(p.numel() for g in o.param_groups if g["name"] == "scorer" for p in g["params"])) for k, o in tr.opts.items()},
            "lora_lr": (by_name(tr.opts[k0], "lora") or {"lr": 0.0})["lr"], "lora_weight_decay": (by_name(tr.opts[k0], "lora") or {"weight_decay": 0.0})["weight_decay"],
            "train_scene_proj": int(mb0.scene is not None), "micro_batch": tr.micro_batch, "grad_ckpt": int(tr.grad_ckpt),
            "lora_rank": lora_rank, "lora_placement": placement, "n_lora_modules": len(tr.bank.mods), "backbone_depth": int(tr.model.cfg.depth), "n_lora_tensors_per_model": len(mb0.lora_params()),
            "n_lora_params_per_model": int(sum(p.numel() for p in mb0.lora_params())),
            "n_lora_params_in_optimizer_per_model": {k: int(sum(p.numel() for g in o.param_groups if g["name"] == "lora" for p in g["params"])) for k, o in tr.opts.items()},
            "n_scene_params_in_optimizer_per_model": {k: int(sum(p.numel() for g in o.param_groups if g["name"] == "scene" for p in g["params"])) for k, o in tr.opts.items()},
            "lora_tensors_shared_across_models": len(ids) != len(set(ids)), "base_trunk_params_requiring_grad": int(base_trainable),
            "red": red_info, "fold_of_log": {lg: int(f) for lg, f in sorted({(l, int(f)) for l, f in zip(pool.log, pool.fold)})},
            "n_train_tokens": int(pool.n), "n_logs": int(len(set(pool.log))), "trunk_state_sha256_before": trunk_sha, "trunk_precision": cfg.trunk_precision,
            "scorer_precision": cfg.scorer_precision, "tf32": cfg.tf32, "tf32_applied": C.read_tf32(), "calib": cfg.calib, "ckpt_sha256": cfg.ckpt_sha256, "arm": regress,
            "dry_rows": dry.get("rows"), "state_every": ctl.state_every, "unit_steps": ctl.unit_steps,
            "gate_mode": "build" if cfg.build_only else ("smoke" if cfg.smoke_steps else None), "format": FORMAT}


def save_blob(out: Path, step: int, snap: dict, argv: list, cfg_sha: str, regress):
    import torch
    if regress == "l2_ckpt_nondet":
        k0 = sorted(snap)[0]
        n0 = sorted(snap[k0]["scorer"])[0]
        snap[k0]["scorer"][n0] = snap[k0]["scorer"][n0] + float((time.time_ns() // 1000) % 997 + 1) * 1e-6
    torch.save({"step": step, "models": snap, "argv": list(argv), "ckpt_sha256": cfg_sha, "format": FORMAT}, out / "ckpt" / f"step{step:05d}.pt")


def run_train(argv: list) -> int:
    import torch
    a = build_train_parser().parse_args(argv)
    cfg = build_config(a)
    check_config(cfg)
    gate_mode = bool(cfg.smoke_steps or cfg.build_only)
    regress = os.environ.get(ARM_ENV) if gate_mode else None
    if regress is not None and regress not in REGRESSION_ARMS:
        raise SystemExit(f"REFUSED: unknown regression arm {regress!r}")
    if not gate_mode:
        if os.environ.get(ARM_ENV) or os.environ.get("L3_DRY_ROWS"):
            raise SystemExit("REFUSED: a regression arm / dry-rows switch is active: a training launch never runs under one")
        tok = require_token(argv)
    else:
        tok = None
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()) and (gate_mode or not (out / STATE_DIR).is_dir()):
        raise SystemExit(f"REFUSED: --out {out} is not empty (a run never writes over another; only a run's own {STATE_DIR}/ makes it resumable)")
    ctl = RunControl(cfg.state_every, cfg.unit_steps, regress)
    t0 = time.time()
    torch.set_num_threads(max(1, int(cfg.io_threads)))
    torch.manual_seed(cfg.seed)
    dev = torch.device(cfg.device)
    if regress == "l2_tf32_flipped":
        C.apply_tf32({"on": "off", "off": "on"}[cfg.tf32])
    elif regress != "l2_tf32_late":
        C.apply_tf32(cfg.tf32)
    pool = C.Pool(cfg.index, verify_sha=True)
    model, meta = C.load_c1(cfg.ckpt, cfg.ckpt_sha256, cfg.device)
    if regress == "l2_tf32_late":
        C.apply_tf32(cfg.tf32)
    trunk_sha = C.state_sha256(model)
    Y = pool.label_array()
    Yarm, red_info = {}, {}
    for arm in cfg.arms:
        if C.ARMS[arm]["red"]:
            Yarm[arm], perm, nfix = L2.red_labels(Y, cfg.red_seed, regress)
            red_info = {"arm": arm, "red_seed": cfg.red_seed, "n_fixed_points": nfix, "perm_sha256": C.sha256_bytes(perm.astype(np.int64).tobytes())}
        else:
            Yarm[arm] = Y
    tr = L3Trainer(model, cfg.arms, lr=cfg.lr, lora_lr=cfg.lora_lr, warmup=cfg.warmup, weight_decay=cfg.weight_decay, lora_weight_decay=cfg.lora_weight_decay, gamma=cfg.gamma,
                   micro_batch=cfg.micro_batch, grad_ckpt=cfg.grad_ckpt, train_scene_proj=cfg.train_scene_proj, regress=regress, scorer_precision=cfg.scorer_precision,
                   trunk_precision=cfg.trunk_precision, device=cfg.device)
    dry = {}
    n_dry = int(os.environ.get("L3_DRY_ROWS", "0")) if cfg.smoke_steps else 0                  # a CPU dry run on N tokens spread over the folds (never in a launch, never accepted by G-DVB)
    dry_rows = C.spread_rows(pool, n_dry) if n_dry else None
    if n_dry:
        dry = {"rows": [int(i) for i in dry_rows]}
    built = built_record(cfg, tr, pool, red_info, trunk_sha, regress, dry, ctl)
    (out / "built.json").write_text(json.dumps(built, indent=1), encoding="utf-8")
    if cfg.build_only:
        print("ZZL3_BUILD_OK", flush=True)
        return 0
    n_steps = cfg.smoke_steps if cfg.smoke_steps else cfg.steps
    save = sorted({s for s in cfg.save_steps if s <= n_steps} | ({n_steps} if cfg.smoke_steps else set()))
    plan = L2.batch_plan(pool.n, cfg.batch, n_steps, cfg.seed)
    if n_dry:                                                                                     # batches over the dry rows only
        sub = L2.batch_plan(len(dry_rows), min(cfg.batch, len(dry_rows)), n_steps, cfg.seed)
        plan = [dry_rows[b] for b in sub]
    get_inputs = L2.make_get_inputs(pool, (model.cfg.img_h, model.cfg.img_w), (C.CalibTable(cfg.calib_table) if cfg.calib == "table" else None), cfg.calib, cfg.io_threads)
    (out / "ckpt").mkdir(exist_ok=True)
    props_t, Y_t, fold_t = torch.from_numpy(pool.props), {k: torch.from_numpy(v) for k, v in Yarm.items()}, torch.from_numpy(pool.fold)
    ident = argv_identity(argv)
    start, resumed = 0, None
    if not gate_mode:
        resumed = latest_complete_state(out, ident, trunk_sha)
    if resumed is not None:
        start = restore_full_state(tr, resumed[1], regress)
        del resumed
        if not 0 <= start <= n_steps:
            raise SystemExit(f"REFUSED: the state's step {start} is outside 0..{n_steps}")
        print(f"RESUME from step {start}/{n_steps}", flush=True)
    stop = n_steps if gate_mode else ctl.stop_for(start, n_steps)
    if 0 in save and start == 0:
        save_blob(out, 0, tr.snapshot(), argv, cfg.ckpt_sha256, regress)
    mpath = out / "metrics.jsonl"
    keep = []
    if start > 0 and mpath.is_file():                                                             # a crash between a state and the next write may have left lines past the state: drop them
        keep = [ln for ln in mpath.read_text(encoding="utf-8").splitlines() if ln.strip() and json.loads(ln)["step"] <= start]
    mf = open(mpath, "w", encoding="utf-8")
    for ln in keep:
        mf.write(ln + "\n")
    peak = {"cuda_max_gb": 0.0}

    def on_step(u, rec, step_s):
        cuda_gb = float(torch.cuda.max_memory_allocated() / 2 ** 30) if dev.type == "cuda" else 0.0
        peak["cuda_max_gb"] = max(peak["cuda_max_gb"], cuda_gb)
        mf.write(json.dumps({"step": u + 1, "models": rec, "trunk_grad_abs": max(r.get("frozen_trunk_grad_abs", 0.0) for r in rec.values()), "step_s": round(step_s, 3), "cuda_max_gb": cuda_gb}) + "\n")
        if not all(r.get("finite", True) for r in rec.values()):
            mf.close()
            raise SystemExit(f"FAILED: non-finite loss or gradient at step {u + 1}")
        if (u + 1) in save:
            save_blob(out, u + 1, tr.snapshot(), argv, cfg.ckpt_sha256, regress)
        if (u + 1) % 10 == 0 or cfg.smoke_steps or (u + 1) == stop:
            mf.flush()
            print(f"step {u + 1}/{n_steps} {time.time() - t0:.0f}s", flush=True)
        if not gate_mode and ctl.state_due(u + 1, stop):
            mf.flush()
            save_state(out, u + 1, tr, ident, trunk_sha)

    train_steps(tr, plan, get_inputs, props_t, Y_t, fold_t, start, stop, on_step)
    mf.close()
    if stop < n_steps:                                                                            # a UNIT ended: the full state is saved, the next invocation resumes
        (out / "unit_status.json").write_text(json.dumps({"step": stop, "n_steps": n_steps, "complete": False, "seconds": round(time.time() - t0, 1)}), encoding="utf-8")
        print(f"ZZL3_UNIT_DONE step {stop}/{n_steps} ({time.time() - t0:.1f} s)", flush=True)
        return 0
    if cfg.smoke_steps:
        (out / "probe.json").write_text(json.dumps(smoke_probe(model, tr, pool, get_inputs, out, n_steps, regress, dev, cfg, dry_rows), indent=1), encoding="utf-8")
    zg = tr.zero_gradient_probe()
    trunk_after = C.state_sha256(model)
    trunk_ids = {id(p) for p in model.parameters()}
    frozen = {"trunk_state_sha256_before": trunk_sha, "trunk_state_sha256_after": trunk_after, "unchanged": trunk_sha == trunk_after,
              "trunk_params_requiring_grad": int(sum(p.requires_grad for p in model.parameters())),
              "optimizer_param_ids_in_trunk": int(sum(id(p) in trunk_ids for o in tr.opts.values() for g in o.param_groups for p in g["params"]))}
    (out / "ctrl_frozen.json").write_text(json.dumps({"frozen": frozen, "zg": zg}, indent=1), encoding="utf-8")
    (out / "run.json").write_text(json.dumps({"argv": list(argv), "built": built, "seconds": round(time.time() - t0, 1), "token": tok, "n_updates": tr.n_updates, "red": red_info, "peak": peak,
                                              "resumed_from": start, "evidence": "MEASURED (this run)"}, indent=1, default=str), encoding="utf-8")
    (out / "unit_status.json").write_text(json.dumps({"step": n_steps, "n_steps": n_steps, "complete": True}), encoding="utf-8")
    print(f"ZZL3_TRAIN_DONE steps {n_steps} unchanged={frozen['unchanged']} zg_all_nonzero={zg['all_nonzero']} ({time.time() - t0:.1f} s)", flush=True)
    return 0


def smoke_probe(model, tr: L3Trainer, pool, get_inputs, out: Path, n_steps: int, regress, dev, cfg: L3Config, dry_rows) -> dict:
    """G-EVAL / G-CKPT evidence (smoke only): (a) every model's saved step-`n_steps` checkpoint, loaded the way the OOF scorer loads it, has scorer AND LoRA tensors EXACTLY equal to the in-memory
    model's; (b) the saved STEP-0 checkpoint IS C1 (scorer exactly C1's, LoRA exactly C1's adapters); (c) on 1 token, 2 models: logits through the loaded checkpoint == through the in-memory model
    (float rounding), and the step-0 member reproduces C1's own score_trajectories.  `l2_eval_loads_c1` = the loader ignores the saved file."""
    import torch
    idx = np.asarray(dry_rows[:1]) if dry_rows is not None else np.arange(1)
    img, cal = get_inputs(idx)
    props = torch.from_numpy(pool.props[idx]).to(dev)
    ck_n = torch.load(out / "ckpt" / f"step{n_steps:05d}.pt", map_location="cpu", weights_only=False)["models"]
    ck_0 = torch.load(out / "ckpt" / "step00000.pt", map_location="cpu", weights_only=False)["models"]
    bank = tr.bank
    c1_scorer = C.ScorerCopy(model).state_dict()
    c1_lora = {f"{n}.{ab}": t.detach().cpu() for (n, m), (_, A, B) in zip(bank.mods, bank.orig) for ab, t in (("A", A), ("B", B))}
    pm = pc = pl = plc = 0.0
    for k in tr.keys:
        mem, ld = tr.members[k], fresh_member(model, bank, cfg.train_scene_proj, dev)
        if regress != "l2_eval_loads_c1":
            ld.load_state(ck_n[k])
        m0 = fresh_member(model, bank, cfg.train_scene_proj, dev)
        m0.load_state(ck_0[k])
        sm, sl, s0 = mem.sc.state_dict(), ld.sc.state_dict(), m0.sc.state_dict()
        pm = max(pm, max(float((sm[n].cpu() - sl[n].cpu()).abs().max()) for n in sm))
        pc = max(pc, max(float((s0[n].cpu() - c1_scorer[n].cpu()).abs().max()) for n in s0))
        lm = mem.state()["lora"]
        ll = ld.state()["lora"]
        l0 = m0.state()["lora"]
        pl = max(pl, max(float((lm[n] - ll[n]).abs().max()) for n in lm))
        plc = max(plc, max(float((l0[n] - c1_lora[n]).abs().max()) for n in l0))
    lm_, lc_ = 0.0, 0.0
    ks = [tr.keys[0], tr.keys[-1]]
    with torch.no_grad():
        ref_ctx = C.trunk_visual_ctx(model, img.to(dev), None if cal is None else cal.to(dev)).float()
        ref = model.score_trajectories(props, ref_ctx)
        for k in ks:
            ld = fresh_member(model, bank, cfg.train_scene_proj, dev)
            ld.load_state(ck_n[k] if regress != "l2_eval_loads_c1" else ck_0[k])
            m0 = fresh_member(model, bank, cfg.train_scene_proj, dev)
            m0.load_state(ck_0[k])
            for mb, name in ((tr.members[k], "mem"), (ld, "ld"), (m0, "m0")):
                mb.bind()
                c = trunk_ctx(model, img.to(dev), None if cal is None else cal.to(dev), False).float()
                z = mb.sc(props, c)
                mb.unbind()
                if name == "mem":
                    zm = z
                elif name == "ld":
                    lm_ = max(lm_, float((zm - z).abs().max()))
                else:
                    lc_ = max(lc_, float((z - ref).abs().max()))
    return {"n_models": len(tr.keys), "max_abs_param_loaded_vs_memory": pm, "max_abs_param_step0_vs_c1": pc, "max_abs_lora_loaded_vs_memory": pl, "max_abs_lora_step0_vs_c1": plc,
            "max_abs_logit_loaded_vs_memory": lm_, "max_abs_logit_step0_vs_c1": lc_, "tokens": int(len(idx)), "step": n_steps}


# ============================================================================================ OOF scoring (every saved step, each token by its own fold model THROUGH ITS OWN LoRA TRUNK)
def oof_arrays(model, pool, runs: list, get_inputs, *, oof_batch, device, trunk_precision, scorer_precision, out, steps_wanted):
    """For every saved step of every run: the token's OWN fold model (its LoRA + scorer) scores its 64 proposals -> out/oof_<arm>_step<S>.npy [N,64,6] float32 (the l2_cv.py input, same names).
    Decode once per (step, token batch) and score every arm's fold model on it.  A step whose every model IS C1 (step 0) is computed ONCE with C1 itself and copied to every arm."""
    import torch
    dev = torch.device(device)
    bank = Bank(model)
    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    amp_t = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if (trunk_precision == "bf16" and dev.type == "cuda") else None
    amp_s = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if (scorer_precision == "bf16" and dev.type == "cuda") else None
    props_t = torch.from_numpy(pool.props)
    c1_sc = C.ScorerCopy(model)
    c1_sc.mods.to(dev)
    c1_sc.eval()
    files = sorted((s, Path(r) / "ckpt" / f"step{s:05d}.pt") for r in runs for s in steps_wanted if (Path(r) / "ckpt" / f"step{s:05d}.pt").is_file())
    seen = {s for s, _ in files}
    if not files or set(steps_wanted) - seen:
        raise SystemExit(f"REFUSED: --oof-steps {sorted(set(steps_wanted) - seen)} have no checkpoint in --runs")
    mm, arms_seen, step0_done = {}, set(), False
    fold_idx = {f: np.where(pool.fold == f)[0] for f in range(C.N_FOLDS)}

    def batches(idx):
        for b0 in range(0, len(idx), oof_batch):
            yield idx[b0:b0 + oof_batch]

    for s_, f in files:
        blob = torch.load(f, map_location="cpu", weights_only=False)
        if blob.get("format") != FORMAT:
            raise SystemExit(f"REFUSED: {f} is not an {FORMAT} checkpoint")
        members = {}
        for k, st in blob["models"].items():
            arm, m = k.split("/")
            if m == "full":
                continue
            mb = Member(model, bank, st["scene_proj"] is not None, dev)
            mb.load_state(st)
            members[(arm, int(m[1:]))] = mb
            arms_seen.add(arm)
        arms = sorted({a for a, _ in members})
        for a_ in arms:
            if (a_, s_) not in mm:
                mm[(a_, s_)] = np.lib.format.open_memmap(outp / f"oof_{a_}_step{s_:05d}.npy", mode="w+", dtype=np.float32, shape=(pool.n, C.N_PROP, C.N_OUT))
        identity = s_ == 0 and all(_is_c1(mb, bank, c1_sc) for mb in members.values())
        for fold in range(C.N_FOLDS):
            for idx in batches(fold_idx[fold]):
                if len(idx) == 0:
                    continue
                img, cal = get_inputs(idx)
                it, ct = img.to(dev), (None if cal is None else cal.to(dev))
                pr = props_t[idx].to(dev)
                todo = [("C1", None)] if identity else [(a_, members[(a_, fold)]) for a_ in arms if (a_, fold) in members]
                for a_, mb in todo:
                    with torch.no_grad():
                        if mb is not None:
                            mb.bind()
                        with (amp_t() if amp_t else contextlib.nullcontext()):
                            ctx = trunk_ctx(model, it, ct, False)
                        ctx = ctx.float()
                        with (amp_s() if amp_s else contextlib.nullcontext()):
                            z = (mb.sc if mb is not None else c1_sc)(pr, ctx)
                        if mb is not None:
                            mb.unbind()
                    z = z.float().cpu().numpy()
                    for tgt in (arms if identity else [a_]):
                        mm[(tgt, s_)][idx] = z
        for v in mm.values():
            v.flush()
        del blob, members
    meta = {"arms": sorted(arms_seen), "steps": sorted(seen), "n": int(pool.n), "tokens_sha256": C.sha256_bytes("\n".join(pool.token.tolist()).encode()), "trunk_precision": trunk_precision,
            "scorer_precision": scorer_precision, "format": FORMAT}
    (outp / "oof_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def _is_c1(mb: Member, bank: Bank, c1_sc) -> bool:
    import torch
    lora_eq = all(torch.equal(p.detach().cpu(), t.detach().cpu()) for p, t in zip(mb.lora_params(), [x for _, A, B in bank.orig for x in (A, B)]))
    sc_eq = all(torch.equal(a.detach().cpu(), b.detach().cpu()) for (_, a), (_, b) in zip(mb.sc.named_parameters(), c1_sc.named_parameters()))
    return bool(lora_eq and sc_eq and mb.scene is None)


def run_oof(argv: list) -> int:
    import torch
    a = build_oof_parser().parse_args(argv)
    torch.set_num_threads(max(1, int(a.io_threads)))
    tf32_applied = C.apply_tf32(a.tf32)
    pool = C.Pool(a.index, verify_sha=True)
    model, _ = C.load_c1(a.ckpt, a.ckpt_sha256, a.device)
    before = C.state_sha256(model)
    get_inputs = L2.make_get_inputs(pool, (model.cfg.img_h, model.cfg.img_w), (C.CalibTable(a.calib_table) if a.calib == "table" else None), a.calib, a.io_threads)
    meta = oof_arrays(model, pool, a.runs.split(","), get_inputs, oof_batch=a.oof_batch, device=a.device, trunk_precision=a.trunk_precision, scorer_precision=a.scorer_precision, out=a.out,
                      steps_wanted=set(L2._ints(a.oof_steps)))
    meta["trunk_unchanged"] = before == C.state_sha256(model)
    meta["tf32"], meta["tf32_applied"], meta["oof_batch"] = a.tf32, tf32_applied, a.oof_batch
    (Path(a.out) / "oof_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("ZZL3_OOF_DONE", json.dumps({k: meta[k] for k in ("arms", "steps", "n", "trunk_unchanged")}), flush=True)
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        build_train_parser().parse_args(["--help"])
    return run_oof(argv[1:]) if argv[0] == "oof" else run_train(argv)


if __name__ == "__main__":
    sys.exit(main())
