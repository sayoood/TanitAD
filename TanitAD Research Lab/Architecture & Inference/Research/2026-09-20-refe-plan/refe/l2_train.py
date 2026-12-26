#!/usr/bin/env python3
"""LEVEL 2 trainer (PREREG_LEVEL2.md sections 3-4).  Re-trains C1's scorer stack (score_q_mlp, score_dec, score_head; initialised from C1) on C1's FROZEN trunk's `visual_ctx`
[7,680, 256] with the per-term quality focal loss on the TRACKED labels.  ONE frozen-trunk pass per batch feeds every scorer copy:  per arm, 5 fold models (each trains only on the
tokens of the OTHER four folds: a mask) + 1 full-pool model.  3 arms: s0 (seed 0), s1 (seed 1 = data order), red (seed 0, label sets replaced by a Sattolo derangement, seed 20261127).

THE BATCH ORDER IS PER SEED, so one invocation serves the arms that share a seed:  `--seed 0 --arms s0,red`  and  `--seed 1 --arms s1`  (two trunk passes in all, not one: s1's data order
differs, and one trunk batch cannot be both).  Every flag is REQUIRED: there is no silent default (the refcv5-v2 class: a declared lever whose default switches it off).

    python l2_train.py         --index <index_l2.csv> --ckpt <C1 model_final.pt> --ckpt-sha256 <sha> --calib-table <calib_table_564.json> --calib table --out <new dir>
                               --seed 0 --arms s0,red --steps 2000 --lr 5e-5 --warmup 50 --weight-decay 0.01 --batch 8 --gamma 2.0 --save-steps 0,250,500,1000,2000
                               --red-seed 20261127 --trunk-precision bf16 --scorer-precision fp32 --io-threads 6 --device cuda
    python l2_train.py oof     --runs <run0>,<run1> --index ... --ckpt ... --ckpt-sha256 ... --calib-table ... --calib table --oof-batch 8 --oof-steps 0,250,500,1000,2000 --trunk-precision bf16 --scorer-precision fp32 --io-threads 6 --device cuda --out <new dir>
    gate-only (forbidden in a launch):  train ... --build-only | --smoke-steps N      (TANITAD_GATE_ARM = the gate's deliberate-regression arm, honoured ONLY there)

A real `train` run is REFUSED unless TANITAD_L2_GATE_TOKEN names a PASS token that verifies for this exact argv (CLAUDE.md, PI 2026-09-26).  This file never mints one.
NO GPU is used unless --device cuda is passed.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l2_common as C  # noqa: E402
import numpy as np  # noqa: E402

D = C.D
ARM_ENV = "TANITAD_GATE_ARM"
TOKEN_ENV = "TANITAD_L2_GATE_TOKEN"
LOSS_NAME = "qfocal"
# A LAUNCH is resumable after a crash or a PC restart (2026-12-13: a restart killed L2_BCE at step 809 of 2,000): every STATE_EVERY steps the full state (scorers, optimisers, counters, RNGs; ssp_train.save_state,
# atomic) goes to <out>/state, and the SAME argv on the same C1 and GPU model continues from it.  Not a lever: a resumed run equals a straight one bit for bit (test_l2_gate.py).  Smoke and build runs write no state.
STATE_EVERY = 50
OPT = {"name": "AdamW", "betas": (0.9, 0.999), "eps": 1e-8}            # registered (PREREG 3); only lr / weight decay / warmup are flags
TERMS = ("qfl_nc", "qfl_dac", "qfl_ep", "qfl_ttc", "qfl_c", "qfl_ddc")      # one term per output row of C1's score_head, in row order; equal weights, loss = their mean
# the gate's deliberate-regression arms (each must make the gate / the test FAIL); honoured only in gate mode
REGRESSION_ARMS = ("l2_fold_leak", "l2_trunk_leak", "l2_row_dropped", "l2_lr_drift", "l2_warmup_off", "l2_red_identity", "l2_wd_off", "l2_gamma_off", "l2_gamma_on", "l2_ep_hard", "l2_ckpt_nondet", "l2_eval_loads_c1", "l2_tf32_flipped", "l2_tf32_late")


@dataclasses.dataclass(slots=True)
class L2Config:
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
    warmup: int
    weight_decay: float
    batch: int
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


def _ints(s) -> tuple:
    return tuple(int(x) for x in str(s).split(",") if x.strip() != "")


def build_train_parser() -> argparse.ArgumentParser:
    """The TRAIN flags (also the argv the launch gate binds: no sub-command token).  Every one is REQUIRED except the two gate-only switches."""
    t = argparse.ArgumentParser(prog="l2_train.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag, kw in (("--index", {}), ("--ckpt", {}), ("--ckpt-sha256", {}), ("--calib-table", {}), ("--out", {}), ("--arms", {}), ("--save-steps", {}), ("--trunk-precision", {"choices": ("bf16", "fp32")}),
                     ("--scorer-precision", {"choices": ("bf16", "fp32")}), ("--device", {}), ("--calib", {"choices": ("table", "baked")}),
                     ("--tf32", {"choices": C.TF32_MODES})):
        t.add_argument(flag, required=True, **kw)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--steps", type=int, required=True)
    t.add_argument("--lr", type=float, required=True)
    t.add_argument("--warmup", type=int, required=True)
    t.add_argument("--weight-decay", type=float, required=True)
    t.add_argument("--batch", type=int, required=True, help="tokens per step (each with all 64 proposals)")
    t.add_argument("--gamma", type=float, required=True, help="the quality-focal exponent")
    t.add_argument("--red-seed", type=int, required=True, help="the Sattolo derangement seed of the red arm (PREREG 3: 20261127)")
    t.add_argument("--io-threads", type=int, required=True)
    t.add_argument("--smoke-steps", type=int, default=0, help="GATE ONLY (forbidden in a launch)")
    t.add_argument("--build-only", action="store_true", help="GATE ONLY (forbidden in a launch)")
    return t


def build_oof_parser() -> argparse.ArgumentParser:
    o = argparse.ArgumentParser(prog="l2_train.py oof", description="OOF scoring: ONE trunk pass, every saved step of every run, each token scored by its own fold model")
    for flag, kw in (("--runs", {}), ("--index", {}), ("--ckpt", {}), ("--ckpt-sha256", {}), ("--calib-table", {}), ("--out", {}), ("--trunk-precision", {"choices": ("bf16", "fp32")}),
                     ("--scorer-precision", {"choices": ("bf16", "fp32")}), ("--device", {}), ("--calib", {"choices": ("table", "baked")}),
                     ("--tf32", {"choices": C.TF32_MODES})):
        o.add_argument(flag, required=True, **kw)
    o.add_argument("--oof-batch", type=int, required=True)
    o.add_argument("--io-threads", type=int, required=True)
    o.add_argument("--oof-steps", required=True, help="the saved steps to score in THIS pass, e.g. 0,250,500,1000,2000 (all five in one trunk pass if memory allows; fewer per pass otherwise)")
    return o


def build_parser() -> argparse.ArgumentParser:           # kept for callers that want the train parser
    return build_train_parser()


def build_config(a) -> L2Config:
    return L2Config(index=a.index, ckpt=a.ckpt, ckpt_sha256=a.ckpt_sha256, calib_table=a.calib_table, calib=a.calib, out=a.out, seed=a.seed, arms=tuple(x for x in a.arms.split(",") if x),
                    steps=a.steps, lr=a.lr, warmup=a.warmup, weight_decay=a.weight_decay, batch=a.batch, gamma=a.gamma, save_steps=_ints(a.save_steps), red_seed=a.red_seed,
                    trunk_precision=a.trunk_precision, scorer_precision=a.scorer_precision, tf32=a.tf32, io_threads=a.io_threads, device=a.device, smoke_steps=a.smoke_steps, build_only=bool(a.build_only))


def check_config(cfg: L2Config) -> None:
    """The registered values of PREREG_LEVEL2 section 3 that a launch may not move are checked by the GATE (G-DVB profile); here only what makes the run MEANINGLESS is refused."""
    if not cfg.arms or any(x not in C.ARMS for x in cfg.arms) or len(set(cfg.arms)) != len(cfg.arms):
        raise SystemExit(f"REFUSED: --arms {cfg.arms}: each of {sorted(C.ARMS)} at most once")
    bad = [x for x in cfg.arms if C.ARMS[x]["seed"] != cfg.seed]
    if bad:
        raise SystemExit(f"REFUSED: arm(s) {bad} are registered with seed {[C.ARMS[x]['seed'] for x in bad]}, this run has --seed {cfg.seed} (one invocation = one data order; PREREG 3)")
    if 0 not in cfg.save_steps:
        raise SystemExit("REFUSED: --save-steps must include 0 (C1's own scorer: CTRL-STEP0 and the cv5m reference column)")
    if cfg.batch < 1 or cfg.steps < 1 or cfg.warmup < 1 or cfg.lr <= 0 or cfg.gamma < 0:
        raise SystemExit("REFUSED: non-positive batch / steps / warmup / lr")
    if cfg.smoke_steps < 0:
        raise SystemExit("REFUSED: --smoke-steps < 0")


# ============================================================================================ loss, schedule, order
def qfocal_terms(z, y, gamma: float):
    """The DATA-SCALE form (safehead_train.qfocal_terms), by import: mean over (token, proposal) of |y - sigmoid(z)|^gamma * BCE(z, y), per output row.  [B,64,6] -> [6].
    Soft labels (tr_ep, and the 0.5 of tr_nc / tr_ddc) are the quality form."""
    import safehead_train as ST
    return ST.qfocal_terms(z, y, gamma)


def lr_at(u: int, lr: float, warmup: int) -> float:
    """PREREG 3: linear warmup over `warmup` steps, then constant.  u = 0-based step index (step 1 has lr * 1/warmup)."""
    return lr * min(1.0, (u + 1) / warmup)


def batch_plan(n: int, batch: int, steps: int, seed: int) -> list:
    """The shared token order: epochs of a seeded permutation (the parent fit's recipe), `steps` batches of `batch` tokens (a short tail is dropped, a new permutation starts)."""
    if n < batch:
        raise ValueError(f"{n} tokens < batch {batch}")
    rng = np.random.default_rng(seed)
    order, pos, out = rng.permutation(n), 0, []
    for _ in range(steps):
        if pos + batch > n:
            order, pos = rng.permutation(n), 0
        out.append(order[pos:pos + batch].copy())
        pos += batch
    return out


def model_key(arm: str, m) -> str:
    return f"{arm}/full" if m == "full" else f"{arm}/f{int(m)}"


def red_labels(Y: np.ndarray, red_seed: int, arm_regress=None) -> tuple:
    """CTRL-RED: every token's label set replaced by another token's through a Sattolo derangement.  -> (Y_red, perm, n_fixed_points)."""
    perm = np.arange(len(Y)) if arm_regress == "l2_red_identity" else C.sattolo(len(Y), red_seed)
    return Y[perm], perm, int((perm == np.arange(len(Y))).sum())


# ============================================================================================ the trainer (N scorer copies, one trunk pass)
class L2Trainer:
    """`model` = C1 (or a tiny REFe in tests).  For every arm and every fold k a scorer copy that updates only on tokens whose fold != k, plus a 'full' copy that updates on every token.
    `regress` = the gate's deliberate-regression arm (None in a launch)."""

    def __init__(self, model, arms, *, lr, warmup, weight_decay, gamma, n_folds=C.N_FOLDS, regress=None, scorer_precision="fp32", device="cpu"):
        import torch
        self.torch, self.arms, self.n_folds, self.regress = torch, tuple(arms), int(n_folds), regress
        self.device = torch.device(device)
        self.gamma = 2.0 if regress == "l2_gamma_on" else float(gamma) * (0.0 if regress == "l2_gamma_off" else 1.0)      # l2_gamma_on (REFe-BCE): the focal exponent is BUILT at 2.0 whatever --gamma says (the mirror of l2_gamma_off, which is a no-op at gamma 0)
        self.base_lr = float(lr) * (2.0 if regress == "l2_lr_drift" else 1.0)
        self.warmup = 1 if regress == "l2_warmup_off" else int(warmup)
        self.wd = 0.0 if regress == "l2_wd_off" else float(weight_decay)
        self.scorer_precision = scorer_precision
        self.keys = [model_key(a, m) for a in self.arms for m in list(range(self.n_folds)) + ["full"]]
        self.scorers, self.opts = {}, {}
        for k in self.keys:
            sc = C.ScorerCopy(model)
            self.scorers[k] = sc
            sc.mods.to(self.device)
            params = [p for n, p in sc.named_parameters() if not (regress == "l2_row_dropped" and n.startswith("score_head.") and k.endswith("/f0"))]
            self.opts[k] = torch.optim.AdamW(params, lr=self.base_lr, betas=OPT["betas"], eps=OPT["eps"], weight_decay=self.wd)
        self.n_updates = {k: 0 for k in self.keys}
        self.last = {}

    def _amp(self):
        t = self.torch
        if self.scorer_precision == "bf16" and self.device.type == "cuda":
            return t.autocast("cuda", dtype=t.bfloat16)
        import contextlib
        return contextlib.nullcontext()

    def token_mask(self, key: str, tok_fold):
        """bool [B]: the tokens this model may learn from.  fold model k: fold != k.  full: all.  (regression l2_fold_leak: a fold model ALSO trains on its held-out fold.)"""
        m = key.split("/")[1]
        if m == "full" or self.regress == "l2_fold_leak":
            return self.torch.ones_like(tok_fold, dtype=self.torch.bool)
        return tok_fold != int(m[1:])

    def step(self, u: int, ctx, props, Y_by_arm: dict, tok_fold, record: bool = True) -> dict:
        """One update of EVERY model.  ctx [B,P,256] detached float32; props [B,64,20,3]; Y_by_arm {arm: [B,64,6]}; tok_fold [B] long.  A model whose mask is empty skips the step (no update)."""
        torch = self.torch
        assert self.regress == "l2_trunk_leak" or not ctx.requires_grad, "the trunk context must be detached (CTRL-FROZEN)"
        rec = {}
        for k in self.keys:
            arm = k.split("/")[0]
            idx = self.token_mask(k, tok_fold).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                rec[k] = {"n_tok": 0, "skipped": True}
                continue
            sc, opt = self.scorers[k], self.opts[k]
            sc.train()
            with self._amp():
                z = sc(props[idx], ctx[idx])
            y = Y_by_arm[arm][idx]
            if self.regress == "l2_ep_hard":                                     # regression: EP's soft target is binarised (the EP term then fits a different label)
                y = y.clone()
                y[..., 2] = (y[..., 2] > 0.5).to(y.dtype)
            terms = qfocal_terms(z.float(), y, self.gamma)
            loss = terms.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward(retain_graph=(self.regress == "l2_trunk_leak"))      # (the regression keeps the shared trunk graph alive across models)
            lr = self.base_lr * min(1.0, (u + 1) / self.warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            if record:
                rec[k] = {"n_tok": int(idx.numel()), "loss": float(loss.detach()), **{TERMS[i]: float(terms[i].detach()) for i in range(len(TERMS))},
                          "grad_abs": float(sum(p.grad.abs().sum() for p in sc.parameters() if p.grad is not None)),
                          "n_params_with_grad": int(sum(p.grad is not None for p in sc.parameters()))}
                rec[k]["finite"] = bool(np.isfinite(rec[k]["loss"]) and np.isfinite(rec[k]["grad_abs"]))
            opt.step()
            self.n_updates[k] += 1
        self.last = rec
        return rec

    def snapshot(self) -> dict:
        return {k: sc.state_dict() for k, sc in self.scorers.items()}

    def zero_gradient_probe(self) -> dict:
        """ZG: every trainable parameter of every model has a NON-ZERO exp_avg (Adam allocates state lazily: no entry = never received a gradient)."""
        out, bad = {}, []
        for k in self.keys:
            n_p = n_state = n_nonzero = 0
            for n, p in self.scorers[k].named_parameters():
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


def shared_step(model, tr: L2Trainer, u: int, img, cal, props_b, Y_b: dict, fold_b, *, device, trunk_autocast=None, regress=None, record: bool = True) -> dict:
    """ONE shared step: the frozen trunk's `visual_ctx` once (no_grad, detached, float32), then every scorer copy updates on its own tokens.  The loop of run_train and of the controls."""
    import contextlib
    import torch
    with torch.no_grad(), (trunk_autocast() if trunk_autocast else contextlib.nullcontext()):
        ctx = C.trunk_visual_ctx(model, img.to(device), None if cal is None else cal.to(device))
    ctx = ctx.float().detach()
    if regress == "l2_trunk_leak":                                                                   # deliberate regression: the trunk context stays attached, the trunk is armed
        for p in model.parameters():
            p.requires_grad_(True)
        ctx = C.trunk_visual_ctx(model, img.to(device), None if cal is None else cal.to(device)).float()
    return tr.step(u, ctx, props_b.to(device), {k: v.to(device) for k, v in Y_b.items()}, fold_b.to(device), record=record)


def trunk_grad_abs(model) -> float:
    return float(sum(p.grad.abs().sum() for p in model.parameters() if p.grad is not None))


def reference_single_run(model, arm: str, m, *, steps: int, plan: list, get_inputs, Y_arm, tok_fold_all, pool_props, lr, warmup, weight_decay, gamma, scorer_precision="fp32", device="cpu"):
    """CTRL-PASS reference: ONE model trained ALONE (its own trunk pass per step, its own optimiser), written independently of L2Trainer's loop.  Returns its state_dict after `steps` steps.
    `get_inputs(idx)` -> (img, calib); the trunk runs here, not in the caller."""
    import torch
    sc = C.ScorerCopy(model)
    sc.mods.to(device)
    opt = torch.optim.AdamW(list(sc.parameters()), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay)
    for u in range(steps):
        idx = np.asarray(plan[u])
        img, cal = get_inputs(idx)
        with torch.no_grad():
            ctx = C.trunk_visual_ctx(model, img.to(device), None if cal is None else cal.to(device)).float().detach()
        fold = tok_fold_all[idx]
        keep = np.ones(len(idx), bool) if m == "full" else (fold != int(m))
        if not keep.any():
            continue
        sel = torch.from_numpy(np.where(keep)[0])
        z = sc(torch.from_numpy(pool_props[idx]).to(device)[sel], ctx[sel])
        y = torch.from_numpy(Y_arm[idx]).to(device)[sel]
        loss = qfocal_terms(z.float(), y, gamma).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (u + 1) / warmup)
        opt.step()
    return sc.state_dict()


# ============================================================================================ the run
def make_get_inputs(pool, cfg_model_hw, calib_table, calib_mode, threads):
    """-> get_inputs(idx) -> (img [B,4,3,H,W] float32 tensor, calib [B,4,16] float64 tensor | None), frames decoded by a thread pool (cv2 releases the GIL)."""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    fl = C.FrameLoader(*cfg_model_hw)
    ex = ThreadPoolExecutor(max_workers=max(1, int(threads)))

    def get_inputs(idx):
        imgs = list(ex.map(lambda i: fl.load(pool.frames[int(i)]), [int(i) for i in idx]))
        img = torch.from_numpy(np.stack(imgs, 0))
        cal = torch.from_numpy(np.stack([calib_table.get(pool.log[int(i)]) for i in idx], 0)) if calib_mode == "table" else None
        return img, cal
    return get_inputs


def require_token(argv: list) -> dict:
    """A real run starts only on a PASS token that verifies for THIS argv, tree and data (gate_token.verify_token), exactly as safehead_train.require_token.  Needs the gate patch landed (gate_stage/)."""
    import gate_token as GT
    import l2_gate as LG
    tok = os.environ.get(TOKEN_ENV)
    if not tok:
        raise SystemExit(f"REFUSED: no launch-gate token ({TOKEN_ENV} unset). Run `launch_gate.py run --profile <refe_l2_s0 | refe_l2_s1 | refe_l2_red>` first (CLAUDE.md, PI 2026-09-26)")
    prof = LG.profile_name_for_argv(argv)
    key = GT.load_key(None, create=False)
    ok, reasons, info = GT.verify_token(tok, list(argv), HERE.parent, key=key, profile=prof, data_flags=LG.DATA_FLAGS)
    if not ok:
        raise SystemExit("REFUSED: the launch-gate token does not verify: " + " | ".join(r[:200] for r in reasons[:4]))
    return {"token": tok, "token_sha256": D.sha256_file(tok), "profile": prof, "binding": info.get("binding")}


def built_record(cfg: L2Config, tr: L2Trainer, pool, red_info: dict, trunk_sha: str, regress) -> dict:
    """built.json: what the BUILT objects hold (G-DVB compares each to its argv lever)."""
    g0 = tr.opts[tr.keys[0]].param_groups[0]
    return {"seed": cfg.seed, "arms": list(cfg.arms), "steps": cfg.steps, "batch": cfg.batch, "save_steps": list(cfg.save_steps), "gamma": tr.gamma, "warmup": tr.warmup,
            "lr": [o.param_groups[0]["lr"] for o in tr.opts.values()][0], "weight_decay": [o.param_groups[0]["weight_decay"] for o in tr.opts.values()][0],
            "betas": list(g0["betas"]), "eps": g0["eps"], "optimizer": type(tr.opts[tr.keys[0]]).__name__, "loss": LOSS_NAME, "live_terms": list(TERMS),
            "models": list(tr.keys), "n_models": len(tr.keys), "n_folds": tr.n_folds,
            "trainable_modules": list(C.SCORER_MODULES), "n_scorer_param_tensors": len(list(tr.scorers[tr.keys[0]].parameters())), "n_trainable_params_per_model": int(sum(p.numel() for p in tr.scorers[tr.keys[0]].parameters())),
            "n_params_in_optimizer_per_model": {k: int(sum(p.numel() for g in o.param_groups for p in g["params"])) for k, o in tr.opts.items()},
            "red": red_info, "fold_of_log": {lg: int(f) for lg, f in sorted({(l, int(f)) for l, f in zip(pool.log, pool.fold)})},
            "n_train_tokens": int(pool.n), "n_logs": int(len(set(pool.log))), "trunk_state_sha256_before": trunk_sha, "trunk_precision": cfg.trunk_precision,
            "scorer_precision": cfg.scorer_precision, "tf32": cfg.tf32, "tf32_applied": C.read_tf32(), "calib": cfg.calib, "ckpt_sha256": cfg.ckpt_sha256, "arm": regress,
            "gate_mode": "build" if cfg.build_only else ("smoke" if cfg.smoke_steps else None)}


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
        if os.environ.get(ARM_ENV):
            raise SystemExit(f"REFUSED: a regression arm is active ({os.environ[ARM_ENV]}): a training launch never runs under one")
        tok = require_token(argv)
    else:
        tok = None
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    resumable = not gate_mode and (out / "state").is_dir()
    if any(out.iterdir()) and not resumable:
        raise SystemExit(f"REFUSED: --out {out} is not empty (a run never writes over another)")
    t0 = time.time()
    torch.set_num_threads(max(1, int(cfg.io_threads)))
    torch.manual_seed(cfg.seed)
    dev = torch.device(cfg.device)
    if regress == "l2_tf32_flipped":                                                                  # G-DVB regression: the OPPOSITE mode is applied, so the built flags differ from the argv
        C.apply_tf32({"on": "off", "off": "on"}[cfg.tf32])
    elif regress != "l2_tf32_late":
        C.apply_tf32(cfg.tf32)                                                                       # AMENDMENT 2: at process start, BEFORE the model is built and before any forward
    pool = C.Pool(cfg.index, verify_sha=True)
    model, meta = C.load_c1(cfg.ckpt, cfg.ckpt_sha256, cfg.device)
    if regress == "l2_tf32_late":                                                                    # order regression (tests only): applied AFTER the build
        C.apply_tf32(cfg.tf32)
    trunk_sha = C.state_sha256(model)
    Y = pool.label_array()
    Yarm, red_info = {}, {}
    for arm in cfg.arms:
        if C.ARMS[arm]["red"]:
            Yarm[arm], perm, nfix = red_labels(Y, cfg.red_seed, regress)
            red_info = {"arm": arm, "red_seed": cfg.red_seed, "n_fixed_points": nfix, "perm_sha256": C.sha256_bytes(perm.astype(np.int64).tobytes())}
        else:
            Yarm[arm] = Y
    tr = L2Trainer(model, cfg.arms, lr=cfg.lr, warmup=cfg.warmup, weight_decay=cfg.weight_decay, gamma=cfg.gamma, regress=regress, scorer_precision=cfg.scorer_precision, device=cfg.device)
    built = built_record(cfg, tr, pool, red_info, trunk_sha, regress)
    start = 0
    if not gate_mode:
        import ssp_train as SST                                                                       # lazy: ssp_train imports this module
        ident, dev_model = SST.argv_identity(list(argv)), SST.device_model(dev)
    if resumable:
        st = SST.latest_complete_state(out, ident, trunk_sha, dev_model)
        if st is None:
            raise SystemExit(f"REFUSED: --out {out} holds no complete state to resume from: move it aside")
        if json.loads((out / "built.json").read_text(encoding="utf-8")) != json.loads(json.dumps(built)):
            raise SystemExit("REFUSED: this process built something else than the run it would resume (built.json differs)")
        start = SST.restore_full_state(tr, st[1])
        del st
        print(f"RESUME from step {start}", flush=True)
    else:
        (out / "built.json").write_text(json.dumps(built, indent=1), encoding="utf-8")
    if cfg.build_only:
        print("ZZL2_BUILD_OK", flush=True)
        return 0
    n_steps = cfg.smoke_steps if cfg.smoke_steps else cfg.steps
    save = sorted({s for s in cfg.save_steps if s <= n_steps} | ({n_steps} if cfg.smoke_steps else set()))
    plan = batch_plan(pool.n, cfg.batch, n_steps, cfg.seed)
    get_inputs = make_get_inputs(pool, (model.cfg.img_h, model.cfg.img_w), (C.CalibTable(cfg.calib_table) if cfg.calib == "table" else None), cfg.calib, cfg.io_threads)
    (out / "ckpt").mkdir(exist_ok=resumable)
    props_t, Y_t = torch.from_numpy(pool.props), {k: torch.from_numpy(v) for k, v in Yarm.items()}
    fold_t = torch.from_numpy(pool.fold)
    amp_t = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if (cfg.trunk_precision == "bf16" and dev.type == "cuda") else None

    def save_step(step):
        snap = tr.snapshot()
        if regress == "l2_ckpt_nondet":                                                            # G-CKPT regression: the saved file differs between two identical runs
            k0 = tr.keys[0]
            n0 = sorted(snap[k0])[0]
            snap[k0][n0] = snap[k0][n0] + float((time.time_ns() // 1000) % 997 + 1) * 1e-6
        torch.save({"step": step, "models": snap, "argv": list(argv), "ckpt_sha256": cfg.ckpt_sha256}, out / "ckpt" / f"step{step:05d}.pt")

    if 0 in save and start == 0:
        save_step(0)
    mpath, kept = out / "metrics.jsonl", []
    if start:                                                                                        # the crash may have left lines past the state (the last one perhaps cut): keep steps 1..start
        kept = mpath.read_text(encoding="utf-8").splitlines()[:start]
        if [json.loads(x)["step"] for x in kept] != list(range(1, start + 1)):
            raise SystemExit(f"REFUSED: metrics.jsonl does not hold steps 1..{start}")
    mf = open(mpath, "w", encoding="utf-8")
    mf.writelines(x + "\n" for x in kept)
    from concurrent.futures import ThreadPoolExecutor
    pre = ThreadPoolExecutor(max_workers=1)
    nxt = pre.submit(get_inputs, plan[start]) if start < n_steps else None
    for u in range(start, n_steps):
        img, cal = nxt.result()
        if u + 1 < n_steps:
            nxt = pre.submit(get_inputs, plan[u + 1])
        idx = torch.from_numpy(plan[u])
        rec = shared_step(model, tr, u, img, cal, props_t[idx], {k: v[idx] for k, v in Y_t.items()}, fold_t[idx], device=dev, trunk_autocast=amp_t, regress=regress)
        mf.write(json.dumps({"step": u + 1, "models": rec, "trunk_grad_abs": trunk_grad_abs(model)}) + "\n")
        if not all(r.get("finite", True) for r in rec.values()):
            mf.close()
            raise SystemExit(f"FAILED: non-finite loss or gradient at step {u + 1}")
        if (u + 1) in save:
            save_step(u + 1)
        if not gate_mode and (u + 1) % STATE_EVERY == 0:
            mf.flush()
            SST.save_state(out, u + 1, tr, ident, trunk_sha, dev_model, keep=1)
        if (u + 1) % 50 == 0:
            mf.flush()
            print(f"step {u + 1}/{n_steps} {time.time() - t0:.0f}s", flush=True)
    mf.close()
    if cfg.smoke_steps:                                                                              # G-EVAL / G-CKPT probe: the loaded checkpoint == the in-memory model, step 0 == C1
        (out / "probe.json").write_text(json.dumps(smoke_probe(model, tr, pool, get_inputs, out, n_steps, regress, dev, cfg.trunk_precision), indent=1), encoding="utf-8")
    zg = tr.zero_gradient_probe()
    trunk_after = C.state_sha256(model)
    frozen = {"trunk_state_sha256_before": trunk_sha, "trunk_state_sha256_after": trunk_after, "unchanged": trunk_sha == trunk_after,
              "trunk_params_requiring_grad": int(sum(p.requires_grad for p in model.parameters())), "optimizer_param_ids_in_trunk": _opt_ids_in(tr, model)}
    (out / "ctrl_frozen.json").write_text(json.dumps({"frozen": frozen, "zg": zg}, indent=1), encoding="utf-8")
    (out / "run.json").write_text(json.dumps({"argv": list(argv), "built": built, "seconds": round(time.time() - t0, 1), "token": tok, "n_updates": tr.n_updates, "red": red_info, "resumed_from": start,
                                              "evidence": "MEASURED (this run)"}, indent=1, default=str), encoding="utf-8")
    if not gate_mode:
        for p in (out / "state").glob("state_*"):                                                    # this run's own crash state (about 0.6 GB), useless once run.json exists
            p.unlink()
    print(f"ZZL2_TRAIN_DONE steps {n_steps} unchanged={frozen['unchanged']} zg_all_nonzero={zg['all_nonzero']} ({time.time() - t0:.1f} s)", flush=True)
    return 0


def smoke_probe(model, tr: L2Trainer, pool, get_inputs, out: Path, n_steps: int, regress, dev, trunk_precision) -> dict:
    """The gate's G-EVAL / G-CKPT evidence (smoke only), for the first 8 pool tokens: (a) every model's saved step-`n_steps` checkpoint, loaded the way the OOF scorer loads it, has parameters EXACTLY equal to
    the in-memory model's and gives the same logits (to float rounding: two module objects may take different oneDNN code paths); (b) the saved STEP-0 checkpoint IS C1's scorer (parameters exactly equal) and
    reproduces C1's own score_trajectories (identity at init).  `l2_eval_loads_c1` = the loader ignores the saved file.  Parameter equality is exact and alignment-independent; the logit tolerance is the float class."""
    import torch
    idx = np.arange(min(8, pool.n))
    img, cal = get_inputs(idx)
    with torch.no_grad():
        ctx = C.trunk_visual_ctx(model, img.to(dev), None if cal is None else cal.to(dev)).float()
        props = torch.from_numpy(pool.props[idx]).to(dev)
        ref = model.score_trajectories(props, ctx)
    ck_n = torch.load(out / "ckpt" / f"step{n_steps:05d}.pt", map_location="cpu", weights_only=False)["models"]
    ck_0 = torch.load(out / "ckpt" / "step00000.pt", map_location="cpu", weights_only=False)["models"]
    c1_sd = C.ScorerCopy(model).state_dict()
    pm = pc = lm = lc = 0.0
    for k in tr.keys:
        mem = tr.scorers[k]
        mem.eval()
        ld = C.ScorerCopy(model)
        if regress != "l2_eval_loads_c1":
            ld.load_state_dict(ck_n[k])
        ld.mods.to(dev)
        ld.eval()
        l0 = C.ScorerCopy(model)
        l0.load_state_dict(ck_0[k])
        l0.mods.to(dev)
        l0.eval()
        sd_m, sd_l, sd_0 = mem.state_dict(), ld.state_dict(), l0.state_dict()
        pm = max(pm, max(float((sd_m[n].cpu() - sd_l[n].cpu()).abs().max()) for n in sd_m))
        pc = max(pc, max(float((sd_0[n].cpu() - c1_sd[n].cpu()).abs().max()) for n in sd_0))
        with torch.no_grad():
            lm = max(lm, float((mem(props, ctx) - ld(props, ctx)).abs().max()))
            lc = max(lc, float((l0(props, ctx) - ref).abs().max()))
    return {"n_models": len(tr.keys), "max_abs_param_loaded_vs_memory": pm, "max_abs_param_step0_vs_c1": pc, "max_abs_logit_loaded_vs_memory": lm, "max_abs_logit_step0_vs_c1": lc,
            "tokens": int(len(idx)), "step": n_steps}


def _opt_ids_in(tr: L2Trainer, model) -> int:
    trunk_ids = {id(p) for p in model.parameters()}
    return int(sum(id(p) in trunk_ids for o in tr.opts.values() for g in o.param_groups for p in g["params"]))


# ============================================================================================ OOF scoring (one trunk pass, every saved step, every run)
def oof_arrays(model, pool, runs: list, get_inputs, *, oof_batch, device, trunk_precision, scorer_precision, out, steps_wanted, calib_mode="table"):
    """ONE trunk pass over the whole pool in canonical order.  For every run dir in `runs`, every saved step, every arm: the token's OWN fold model scores its 64 proposals
    (the out-of-fold logits).  Writes out/oof_<arm>_step<S>.npy [N,64,6] float32 (open_memmap) and out/oof_tokens.json.  The 'full' models are not scored here (navtest only)."""
    import torch
    import contextlib
    dev = torch.device(device)
    scorers, arms_seen, steps_seen = {}, set(), set()
    for r in runs:
        for f in sorted((Path(r) / "ckpt").glob("step*.pt")):
            try:                                                                                   # mmap: the 5 fold models x arms x steps are paged in one file at a time, then live on `dev`
                blob = torch.load(f, map_location="cpu", weights_only=False, mmap=True)
            except (TypeError, RuntimeError):
                blob = torch.load(f, map_location="cpu", weights_only=False)
            s_ = int(blob["step"])
            if s_ not in steps_wanted:
                continue
            for k, sd in blob["models"].items():
                arm, m = k.split("/")
                if m == "full":
                    continue                                                                       # the full-pool models are scored on navtest only
                sc = C.ScorerCopy(model)
                sc.load_state_dict(sd)
                sc.mods.to(dev)
                sc.eval()
                scorers[(arm, s_, int(m[1:]))] = sc
                arms_seen.add(arm)
                steps_seen.add(s_)
            del blob
    if not scorers:
        raise SystemExit("REFUSED: no checkpoints under --runs for --oof-steps")
    if set(steps_wanted) - steps_seen:
        raise SystemExit(f"REFUSED: --oof-steps {sorted(set(steps_wanted) - steps_seen)} have no checkpoint in --runs")
    arms, steps = sorted(arms_seen), sorted(steps_seen)
    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    mm = {(a_, s): np.lib.format.open_memmap(outp / f"oof_{a_}_step{s:05d}.npy", mode="w+", dtype=np.float32, shape=(pool.n, C.N_PROP, C.N_OUT)) for a_ in arms for s in steps
          if (a_, s, 0) in scorers}
    amp_t = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if (trunk_precision == "bf16" and dev.type == "cuda") else None
    amp_s = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if (scorer_precision == "bf16" and dev.type == "cuda") else None
    props_t = torch.from_numpy(pool.props)
    order = np.arange(pool.n)
    for b0 in range(0, pool.n, oof_batch):
        idx = order[b0:b0 + oof_batch]
        img, cal = get_inputs(idx)
        with torch.no_grad(), (amp_t() if amp_t else contextlib.nullcontext()):
            ctx = C.trunk_visual_ctx(model, img.to(dev), None if cal is None else cal.to(dev))
        ctx = ctx.float()
        with torch.no_grad():
            for (a_, s, m), sc in scorers.items():
                sel = np.where(pool.fold[idx] == m)[0]
                if sel.size == 0:
                    continue
                with (amp_s() if amp_s else contextlib.nullcontext()):
                    z = sc(props_t[idx[sel]].to(dev), ctx[torch.from_numpy(sel).to(dev)])
                mm[(a_, s)][idx[sel]] = z.float().cpu().numpy()
    for v in mm.values():
        v.flush()
    meta = {"arms": arms, "steps": steps, "n": int(pool.n), "tokens_sha256": C.sha256_bytes("\n".join(pool.token.tolist()).encode()), "trunk_precision": trunk_precision,
            "scorer_precision": scorer_precision}
    (outp / "oof_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def run_oof(argv: list) -> int:
    import torch
    a = build_oof_parser().parse_args(argv)
    torch.set_num_threads(max(1, int(a.io_threads)))
    tf32_applied = C.apply_tf32(a.tf32)                                                              # AMENDMENT 2: before the model is built and before any forward
    pool = C.Pool(a.index, verify_sha=True)
    model, _ = C.load_c1(a.ckpt, a.ckpt_sha256, a.device)
    before = C.state_sha256(model)
    get_inputs = make_get_inputs(pool, (model.cfg.img_h, model.cfg.img_w), (C.CalibTable(a.calib_table) if a.calib == "table" else None), a.calib, a.io_threads)
    meta = oof_arrays(model, pool, a.runs.split(","), get_inputs, oof_batch=a.oof_batch, device=a.device, trunk_precision=a.trunk_precision, scorer_precision=a.scorer_precision, out=a.out,
                      steps_wanted=set(_ints(a.oof_steps)))
    meta["trunk_unchanged"] = before == C.state_sha256(model)
    meta["tf32"], meta["tf32_applied"], meta["oof_batch"] = a.tf32, tf32_applied, a.oof_batch
    (Path(a.out) / "oof_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("ZZL2_OOF_DONE", json.dumps({k: meta[k] for k in ("arms", "steps", "n", "trunk_unchanged")}), flush=True)
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        build_train_parser().parse_args(["--help"])
    return run_oof(argv[1:]) if argv[0] == "oof" else run_train(argv)


if __name__ == "__main__":
    sys.exit(main())
