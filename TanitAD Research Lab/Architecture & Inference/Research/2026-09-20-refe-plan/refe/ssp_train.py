#!/usr/bin/env python3
"""SSPOOL trainer (PREREG_SSPOOL.md, sha256 67f8a7d7...).  Level 2's scorer recipe (refe/l2_train.py, imported, NOT edited) on a pool that may hold SimScale rows (src == simscale), on the shared pod A5000.

What this file adds to Level 2 and nothing else (every other line of arithmetic is l2_train's: L2Trainer, shared_step, batch_plan, red_labels, make_get_inputs, oof_arrays):
  --pool union|real     which pool the index must be.  union = the index carries SimScale rows (SS_s*); real = it carries none (L2p_s*, Level 2's recipe on the real pool trained on the pod).
                        The trainer REFUSES an index that does not match, and built.json records what it found (G-DVB compares).  It also gives the gate a profile name (--arms, --seed, --pool).
  --state-every N       resumable units (MM resolution Q1, the form Level 3 used on the pod): write a full state (every model, every optimiser, the update counters, the RNGs) atomically every N steps
  --unit-steps N        run at most N steps in THIS process, save the full state, exit 0; the next invocation of the SAME argv resumes.  0 = all remaining steps.  Both are IN the argv, so one token covers every unit.
  --smoke-unit M        GATE ONLY (forbidden in a launch): a smoke run that stops after M steps and resumes on the next call (the gate's resume-identity check, G-RESUME)
  a resume is refused when the state was written under another argv (identity: the argv without --unit-steps), another C1 trunk, or another device MODEL (card A1 section 4: the seed restarts)
  a real CUDA launch is refused unless the device name contains POD_DEVICE_SUBSTR (the card pins the pod A5000)
  the OOF subcommand REFUSES an index carrying a SimScale row (card section 2.3: SimScale rows only ever train)

    python ssp_train.py --index <index_ss.csv | index_l2 pod csv> --pool union|real --ckpt ... (Level 2's flags) --state-every 250 --unit-steps 250 --device cuda
    python ssp_train.py oof --runs <run> --index <index_l2 (real only)> ... (Level 2's OOF flags)

A real `train` run is REFUSED unless TANITAD_SS_GATE_TOKEN names a PASS token that verifies for this exact argv (CLAUDE.md, PI 2026-09-26).  This file never mints one.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l2_common as C  # noqa: E402
import l2_train as L2  # noqa: E402
import numpy as np  # noqa: E402
import ssp_common as S  # noqa: E402

D = C.D
ARM_ENV = L2.ARM_ENV
TOKEN_ENV = "TANITAD_SS_GATE_TOKEN"
LOSS_NAME = L2.LOSS_NAME
OPT = L2.OPT
TERMS = ("qfl_nc", "qfl_dac", "qfl_ep", "qfl_ttc", "qfl_c", "qfl_ddc")          # spelled out: launch_gate requires every live term to appear QUOTED in this file
assert TERMS == tuple(L2.TERMS)
STATE_DIR = "state"
STATE_FORMAT = S.STATE_FORMAT
POOLS = ("union", "real")
SSP_REGRESSION_ARMS = ("ssp_resume_opt_lost", "ssp_resume_rng_lost", "ssp_resume_lr_restart", "ssp_state_every_ignored", "ssp_unit_steps_ignored", "ssp_pool_flag_ignored",
                       "ssp_rng_unseeded")
REGRESSION_ARMS = tuple(L2.REGRESSION_ARMS) + SSP_REGRESSION_ARMS


@dataclasses.dataclass(slots=True)
class SSConfig:
    """Every lever of a run: Level 2's L2Config plus the SSPOOL levers.  slots=True: an undeclared attribute is REFUSED (G-HYG)."""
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
    pool: str
    state_every: int
    unit_steps: int
    smoke_unit: int


def build_train_parser() -> argparse.ArgumentParser:
    t = L2.build_train_parser()
    t.prog = "ssp_train.py"
    t.add_argument("--pool", required=True, choices=POOLS, help="union = the index must carry SimScale rows (SS arms); real = it must carry none (L2p arms)")
    t.add_argument("--state-every", type=int, required=True, help="write a full resumable state every N steps (0 = never; then --unit-steps must be 0)")
    t.add_argument("--unit-steps", type=int, required=True, help="run at most N steps in THIS process, save the full state, exit 0 (the next invocation resumes); 0 = all remaining steps")
    t.add_argument("--smoke-unit", type=int, default=0, help="GATE ONLY (forbidden in a launch): a smoke run that stops after M steps and resumes on the next call")
    return t


def build_oof_parser() -> argparse.ArgumentParser:
    o = L2.build_oof_parser()
    o.prog = "ssp_train.py oof"
    return o


def build_parser() -> argparse.ArgumentParser:           # launch_gate.profile_refusals asks the trainer module for this name
    return build_train_parser()


def build_config(a) -> SSConfig:
    return SSConfig(index=a.index, ckpt=a.ckpt, ckpt_sha256=a.ckpt_sha256, calib_table=a.calib_table, calib=a.calib, out=a.out, seed=a.seed, arms=tuple(x for x in a.arms.split(",") if x),
                    steps=a.steps, lr=a.lr, warmup=a.warmup, weight_decay=a.weight_decay, batch=a.batch, gamma=a.gamma, save_steps=L2._ints(a.save_steps), red_seed=a.red_seed,
                    trunk_precision=a.trunk_precision, scorer_precision=a.scorer_precision, tf32=a.tf32, io_threads=a.io_threads, device=a.device, smoke_steps=a.smoke_steps,
                    build_only=bool(a.build_only), pool=a.pool, state_every=a.state_every, unit_steps=a.unit_steps, smoke_unit=a.smoke_unit)


def check_config(cfg: SSConfig) -> None:
    L2.check_config(cfg)                                                      # Level 2's refusals, unchanged (duck-typed: same attribute names)
    if cfg.state_every < 0 or cfg.unit_steps < 0 or (cfg.unit_steps > 0 and cfg.state_every == 0):
        raise SystemExit("REFUSED: --state-every >= 0 and --unit-steps >= 0; a --unit-steps run needs --state-every > 0 (the unit ends by saving a state)")
    if cfg.smoke_unit < 0 or (cfg.smoke_unit and not cfg.smoke_steps):
        raise SystemExit("REFUSED: --smoke-unit needs --smoke-steps (it is a gate-only smoke switch)")


# ============================================================================================ resumable units (the form Level 3 used on the pod)
class RunControl:
    """The EFFECTIVE resume levers (built.json records THESE, so G-DVB compares the argv to the object, not to itself).  A regression arm breaks one on purpose."""

    def __init__(self, state_every: int, unit_steps: int, regress=None):
        self.state_every = 0 if regress == "ssp_state_every_ignored" else int(state_every)
        self.unit_steps = 0 if regress == "ssp_unit_steps_ignored" else int(unit_steps)

    def stop_for(self, start: int, n_steps: int) -> int:
        return n_steps if self.unit_steps <= 0 else min(n_steps, start + self.unit_steps)

    def state_due(self, done: int, stop: int) -> bool:
        return (self.state_every > 0 or self.unit_steps > 0) and ((self.state_every > 0 and done % self.state_every == 0) or done == stop)


def argv_identity(argv: list) -> str:
    """sha256 of the argv WITHOUT --unit-steps and --smoke-unit (the unit length may differ between invocations; every other lever must not)."""
    out, skip = [], False
    for t in argv:
        if skip:
            skip = False
            continue
        if t in ("--unit-steps", "--smoke-unit"):
            skip = True
            continue
        if t.startswith("--unit-steps=") or t.startswith("--smoke-unit="):
            continue
        out.append(t)
    return hashlib.sha256(json.dumps(out).encode()).hexdigest()


def device_model(dev) -> str:
    import torch
    if torch.device(dev).type != "cuda":
        return "cpu"
    return str(torch.cuda.get_device_name(torch.device(dev)))


def seed_all(seed: int, regress=None) -> None:
    """Seed EVERY global RNG the state carries (torch, python, numpy).  G-RESUME compares all three between a straight process and a resumed one: python's and numpy's global RNGs
    start from OS entropy in each new process, so leaving them unseeded makes two processes of the same argv differ even when nothing draws from them (MEASURED on the pod 2026-12-10,
    gate FAIL_22660536f06f: torch + cuda equal, python + numpy differ; within the resumed run step 1 == step 2).  Regression arm ssp_rng_unseeded = the old behaviour (torch only)."""
    import torch
    torch.manual_seed(seed)
    if regress != "ssp_rng_unseeded":
        random.seed(seed)
        np.random.seed(int(seed) % (2 ** 32))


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


def full_state(tr: "L2.L2Trainer", step: int, dev_model: str = "cpu") -> dict:
    """EVERYTHING a resume needs: every model's scorer tensors, every optimiser's state, the update counters, the RNGs.  The schedule step IS `step` (lr = f(step)); the data order is a pure function of
    (n, batch, steps, seed) via batch_plan, so the sampler position IS `step`."""
    return {"format": STATE_FORMAT, "step": int(step), "scorers": {k: sc.state_dict() for k, sc in tr.scorers.items()}, "opt": {k: o.state_dict() for k, o in tr.opts.items()},
            "n_updates": dict(tr.n_updates), "rng": rng_snapshot(), "device_model": dev_model}


def restore_full_state(tr: "L2.L2Trainer", blob: dict, regress=None) -> int:
    if blob.get("format") != STATE_FORMAT or set(blob["scorers"]) != set(tr.scorers):
        raise SystemExit(f"REFUSED: the state is not an {STATE_FORMAT} state of these models")
    for k, sc in tr.scorers.items():
        sc.load_state_dict(blob["scorers"][k])
        if regress != "ssp_resume_opt_lost":
            tr.opts[k].load_state_dict(blob["opt"][k])
    tr.n_updates = {k: int(v) for k, v in blob["n_updates"].items()}
    if regress != "ssp_resume_rng_lost":
        rng_restore(blob["rng"])
    return int(blob["step"])


def save_state(out: Path, step: int, tr: "L2.L2Trainer", ident: str, trunk_sha: str, dev_model: str = "cpu", keep: int = 2) -> Path:
    """ATOMIC: payload to a .tmp, os.replace, THEN the manifest (tmp + os.replace) carrying its sha256.  A state without a manifest whose sha matches is not complete and is never read."""
    import torch
    sd = Path(out) / STATE_DIR
    sd.mkdir(parents=True, exist_ok=True)
    pt, tmp = sd / f"state_{step:05d}.pt", sd / f"state_{step:05d}.pt.tmp"
    torch.save({**full_state(tr, step, dev_model), "argv_identity": ident, "trunk_state_sha256": trunk_sha}, tmp)
    with open(tmp, "rb+") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, pt)
    man = {"step": int(step), "sha256": S.sha256_file(pt), "bytes": pt.stat().st_size, "argv_identity": ident, "trunk_state_sha256": trunk_sha, "format": STATE_FORMAT, "device_model": dev_model}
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


def latest_complete_state(out: Path, ident: str, trunk_sha: str, dev_model: str = "cpu"):
    """-> (step, blob) of the newest COMPLETE state (manifest + payload sha256 verified), or None.  A complete state of ANOTHER argv / trunk / device model is REFUSED, never silently skipped."""
    import torch
    sd = Path(out) / STATE_DIR
    if not sd.is_dir():
        return None
    for mf in sorted(sd.glob("state_*.json"), reverse=True):
        man = json.loads(mf.read_text(encoding="utf-8"))
        pt = mf.with_suffix(".pt")
        if not pt.is_file() or pt.stat().st_size != man["bytes"] or S.sha256_file(pt) != man["sha256"]:
            print(f"RESUME: state step {man['step']} is INCOMPLETE or corrupt (sha256 mismatch): skipped", flush=True)
            continue
        if man["argv_identity"] != ident:
            raise SystemExit(f"REFUSED: the state at step {man['step']} was written under a different argv (identity {man['argv_identity'][:12]} != {ident[:12]}): a resume never changes a lever")
        if man["trunk_state_sha256"] != trunk_sha:
            raise SystemExit("REFUSED: the state was written over a different C1 trunk (state sha256 mismatch)")
        if man.get("device_model") != dev_model:
            raise SystemExit(f"REFUSED: the state was written on device model {man.get('device_model')!r}, this process runs on {dev_model!r}: a resume onto another model is refused and the seed restarts (card A1 section 4)")
        return int(man["step"]), torch.load(pt, map_location="cpu", weights_only=False)
    return None


def train_steps(model, tr: "L2.L2Trainer", plan, get_inputs, props_t, Y_t, fold_t, start: int, stop: int, on_step, *, device, trunk_autocast=None, l2_regress=None, sched_regress=None) -> None:
    """Steps start..stop-1 of `plan` (decode of step u+1 overlaps step u): exactly l2_train.run_train's loop body, `shared_step` per step.  on_step(u, rec, step_s) after each."""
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
            idx = torch.from_numpy(plan[u])
            u_sched = (u - start) if sched_regress == "ssp_resume_lr_restart" else u              # regression: the warmup schedule restarts at every resume
            rec = L2.shared_step(model, tr, u_sched, img, cal, props_t[idx], {k: v[idx] for k, v in Y_t.items()}, fold_t[idx], device=device, trunk_autocast=trunk_autocast, regress=l2_regress)
            on_step(u, rec, time.time() - ts)
    finally:
        pre.shutdown(wait=True)


# ============================================================================================ the run
def require_token(argv: list) -> dict:
    import gate_token as GT
    import ssp_gate as SG
    tok = os.environ.get(TOKEN_ENV)
    if not tok:
        raise SystemExit(f"REFUSED: no launch-gate token ({TOKEN_ENV} unset). Run `launch_gate.py run --profile <refe_ss_s0red | refe_ss_s1 | refe_l2p_s0red | refe_l2p_s1>` first (CLAUDE.md, PI 2026-09-26)")
    prof = SG.profile_name_for_argv(argv)
    key = GT.load_key(None, create=False)
    ok, reasons, info = GT.verify_token(tok, list(argv), HERE.parent, key=key, profile=prof, data_flags=SG.DATA_FLAGS)
    if not ok:
        raise SystemExit("REFUSED: the launch-gate token does not verify: " + " | ".join(r[:200] for r in reasons[:4]))
    return {"token": tok, "token_sha256": D.sha256_file(tok), "profile": prof, "binding": info.get("binding")}


def pool_facts(pool) -> dict:
    n_ss = int(sum(r.get("src") == S.SIMSCALE for r in pool.rows))
    pairs = {(str(lg), int(f)) for lg, f in zip(pool.log, pool.fold)}
    multi = sorted({lg for lg, _ in pairs if sum(1 for p in pairs if p[0] == lg) > 1})
    return {"n_simscale_rows": n_ss, "n_real_rows": int(pool.n - n_ss), "n_log_fold_pairs": len(pairs), "multi_fold_logs": multi[:20], "n_multi_fold_logs": len(multi),
            "n_simscale_logs": len({str(r["log"]) for r in pool.rows if r.get("src") == S.SIMSCALE})}


def built_record(cfg: SSConfig, tr, pool, red_info: dict, trunk_sha: str, regress, ctl: RunControl, dev_model: str) -> dict:
    """built.json: Level 2's record (what the BUILT objects hold) plus the SSPOOL facts.  `fold_of_log` of Level 2 keeps ONE fold per log and would HIDE a log split across two folds, so the number of
    distinct (log, fold) pairs is recorded beside it (G-DVB demands pairs == logs)."""
    b = L2.built_record(cfg, tr, pool, red_info, trunk_sha, regress if regress in L2.REGRESSION_ARMS else None)
    f = pool_facts(pool)
    kind = "union" if f["n_simscale_rows"] else "real"
    if regress == "ssp_pool_flag_ignored":
        kind = cfg.pool                                                                            # regression: the record echoes the argv instead of what the index holds
    b.update({**f, "pool_kind": kind, "state_every": ctl.state_every, "unit_steps": ctl.unit_steps, "device_model": dev_model, "format": S.FORMAT, "arm": regress,
              "index_sha256": S.sha256_file(cfg.index)})
    return b


def run_train(argv: list) -> int:
    import torch
    a = build_train_parser().parse_args(argv)
    cfg = build_config(a)
    check_config(cfg)
    gate_mode = bool(cfg.smoke_steps or cfg.build_only)
    regress = os.environ.get(ARM_ENV) if gate_mode else None
    if regress is not None and regress not in REGRESSION_ARMS:
        raise SystemExit(f"REFUSED: unknown regression arm {regress!r}")
    l2_regress = regress if regress in L2.REGRESSION_ARMS else None
    if not gate_mode:
        if os.environ.get(ARM_ENV):
            raise SystemExit(f"REFUSED: a regression arm is active ({os.environ[ARM_ENV]}): a training launch never runs under one")
        tok = require_token(argv)
    else:
        tok = None
    dev = torch.device(cfg.device)
    dev_model = device_model(dev)
    if not gate_mode and dev.type == "cuda" and S.POD_DEVICE_SUBSTR not in dev_model:
        raise SystemExit(f"REFUSED: the card pins the shared pod {S.POD_DEVICE_SUBSTR}; this process runs on {dev_model!r}")
    resumable = (not gate_mode) or cfg.smoke_unit > 0
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()) and not (resumable and (out / STATE_DIR).is_dir()):
        raise SystemExit(f"REFUSED: --out {out} is not empty (a run never writes over another; only a run's own {STATE_DIR}/ makes it resumable)")
    ctl = RunControl(cfg.smoke_unit, cfg.smoke_unit, regress) if cfg.smoke_unit else RunControl(cfg.state_every, cfg.unit_steps, regress)      # a smoke unit = one state per unit
    t0 = time.time()
    torch.set_num_threads(max(1, int(cfg.io_threads)))
    seed_all(cfg.seed, regress)
    if regress == "l2_tf32_flipped":
        C.apply_tf32({"on": "off", "off": "on"}[cfg.tf32])
    elif regress != "l2_tf32_late":
        C.apply_tf32(cfg.tf32)
    pool = C.Pool(cfg.index, verify_sha=True)
    facts = pool_facts(pool)
    if (cfg.pool == "union") != (facts["n_simscale_rows"] > 0):
        raise SystemExit(f"REFUSED: --pool {cfg.pool} but the index holds {facts['n_simscale_rows']} SimScale row(s) of {pool.n} (union needs some, real needs none)")
    if facts["n_multi_fold_logs"]:
        raise SystemExit(f"REFUSED: {facts['n_multi_fold_logs']} log(s) have rows in more than one fold (first {facts['multi_fold_logs'][:2]}): a held-out fold would share a log with its own training rows")
    model, meta = C.load_c1(cfg.ckpt, cfg.ckpt_sha256, cfg.device)
    if regress == "l2_tf32_late":
        C.apply_tf32(cfg.tf32)
    trunk_sha = C.state_sha256(model)
    Y = pool.label_array()
    Yarm, red_info = {}, {}
    for arm in cfg.arms:
        if C.ARMS[arm]["red"]:
            Yarm[arm], perm, nfix = L2.red_labels(Y, cfg.red_seed, l2_regress)
            red_info = {"arm": arm, "red_seed": cfg.red_seed, "n_fixed_points": nfix, "perm_sha256": C.sha256_bytes(perm.astype(np.int64).tobytes())}
        else:
            Yarm[arm] = Y
    tr = L2.L2Trainer(model, cfg.arms, lr=cfg.lr, warmup=cfg.warmup, weight_decay=cfg.weight_decay, gamma=cfg.gamma, regress=l2_regress, scorer_precision=cfg.scorer_precision, device=cfg.device)
    built = built_record(cfg, tr, pool, red_info, trunk_sha, regress, ctl, dev_model)
    (out / "built.json").write_text(json.dumps(built, indent=1), encoding="utf-8")
    if cfg.build_only:
        print("ZZSSP_BUILD_OK", flush=True)
        return 0
    n_steps = cfg.smoke_steps if cfg.smoke_steps else cfg.steps
    save = sorted({s for s in cfg.save_steps if s <= n_steps} | ({n_steps} if cfg.smoke_steps else set()))
    plan = L2.batch_plan(pool.n, cfg.batch, n_steps, cfg.seed)
    get_inputs = L2.make_get_inputs(pool, (model.cfg.img_h, model.cfg.img_w), (C.CalibTable(cfg.calib_table) if cfg.calib == "table" else None), cfg.calib, cfg.io_threads)
    (out / "ckpt").mkdir(exist_ok=True)
    props_t, Y_t = torch.from_numpy(pool.props), {k: torch.from_numpy(v) for k, v in Yarm.items()}
    fold_t = torch.from_numpy(pool.fold)
    amp_t = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if (cfg.trunk_precision == "bf16" and dev.type == "cuda") else None
    ident = argv_identity(argv)
    start, resumed = 0, None
    if resumable:
        resumed = latest_complete_state(out, ident, trunk_sha, dev_model)
    if resumed is not None:
        start = restore_full_state(tr, resumed[1], regress)
        del resumed
        if not 0 <= start <= n_steps:
            raise SystemExit(f"REFUSED: the state's step {start} is outside 0..{n_steps}")
        print(f"RESUME from step {start}/{n_steps}", flush=True)
    stop = ctl.stop_for(start, n_steps) if resumable else n_steps

    def save_step(step):
        snap = tr.snapshot()
        if regress == "l2_ckpt_nondet":                                                            # G-CKPT regression: the saved file differs between two identical runs
            k0 = tr.keys[0]
            n0 = sorted(snap[k0])[0]
            snap[k0][n0] = snap[k0][n0] + float((time.time_ns() // 1000) % 997 + 1) * 1e-6
        torch.save({"step": step, "models": snap, "argv": list(argv), "ckpt_sha256": cfg.ckpt_sha256, "device_model": dev_model}, out / "ckpt" / f"step{step:05d}.pt")

    if 0 in save and start == 0:
        save_step(0)
    mpath = out / "metrics.jsonl"
    keep = []
    if start > 0 and mpath.is_file():                                                              # a crash between a state and the next write may have left lines past the state: drop them
        keep = [ln for ln in mpath.read_text(encoding="utf-8").splitlines() if ln.strip() and json.loads(ln)["step"] <= start]
    mf = open(mpath, "w", encoding="utf-8")
    for ln in keep:
        mf.write(ln + "\n")
    tf = open(out / "step_times.jsonl", "a", encoding="utf-8")                                      # pace evidence only; never compared, never in metrics.jsonl (G-CKPT compares those bytes)

    def on_step(u, rec, step_s):
        mf.write(json.dumps({"step": u + 1, "models": rec, "trunk_grad_abs": L2.trunk_grad_abs(model)}) + "\n")
        tf.write(json.dumps({"step": u + 1, "s": round(step_s, 3)}) + "\n")
        if not all(r.get("finite", True) for r in rec.values()):
            mf.close()
            raise SystemExit(f"FAILED: non-finite loss or gradient at step {u + 1}")
        if (u + 1) in save:
            save_step(u + 1)
        if (u + 1) % 50 == 0 or (u + 1) == stop:
            mf.flush()
            tf.flush()
            print(f"step {u + 1}/{n_steps} {time.time() - t0:.0f}s", flush=True)
        if resumable and ctl.state_due(u + 1, stop):
            mf.flush()
            save_state(out, u + 1, tr, ident, trunk_sha, dev_model)

    train_steps(model, tr, plan, get_inputs, props_t, Y_t, fold_t, start, stop, on_step, device=dev, trunk_autocast=amp_t, l2_regress=l2_regress, sched_regress=regress)
    mf.close()
    tf.close()
    if stop < n_steps:                                                                              # a UNIT ended: the full state is saved, the next invocation resumes
        (out / "unit_status.json").write_text(json.dumps({"step": stop, "n_steps": n_steps, "complete": False, "seconds": round(time.time() - t0, 1), "device_model": dev_model}), encoding="utf-8")
        print(f"ZZSSP_UNIT_DONE step {stop}/{n_steps} ({time.time() - t0:.1f} s)", flush=True)
        return 0
    if cfg.smoke_steps:                                                                             # G-EVAL / G-CKPT probe: the loaded checkpoint == the in-memory model, step 0 == C1
        (out / "probe.json").write_text(json.dumps(L2.smoke_probe(model, tr, pool, get_inputs, out, n_steps, l2_regress, dev, cfg.trunk_precision), indent=1), encoding="utf-8")
    zg = tr.zero_gradient_probe()
    trunk_after = C.state_sha256(model)
    frozen = {"trunk_state_sha256_before": trunk_sha, "trunk_state_sha256_after": trunk_after, "unchanged": trunk_sha == trunk_after,
              "trunk_params_requiring_grad": int(sum(p.requires_grad for p in model.parameters())), "optimizer_param_ids_in_trunk": L2._opt_ids_in(tr, model)}
    (out / "ctrl_frozen.json").write_text(json.dumps({"frozen": frozen, "zg": zg}, indent=1), encoding="utf-8")
    (out / "run.json").write_text(json.dumps({"argv": list(argv), "built": built, "seconds": round(time.time() - t0, 1), "token": tok, "n_updates": tr.n_updates, "red": red_info, "resumed_from": start,
                                              "device_model": dev_model, "evidence": "MEASURED (this run)"}, indent=1, default=str), encoding="utf-8")
    (out / "unit_status.json").write_text(json.dumps({"step": n_steps, "n_steps": n_steps, "complete": True, "device_model": dev_model}), encoding="utf-8")
    print(f"ZZSSP_TRAIN_DONE steps {n_steps} unchanged={frozen['unchanged']} zg_all_nonzero={zg['all_nonzero']} ({time.time() - t0:.1f} s)", flush=True)
    return 0


# ============================================================================================ OOF: real tokens only
def run_oof(argv: list, regress=None) -> int:
    """l2_train.run_oof behind the train-only guard: the index must carry NO SimScale row (card section 2.3).  `regress` ("ssp_oof_guard_off") is a TEST hook (never read from the environment): it lets
    a SimScale row through so that CTRL-OOFREAL can be shown to go RED."""
    a = build_oof_parser().parse_args(argv)
    rows = S.read_index(a.index)
    if regress != "ssp_oof_guard_off":
        S.assert_real_only(rows, "ssp_train.py oof")
    return L2.run_oof(argv)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        build_train_parser().parse_args(["--help"])
    return run_oof(argv[1:]) if argv[0] == "oof" else run_train(argv)


if __name__ == "__main__":
    sys.exit(main())
