#!/usr/bin/env python3
"""LEVEL 3 launch-gate profiles, refusals and checks (PREREG_LEVEL2.md 8.2 -> a PREREG_LEVEL3 the MM freezes; CLAUDE.md "NO TRAINING LAUNCH WITHOUT A LAUNCH-GATE PASS", PI 2026-09-26).  STAGED, NOT APPLIED.
Derived from refe/l2_gate.py (same structure, same checks) for the LoRA-trunk trainer refe/l3_train.py.  Lands as refe/l3_gate.py with the 3-hunk launch_gate.py hook in launch_gate.diff.

Profiles (NEW dicts; no existing profile's fingerprint moves), routed by `runner == "l3"`:
  refe_level3_s0 (`--seed 0 --arms s0`)   refe_level3_s1 (`--seed 1 --arms s1`)   refe_level3_red (`--seed 0 --arms red`)   refe_level3_s0red (`--seed 0 --arms s0,red`; no shared trunk pass here: only the batch order is shared)
Checks: G-HYG, G-DVB, G-LIVE, G-EVAL, G-CKPT, G-SUITE (G-CLOCK NA).  NEW in Level 3 (each with a deliberate-regression arm that must turn its check RED, tests/test_l3_gate.py):
  G-DVB   l3_lora_lr_drift | l3_lora_wd_drift | l3_scene_flag_ignored | l3_ckpt_flag_ignored | l3_lora_shared (adapters aliased across models: a CV leak) | l3_trunk_leak (base ViT-L armed) | l3_state_every_ignored | l3_unit_steps_ignored (the resume levers)
  G-LIVE  l3_lora_dropped (adapters outside the optimiser: ZG + zero adapter state) | l3_term_dropped (a per-term loss row deleted: that score_head row gets EXACTLY 0.0 gradient) | l3_trunk_leak
  G-EVAL  l3_ckpt_lora_lost (the saved checkpoint drops the trained adapters) | l2_eval_loads_c1
  plus every Level 2 arm that still applies (l2_fold_leak, l2_row_dropped, l2_lr_drift, l2_warmup_off, l2_wd_off, l2_gamma_off, l2_red_identity, l2_ckpt_nondet, l2_tf32_flipped, l2_ep_hard).
Every parser dest has a DVB entry; a dest without one is REFUSED by the gate itself (a new lever arrives with its check).

    python launch_gate.py refusals --profile refe_level3_s0 --args "$ARGS"
    python launch_gate.py run --profile refe_level3_s0 --pkg <pkg> --args "$ARGS" --out-dir <gate dir> --commit <landed 40-hex>
"""
from __future__ import annotations

import dataclasses
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):                                   # staged: gate_stage/ beside build/ ; landed: everything beside this file in refe/
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import l2_common  # noqa: E402,F401  (puts the parent machinery on sys.path)
for _p in (HERE / "_ref" / "refe",):
    if (_p / "l2_common.py").is_file() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
TREE = HERE if (HERE / "l3_train.py").is_file() else HERE.parent      # where the trainer lives: beside this file once landed, build/ while staged
import numpy as np  # noqa: E402
import gate_checks as C  # noqa: E402
import safehead_data as D  # noqa: E402

C1_SHA256 = "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4"          # MODEL_REGISTRY 14.6 (= launch_gate.SCORERFT_BASE_SHA256)
DATA_FLAGS = ("--index", "--ckpt", "--calib-table")
OUTPUT_FLAGS = ("--out",)
CONTROL_FLAGS = ("--smoke-steps", "--build-only")
# PREREG_LEVEL2 section 3: every value fixed.  `--calib`, `--trunk-precision`, `--scorer-precision` are NOT in the card: they are required (no default) but their VALUE is free here and is judged by G-DVB
# against what the trainer built; the MM pins them in the profile by a dated amendment once CTRL-REPRO has chosen them.
REGISTERED = {"--steps": "2000", "--lr": "5e-05", "--warmup": "50", "--weight-decay": "0.01", "--batch": "8", "--gamma": "2.0", "--save-steps": "0,250,500,1000,2000", "--red-seed": "20261127",
              "--ckpt-sha256": C1_SHA256,
              # Level 3 levers (PROPOSED by the build; the MM fixes them in PREREG_LEVEL3): LoRA lr = the scorer's lr (SCORER-FT used one lr 5e-5 for everything), NO weight decay on C1's trained adapters, scene_proj frozen
              "--lora-lr": "5e-05", "--lora-weight-decay": "0.0", "--train-scene-proj": "0"}
FREE_BUT_REQUIRED = ("--calib", "--trunk-precision", "--scorer-precision", "--tf32", "--io-threads", "--device", "--micro-batch", "--grad-ckpt", "--state-every", "--unit-steps")
REGISTERED_LORA = {"lora_rank": 32, "lora_placement": ["q", "v"]}          # SCORER-FT T's placement: rank 32 on Q and V of every block (model.py:91, :308-310); read back from the BUILT adapters
ARM_ARGV = {"refe_level3_s0": {"--seed": "0", "--arms": "s0"}, "refe_level3_s1": {"--seed": "1", "--arms": "s1"}, "refe_level3_red": {"--seed": "0", "--arms": "red"},
            "refe_level3_s0red": {"--seed": "0", "--arms": "s0,red"}}
CHECKS = ("G-HYG", "G-DVB", "G-LIVE", "G-EVAL", "G-CKPT", "G-SUITE")
SMOKE_STEPS = 2
EVAL_EXACT = 0.0
EVAL_LOGIT_TOL = 1e-5                      # two module objects holding identical weights may differ by float rounding (oneDNN code paths); the PARAMETERS are compared exactly
SUITE = [{"script": "test_l3.py", "args": ["--fast"], "token": "ZZL3_PASS"}, {"script": "test_l3_resume.py", "args": ["--fast"], "token": "ZZL3RESUME_PASS"},
         {"script": "test_l3_gate.py", "args": ["--fast"], "token": "ZZL3GATE_PASS"}, {"script": "test_l2_data.py", "args": ["--fast"], "token": "ZZL2DATA_PASS"},
         {"script": "test_l2_gate.py", "args": ["--fast"], "token": "ZZL2GATE_PASS"}, {"script": "test_launch_gate.py", "args": ["--static", "--no-banked"], "token": "ZZLG_STATIC_PASS"}]
# G-DVB: EVERY parser dest of l3_train.py's train parser and how it is judged.  built = the argv value must equal what the trainer BUILT (built.json) | data = bound by sha256 in the token's data manifest
# | output = where it writes (fresh) | control = gate-only switch, FORBIDDEN in a launch argv | free = no effect on the arithmetic of the result (thread count, device), judged by nothing but its presence
DVB = {"index": "data", "ckpt": "data", "calib_table": "data", "ckpt_sha256": "built", "out": "output", "seed": "built", "arms": "built", "steps": "built", "lr": "built", "warmup": "built",
       "weight_decay": "built", "batch": "built", "gamma": "built", "save_steps": "built", "red_seed": "built", "trunk_precision": "built", "scorer_precision": "built", "tf32": "built", "calib": "built",
       "lora_lr": "built", "lora_weight_decay": "built", "train_scene_proj": "built", "micro_batch": "built", "grad_ckpt": "built", "state_every": "built", "unit_steps": "built",
       "io_threads": "free", "device": "free", "smoke_steps": "control", "build_only": "control"}
REGISTERED_BUILT = {"optimizer": "AdamW", "betas": [0.9, 0.999], "eps": 1e-8, "loss": "qfocal"}
N_FOLDS = 5


def profiles() -> dict:
    out = {}
    for name, extra in ARM_ARGV.items():
        req = {**{f: None for f in DATA_FLAGS + OUTPUT_FLAGS + FREE_BUT_REQUIRED}, **REGISTERED, **extra}
        out[name] = {"name": name, "runner": "l3", "l3_rules": True, "l3_arms": extra["--arms"], "trainer": "refe/l3_train.py", "parser_module": "l3_train", "trainer_src": "l3_train.py",
                     "namespace_funcs": ("build_config",), "live_terms": ("qfl_nc", "qfl_dac", "qfl_ep", "qfl_ttc", "qfl_c", "qfl_ddc"), "registered_lora": dict(REGISTERED_LORA), "data_flags": DATA_FLAGS, "output_flags": OUTPUT_FLAGS,
                     "forbidden_flags": CONTROL_FLAGS, "required_flags": req, "registered": dict(REGISTERED), "suite": [dict(e) for e in SUITE], "checks": CHECKS, "na_ok": ("G-CLOCK",),
                     "clock_na": "the label cache is fixed and sealed by sha256 (--index): there is no label clock", "mintable": True, "require_commit": True, "rehearsal": False,
                     "init_from_sha256": C1_SHA256, "smoke_steps": SMOKE_STEPS, "card": "PK/raw/2026-12-03-level3/PREREG_LEVEL3.md (DRAFT: not yet frozen; sec 8.2 of PREREG_LEVEL2)"}
    return out


def profile_name_for_argv(argv: list) -> str:
    import gate_token as GT
    arms, seed = GT.flag_values(argv, "--arms"), GT.flag_values(argv, "--seed")
    for name, spec in ARM_ARGV.items():
        if arms and arms[0] == spec["--arms"] and seed and int(seed[0]) == int(spec["--seed"]):
            return name
    raise SystemExit(f"REFUSED: the argv is no registered Level 3 arm (--arms {arms}, --seed {seed})")


def refusals(prof: dict, argv: list) -> list:
    """What `required_flags` cannot say: the EXACT flag set (no extra lever, none twice), every parser dest covered by G-DVB, a fresh --out."""
    import gate_token as GT
    T = importlib.import_module(prof.get("parser_module", "l3_train"))
    dests = {x.dest for x in T.build_train_parser()._actions if x.dest != "help"}
    out, name = [], prof["name"]
    no_dvb = sorted(dests - set(DVB))
    if no_dvb:
        out.append(f"{name}: parser flag(s) {no_dvb} have NO G-DVB entry (l2_gate.DVB): a new lever without its check is refused")
    if argv and not str(argv[0]).startswith("--"):
        out.append(f"{name}: the argv starts with {argv[0]!r}, which belongs to no flag")
    seen: dict = {}
    for f, v in GT.flag_pairs(argv):
        seen[f] = seen.get(f, 0) + 1
    want = set(prof["required_flags"])
    for f in sorted(set(seen) - want):
        out.append(f"{name}: the argv carries {f}, which the arm does not register (its argv is exactly {sorted(want)})")
    for f, n in sorted(seen.items()):
        if n > 1:
            out.append(f"{name}: {f} is carried {n} times")
    for f in ("--save-steps", "--arms"):
        got = GT.flag_values(argv, f)
        reg = prof["required_flags"].get(f)
        if reg is not None and got and got[0] != reg:
            out.append(f"{name} PINS {f} {reg}; the argv has {f} {got[0]}")
    o = GT.flag_values(argv, "--out")
    if o and Path(o[0]).is_dir() and any(Path(o[0]).iterdir()):
        out.append(f"{name}: --out {o[0]} exists and is not empty (a run never writes over another)")
    return out


# ============================================================================================ the checks
def _trainer_env(arm) -> dict:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="-1")
    env.pop(C.ARM_ENV, None)
    env.pop("TANITAD_L3_GATE_TOKEN", None)
    env.pop("L3_DRY_ROWS", None)
    if arm:
        env[C.ARM_ENV] = arm
    return env


def _derived(argv: list, out: Path, extra: list, drop=("--out", "--save-steps", "--device")) -> list:
    """The gate's own runs: the SAME argv, a fresh --out, the CPU (no GPU is touched by a gate), and the control switch."""
    import gate_token as GT
    keep = []
    for f, v in GT.flag_pairs(argv):
        if f not in drop:
            keep += [f, *v]
    return keep + ["--out", str(out), "--device", "cpu", *extra]


def _run_trainer(argv: list, arm) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TREE / "l3_train.py"), *argv], cwd=str(TREE), env=_trainer_env(arm), capture_output=True, text=True, encoding="utf-8", errors="replace")


def _tail(r) -> str:
    return ((r.stdout or "")[-400:] + " | " + (r.stderr or "")[-2000:]).replace("\n", " ")


def check_hyg(prof: dict, argv: list, arm=None, rehearsal=False) -> dict:
    T = importlib.import_module(prof["parser_module"])
    reasons, det = [], {}
    ns = T.build_train_parser().parse_args(argv)
    cls = T.L3Config
    if C.arm_is("l3_hyg_cfg_guard_removed", arm):
        cls = dataclasses.make_dataclass("L3ConfigUnguarded", [(f.name, f.type) for f in dataclasses.fields(T.L3Config)])
    cfg = cls(**dataclasses.asdict(T.build_config(ns)))
    try:
        cfg._g_hyg_probe_undeclared = 1
        reasons.append("L3Config ACCEPTED an undeclared attribute (the slots guard is absent)")
    except AttributeError:
        det["cfg_refuses_undeclared"] = True
    src = (TREE / prof["trainer_src"]).read_text(encoding="utf-8")
    if C.arm_is("l3_hyg_undeclared_read", arm):
        src += "\n\ndef build_config(a):\n    return a.undeclared_lever_g_hyg\n"
    dests = {x.dest for x in T.build_train_parser()._actions if x.dest != "help"}
    reads = C.namespace_reads(src, prof["namespace_funcs"])
    det["namespace_reads"] = sorted(reads)
    if reads - dests:
        reasons.append(f"the trainer reads namespace attributes its parser does not declare: {sorted(reads - dests)}")
    fields = {f.name for f in dataclasses.fields(T.L3Config)}
    if fields != dests:
        reasons.append(f"config fields != parser dests: only-config {sorted(fields - dests)}, only-parser {sorted(dests - fields)}")
    return C.verdict("G-HYG", reasons, det, arm=arm, rehearsal=rehearsal)


def dvb_reasons(prof: dict, ns, b: dict, index_logs: list, index_n_tokens: int, T, extra_dests=()) -> list:
    """PURE: argv namespace `ns` against the BUILT record `b` (built.json).  Used by check_dvb and by the tests."""
    reasons = []
    dests = set(extra_dests) | {x.dest for x in T.build_train_parser()._actions if x.dest != "help"}
    if dests - set(DVB):
        reasons.append(f"parser flag(s) {sorted(dests - set(DVB))} have no G-DVB entry: REFUSED (a new lever arrives with its check)")
    arms = [x for x in ns.arms.split(",") if x]
    want = {"seed": ns.seed, "steps": ns.steps, "batch": ns.batch, "gamma": ns.gamma, "warmup": ns.warmup, "lr": ns.lr, "weight_decay": ns.weight_decay, "arms": arms,
            "save_steps": list(T.L2._ints(ns.save_steps)), "trunk_precision": ns.trunk_precision, "scorer_precision": ns.scorer_precision, "tf32": ns.tf32, "calib": ns.calib,
            "lora_lr": ns.lora_lr, "lora_weight_decay": ns.lora_weight_decay, "train_scene_proj": ns.train_scene_proj, "micro_batch": ns.micro_batch, "grad_ckpt": ns.grad_ckpt,
            "state_every": ns.state_every, "unit_steps": ns.unit_steps}
    for k, v in want.items():
        if b.get(k) != v:
            reasons.append(f"G-DVB {k}: argv {v!r} != built {b.get(k)!r}")
    want_tf32 = l2_common.expected_tf32(ns.tf32)                           # AMENDMENT 2: the flags torch HELD when the trainer built (read back), against what --tf32 asks for
    if b.get("tf32_applied") != want_tf32:
        reasons.append(f"G-DVB tf32: --tf32 {ns.tf32} means {want_tf32}, the trainer built with torch holding {b.get('tf32_applied')!r}")
    if b.get("optimizer") != REGISTERED_BUILT["optimizer"] or b.get("loss") != REGISTERED_BUILT["loss"]:
        reasons.append(f"G-DVB optimiser/loss {b.get('optimizer')}/{b.get('loss')} != registered {REGISTERED_BUILT['optimizer']}/{REGISTERED_BUILT['loss']}")
    if list(b.get("betas") or []) != REGISTERED_BUILT["betas"] or b.get("eps") != REGISTERED_BUILT["eps"]:
        reasons.append(f"G-DVB AdamW constants {b.get('betas')}/{b.get('eps')} != registered {REGISTERED_BUILT}")
    exp_models = [f"{a}/{m}" for a in arms for m in [f"f{i}" for i in range(N_FOLDS)] + ["full"]]
    if b.get("models") != exp_models or b.get("n_models") != len(exp_models) or b.get("n_folds") != N_FOLDS:
        reasons.append(f"G-DVB models: the trainer built {b.get('n_models')} {b.get('models')!r}, the argv implies {len(exp_models)} (arms x (5 fold models + full))")
    if b.get("live_terms") != list(prof["live_terms"]):
        reasons.append(f"G-DVB live terms {b.get('live_terms')} != the six rows {list(prof['live_terms'])}")
    reg = prof.get("registered_lora", REGISTERED_LORA)
    if b.get("lora_rank") != reg["lora_rank"] or b.get("lora_placement") != reg["lora_placement"] or b.get("n_lora_modules") != 2 * (b.get("backbone_depth") or -1):
        reasons.append(f"G-DVB LoRA placement: built rank {b.get('lora_rank')} on {b.get('lora_placement')} ({b.get('n_lora_modules')} adapters, depth {b.get('backbone_depth')}) != SCORER-FT's {reg} on every block")
    if b.get("lora_tensors_shared_across_models"):
        reasons.append("G-DVB: LoRA tensors are shared across models (a fold model's adapters would see its own held-out fold through another model's updates)")
    if b.get("base_trunk_params_requiring_grad") != 0:
        reasons.append(f"G-DVB: {b.get('base_trunk_params_requiring_grad')} BASE trunk parameter(s) require grad (the base ViT-L must stay frozen; only the adapters train)")
    n_l = b.get("n_lora_params_per_model")
    badl = sorted(k for k, v in (b.get("n_lora_params_in_optimizer_per_model") or {}).items() if v != n_l)
    if badl or not n_l:
        reasons.append(f"G-DVB: {len(badl)} model(s) have a different adapter parameter count in their optimiser than the adapters hold ({n_l}) (first {badl[:2]}): adapters outside an optimiser never move")
    n_sc = (b.get("n_scene_params_in_optimizer_per_model") or {})
    if ns.train_scene_proj == 0 and any(v != 0 for v in n_sc.values()):
        reasons.append("G-DVB: --train-scene-proj 0 but scene_proj parameters are in an optimiser")
    if ns.train_scene_proj == 1 and any(v == 0 for v in n_sc.values()):
        reasons.append("G-DVB: --train-scene-proj 1 but a model has no scene_proj parameter in its optimiser")
    if b.get("dry_rows"):
        reasons.append("G-DVB: the build ran with a dry-rows pool restriction (never in a launch)")
    if b.get("trainable_modules") != ["score_q_mlp", "score_dec", "score_head"]:
        reasons.append(f"G-DVB trainable modules {b.get('trainable_modules')} are not exactly the scorer stack")
    n_each = b.get("n_trainable_params_per_model")
    bad = sorted(k for k, v in (b.get("n_params_in_optimizer_per_model") or {}).items() if v != n_each)
    if bad or not n_each:
        reasons.append(f"G-DVB: {len(bad)} model(s) have a different parameter count in their optimiser than the scorer stack ({n_each}) (first {bad[:2]}): a trainable module outside an optimiser never moves")
    red = b.get("red") or {}
    if "red" in arms:
        if red.get("red_seed") != ns.red_seed or red.get("n_fixed_points") != 0:
            reasons.append(f"G-DVB red arm: built derangement {red!r} (needs red_seed {ns.red_seed} and EXACTLY 0 fixed points)")
    elif red:
        reasons.append(f"G-DVB: no red arm is run but the trainer built a label derangement {red!r}")
    exp_fold = {lg: i % N_FOLDS for i, lg in enumerate(sorted(set(index_logs)))}
    if b.get("fold_of_log") != exp_fold:
        bad = sorted(k for k in set(exp_fold) | set(b.get("fold_of_log") or {}) if (b.get("fold_of_log") or {}).get(k) != exp_fold.get(k))
        reasons.append(f"G-DVB folds: {len(bad)} log(s) are not in the fold (sorted-name index mod 5) (first {bad[:2]})")
    if b.get("n_train_tokens") != index_n_tokens or b.get("n_logs") != len(set(index_logs)):
        reasons.append(f"G-DVB pool: the trainer built {b.get('n_train_tokens')} tokens / {b.get('n_logs')} logs, the sealed index holds {index_n_tokens} / {len(set(index_logs))}")
    if b.get("ckpt_sha256") != prof["init_from_sha256"] or ns.ckpt_sha256 != prof["init_from_sha256"]:
        reasons.append(f"G-DVB checkpoint sha256: argv {ns.ckpt_sha256[:12]} / built {str(b.get('ckpt_sha256'))[:12]} is not C1's {prof['init_from_sha256'][:12]} (MODEL_REGISTRY 14.6)")
    if not b.get("trunk_state_sha256_before"):
        reasons.append("G-DVB: no trunk state sha256 recorded (CTRL-FROZEN needs the before value)")
    return reasons


def check_dvb(prof: dict, argv: list, work: Path, data: dict, arm=None, rehearsal=False) -> dict:
    T = importlib.import_module(prof["parser_module"])
    reasons, det = [], {}
    ns = T.build_train_parser().parse_args(argv)
    r = _run_trainer(_derived(argv, work / "build", ["--build-only"], drop=("--out", "--device")), arm)
    det["build_rc"] = r.returncode
    bj = work / "build" / "built.json"
    if r.returncode != 0 or "ZZL3_BUILD_OK" not in r.stdout or not bj.is_file():
        reasons.append(f"the BUILD run failed (rc {r.returncode}): {_tail(r)}")
        return C.verdict("G-DVB", reasons, det, arm=arm, rehearsal=rehearsal)
    b = json.loads(bj.read_text(encoding="utf-8"))
    import csv
    rows = list(csv.DictReader(open(ns.index, newline="", encoding="utf-8")))
    extra = ("undeclared_new_lever",) if C.arm_is("l3_dvb_new_flag", arm) else ()
    reasons += dvb_reasons(prof, ns, b, [x["log"] for x in rows], len(rows), T, extra)
    det["built"] = {k: b.get(k) for k in ("seed", "arms", "steps", "lr", "warmup", "weight_decay", "batch", "gamma", "save_steps", "n_models", "n_trainable_params_per_model", "red")}
    return C.verdict("G-DVB", reasons, det, arm=arm, rehearsal=rehearsal, inputs_read={f: data[f] for f in DATA_FLAGS if f in data})


def _metrics(p: Path) -> list:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()] if p.is_file() else []


def live_reasons(M: list, n_models_expected: int, terms, zg: dict, frozen: dict, n_param_tensors: int, expected_ntok=None, n_lora: int = 0) -> list:
    """PURE: the smoke's metrics + ctrl_frozen.json against G-LIVE.  Every declared loss term finite; EVERY trainable group (scorer tensors, EVERY LoRA tensor) a finite NON-ZERO gradient; EVERY output row of
    score_head a non-zero gradient (a deleted per-term loss line leaves its row at exactly 0.0); the FROZEN base trunk EXACTLY 0.0 (the zero control); ZG on scorer + LoRA; trunk state sha unchanged."""
    reasons = []
    if len(M) != SMOKE_STEPS:
        reasons.append(f"the smoke logged {len(M)} steps, not {SMOKE_STEPS}")
    for m in M:
        if m.get("trunk_grad_abs") != 0.0:
            reasons.append(f"step {m.get('step')}: the frozen base trunk received gradient {m.get('trunk_grad_abs')} (must be EXACTLY 0.0: the zero control)")
        if len(m["models"]) != n_models_expected:
            reasons.append(f"step {m.get('step')}: {len(m['models'])} models logged, {n_models_expected} built")
        for k, rec in m["models"].items():
            if expected_ntok is not None and rec.get("n_tok") != expected_ntok[m["step"]][k]:
                reasons.append(f"step {m.get('step')} {k}: it learned from {rec.get('n_tok')} tokens, the fold rule allows {expected_ntok[m['step']][k]} (a fold model must not see its own fold)")
            if rec.get("skipped"):
                continue
            for t in list(terms) + ["loss"]:
                if t not in rec or not np.isfinite(rec[t]):
                    reasons.append(f"step {m.get('step')} {k}: declared loss term {t!r} absent or non-finite")
            if not rec.get("grad_abs", 0.0) > 0.0 or not np.isfinite(rec.get("grad_abs", float("nan"))):
                reasons.append(f"step {m.get('step')} {k}: no finite non-zero scorer gradient")
            if rec.get("n_params_with_grad") != n_param_tensors:
                reasons.append(f"step {m.get('step')} {k}: {rec.get('n_params_with_grad')} scorer tensors received a gradient, the scorer stack has {n_param_tensors}")
            if not rec.get("lora_grad_abs", 0.0) > 0.0 or rec.get("n_lora_with_grad") != n_lora or rec.get("n_lora") != n_lora:
                reasons.append(f"step {m.get('step')} {k}: {rec.get('n_lora_with_grad')} of {rec.get('n_lora')} LoRA tensors received a non-zero gradient (the model holds {n_lora}): the trunk is not being trained")
            rows = rec.get("head_row_grad_abs") or []
            dead = [i for i, v in enumerate(rows) if not v > 0.0]
            if len(rows) != len(terms) or dead:
                reasons.append(f"step {m.get('step')} {k}: score_head row(s) {dead} (of {len(rows)}) got NO gradient: that row's per-term loss is not in the loss")
            if rec.get("frozen_trunk_grad_abs") != 0.0:
                reasons.append(f"step {m.get('step')} {k}: frozen trunk gradient {rec.get('frozen_trunk_grad_abs')} (zero control)")
    if not zg.get("all_nonzero", False):
        reasons.append(f"ZG: {zg.get('n_bad')} trainable parameter(s) (scorer / LoRA / scene) have no / zero exp_avg after the smoke (first {zg.get('zero_or_missing', [])[:3]})")
    if not frozen.get("unchanged", False):
        reasons.append("CTRL-FROZEN: the base trunk state sha256 changed")
    if frozen.get("optimizer_param_ids_in_trunk", 1) != 0:
        reasons.append(f"CTRL-FROZEN: {frozen.get('optimizer_param_ids_in_trunk')} base-trunk parameter(s) are in an optimiser")
    if frozen.get("trunk_params_requiring_grad", 1) != 0:
        reasons.append(f"CTRL-FROZEN: {frozen.get('trunk_params_requiring_grad')} base-trunk parameter(s) require grad")
    return reasons


def expected_ntok(index_rows: list, ns, T) -> dict:
    """PURE: {1-based step: {model key: how many tokens of that step's batch the model may learn from}}, from the sealed index alone (folds = sorted log name mod 5; the seed's batch plan over the pool in
    canonical (log, token) order).  The fold mask is judged against this, so a fold model that trains on its own held-out fold (`l2_fold_leak`) is RED."""
    rows = sorted(index_rows, key=lambda r: (r["log"], r["token"]))
    logs = sorted({r["log"] for r in rows})
    fold_of = {lg: i % N_FOLDS for i, lg in enumerate(logs)}
    fold = np.array([fold_of[r["log"]] for r in rows])
    plan = T.L2.batch_plan(len(rows), ns.batch, SMOKE_STEPS, ns.seed)
    arms = [x for x in ns.arms.split(",") if x]
    out = {}
    for u, idx in enumerate(plan, 1):
        f = fold[idx]
        out[u] = {f"{a}/{m}": (len(idx) if m == "full" else int((f != int(m[1:])).sum())) for a in arms for m in [f"f{i}" for i in range(N_FOLDS)] + ["full"]}
    return out


def check_live(prof: dict, argv: list, smoke: Path, r, data: dict, arm=None, rehearsal=False) -> dict:
    reasons, det = [], {"smoke_rc": r.returncode}
    if r.returncode != 0:
        reasons.append(f"the real-data smoke failed (rc {r.returncode}): {_tail(r)}")
        return C.verdict("G-LIVE", reasons, det, arm=arm, rehearsal=rehearsal)
    M = _metrics(smoke / "metrics.jsonl")
    cf = json.loads((smoke / "ctrl_frozen.json").read_text(encoding="utf-8"))
    b = json.loads((smoke / "built.json").read_text(encoding="utf-8"))
    import csv
    ns = importlib.import_module(prof["parser_module"]).build_train_parser().parse_args(argv)
    rows = list(csv.DictReader(open(ns.index, newline="", encoding="utf-8")))
    exp = expected_ntok(rows, ns, importlib.import_module(prof["parser_module"]))
    reasons += live_reasons(M, b["n_models"], prof["live_terms"], cf["zg"], cf["frozen"], b["n_scorer_param_tensors"], exp, n_lora=b["n_lora_tensors_per_model"])
    det["steps"] = len(M)
    return C.verdict("G-LIVE", reasons, det, arm=arm, rehearsal=rehearsal, inputs_read={f: data[f] for f in DATA_FLAGS if f in data})


def check_eval(prof: dict, smoke: Path, r, arm=None, rehearsal=False) -> dict:
    reasons, det = [], {}
    pj = smoke / "probe.json"
    if r.returncode != 0 or not pj.is_file():
        reasons.append(f"no smoke probe (rc {r.returncode})")
        return C.verdict("G-EVAL", reasons, det, arm=arm, rehearsal=rehearsal)
    p = json.loads(pj.read_text(encoding="utf-8"))
    det.update(p)
    # the OOF loader builds the SAME FUNCTION as the trainer (saved checkpoint -> identical scorer AND adapter tensors) and the saved step 0 IS C1 (identity at init: scorer and adapters)
    for key, what in (("max_abs_param_loaded_vs_memory", "scorer parameters (loaded vs trainer memory)"), ("max_abs_param_step0_vs_c1", "step-0 scorer vs C1's"),
                      ("max_abs_lora_loaded_vs_memory", "LoRA adapters (loaded vs trainer memory)"), ("max_abs_lora_step0_vs_c1", "step-0 LoRA adapters vs C1's")):
        if p.get(key) != EVAL_EXACT:
            reasons.append(f"{what} differ by {p.get(key)} (must be EXACTLY 0.0)")
    if not p["max_abs_logit_loaded_vs_memory"] <= EVAL_LOGIT_TOL or not p["max_abs_logit_step0_vs_c1"] <= EVAL_LOGIT_TOL:
        reasons.append(f"logits: loaded vs memory {p['max_abs_logit_loaded_vs_memory']:.3g}, step 0 vs C1 {p['max_abs_logit_step0_vs_c1']:.3g} > {EVAL_LOGIT_TOL}")
    return C.verdict("G-EVAL", reasons, det, arm=arm, rehearsal=rehearsal)


# G-CKPT determinism compares metrics.jsonl CONTENT, not bytes: these keys are resource measurements (wall clock, allocator peak), never training
# content, and can never repeat.  MM 2026-12-04: the pod mint FAILED G-CKPT on `step_s` alone (12/12 model states bit-identical at steps 2 and 4;
# the tiny test model steps in < 1 ms so `round(step_s, 3)` read 0.0 in both runs and the tests never saw it).  Pinned by test_l3_gate.py.
VOLATILE_METRIC_KEYS = ("step_s", "cuda_max_gb")


def metrics_content(path: Path) -> list:
    """metrics.jsonl as parsed rows with the top-level VOLATILE_METRIC_KEYS removed; every other field (losses, gradients, counts) compared exactly."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            for k in VOLATILE_METRIC_KEYS:
                r.pop(k, None)
            rows.append(r)
    return rows


def _state_sha(path: Path, key: str) -> str:
    """sha256 over one member's FULL saved state (scorer + LoRA + scene_proj), sorted keys."""
    import torch
    import hashlib
    st = torch.load(path, map_location="cpu", weights_only=False)["models"][key]
    h = hashlib.sha256()
    for part in ("scorer", "lora", "scene_proj"):
        sd = st.get(part) or {}
        for n in sorted(sd):
            h.update(f"{part}/{n}".encode())
            h.update(sd[n].contiguous().numpy().tobytes())
    return h.hexdigest()


def check_ckpt(prof: dict, argv: list, work: Path, arm=None, rehearsal=False) -> dict:
    reasons, det = [], {}
    runs = {}
    for nm, n, sv in (("A1", 4, "0,2,4"), ("A2", 4, "0,2,4"), ("B", 2, "0,2")):
        out = work / f"ckpt_{nm}"
        r = _run_trainer(_derived(argv, out, ["--smoke-steps", str(n), "--save-steps", sv]), arm)
        runs[nm] = out
        if r.returncode != 0:
            reasons.append(f"ckpt run {nm} failed (rc {r.returncode}): {_tail(r)}")
    if reasons:
        return C.verdict("G-CKPT", reasons, det, arm=arm, rehearsal=rehearsal)
    import torch
    sA1 = torch.load(runs["A1"] / "ckpt" / "step00004.pt", map_location="cpu", weights_only=False)["models"]
    det["format"] = "l3-v1"
    keys = sorted(sA1)
    shA1 = {k: _state_sha(runs["A1"] / "ckpt" / "step00004.pt", k) for k in keys}
    shA2 = {k: _state_sha(runs["A2"] / "ckpt" / "step00004.pt", k) for k in keys}
    det["n_models"] = len(keys)
    if shA1 != shA2 or metrics_content(runs["A1"] / "metrics.jsonl") != metrics_content(runs["A2"] / "metrics.jsonl"):
        reasons.append("determinism: two runs of the same argv differ")
    if any(_state_sha(runs["A1"] / "ckpt" / "step00002.pt", k) != _state_sha(runs["B"] / "ckpt" / "step00002.pt", k) for k in keys):
        reasons.append("prefix: the step-2 models of a 4-step run are not the final models of a 2-step run")
    m = torch.load(runs["A1"] / "ckpt" / "step00004.pt", map_location="cpu", weights_only=False)
    if m.get("ckpt_sha256") != prof["init_from_sha256"]:
        reasons.append(f"checkpoint meta: init {str(m.get('ckpt_sha256'))[:12]} is not C1's")
    return C.verdict("G-CKPT", reasons, det, arm=arm, rehearsal=rehearsal)


def run_checks(prof: dict, argv: list, pkg, out_dir: Path, *, want, emit, arm=None, rehearsal=False, data=None, suite=None) -> None:
    """launch_gate.run_checks's branch for runner == "l2".  Writes evidence through `emit` (the gate's own writer)."""
    data = data or {}
    work = Path(out_dir) / "work" / f"l3_{time.time_ns()}"
    work.mkdir(parents=True, exist_ok=True)
    if "G-HYG" in want:
        emit(check_hyg(prof, argv, arm=arm, rehearsal=rehearsal))
    if "G-DVB" in want:
        emit(check_dvb(prof, argv, work, data, arm=arm, rehearsal=rehearsal))
    smoke, r = work / "smoke", None
    if "G-LIVE" in want or "G-EVAL" in want:
        r = _run_trainer(_derived(argv, smoke, ["--smoke-steps", str(SMOKE_STEPS), "--save-steps", f"0,{SMOKE_STEPS}"]), arm)
    if "G-LIVE" in want:
        emit(check_live(prof, argv, smoke, r, data, arm=arm, rehearsal=rehearsal))
    if "G-EVAL" in want:
        emit(check_eval(prof, smoke, r, arm=arm, rehearsal=rehearsal))
    if "G-CKPT" in want:
        emit(check_ckpt(prof, argv, work, arm=arm, rehearsal=rehearsal))
    if "G-SUITE" in want:
        emit(suite() if suite is not None else C.check_suite(prof, arm=arm, rehearsal=rehearsal))
    if "G-CLOCK" in want:
        emit(C.evidence("G-CLOCK", "NA", [prof.get("clock_na", "no label clock")], {}, arm=arm, rehearsal=rehearsal))
