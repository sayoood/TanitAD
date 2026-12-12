#!/usr/bin/env python3
"""SSPOOL launch-gate profiles, refusals and checks (PREREG_SSPOOL.md section 6 + 8; MM resolutions Q1, Q7; CLAUDE.md "NO TRAINING LAUNCH WITHOUT A LAUNCH-GATE PASS", PI 2026-09-26).  STAGED, NOT APPLIED.
Derived from refe/l2_gate.py (Level 2's checks, imported where they are pure, copied where the card's union pool changes the rule).  l2_gate.py is NOT edited: Level 2's own profiles and fingerprints do not move.
Lands as refe/ssp_gate.py with the 3-hunk launch_gate.py hook in launch_gate_ssp.diff.

Profiles (NEW dicts), routed by `runner == "ssp"`; the profile is named by (--arms, --seed, --pool) and runs on the POD (--device cuda; the trainer refuses a CUDA device that is not the card's A5000):
  refe_ss_s0red   `--seed 0 --arms s0,red --pool union`   SS_s0 + SS_red   (index_ss: the real 7,760 rows + the SimScale rows; folds by section 2.2)
  refe_ss_s1      `--seed 1 --arms s1 --pool union`        SS_s1            (built, trained only if SS_s0 is CV-eligible: R7)
  refe_l2p_s0red  `--seed 0 --arms s0,red --pool real`     L2p_s0 + L2p_red (Level 2's recipe on the real pool alone, on the pod: R5, Q2)
  refe_l2p_s1     `--seed 1 --arms s1 --pool real`         L2p_s1           (built, trained only if SS_s0 is CV-eligible and comp is L2p: Q3)
REFe-BCE (PREREG_REFE_BCE.md, 2026-12-12): the same two s0,red arms with ONE changed registered value, `--gamma 0.0` (plain BCE) in place of 2.0.  The profile is named by (--arms, --seed, --pool, --gamma):
  refe_l2pbce_s0red  `--seed 0 --arms s0,red --pool real  --gamma 0.0`    refe_ssbce_s0red  `--seed 0 --arms s0,red --pool union --gamma 0.0`
  Each profile refuses the other's gamma (the argv's --gamma is compared numerically with the profile's own).  Their G-DVB gamma regression arm is l2_gamma_on (built 2.0 under an argv that says 0.0); the
  old arm l2_gamma_off does nothing at gamma 0.  The four SSPOOL profiles keep l2_gamma_off and their dicts are byte-identical to the SSPOOL landing (see gamma_regression_arm).
Pinned (not free): setting (b) --trunk-precision fp32 --scorer-precision fp32 --tf32 on --calib table, --device cuda, and every REGISTERED value of Level 2.  Free but required and BOUND by the token: --state-every, --unit-steps.

Checks: G-HYG, G-DVB, G-LIVE, G-EVAL, G-CKPT, G-RESUME (Q1), G-PODIDX (Q7), G-SUITE (G-CLOCK NA: the label cache is fixed and sealed).  Each has a deliberate-regression arm (TANITAD_GATE_ARM) that must make it FAIL:
  G-DVB   every Level 2 arm that still applies, plus ssp_pool_flag_ignored (the built record echoes --pool instead of what the index holds), ssp_state_every_ignored | ssp_unit_steps_ignored (the resume levers)
  G-RESUME ssp_resume_opt_lost | ssp_resume_lr_restart  (N steps straight vs N/2 + exit + resume + N/2: tensors, losses, final state)
  G-PODIDX ssp_pod_frame_missing (a frame path that does not exist is added to the check)
Every parser dest has a DVB entry; a dest without one is REFUSED by the gate itself (a new lever arrives with its check).

    python launch_gate.py refusals --profile refe_ss_s0red --args "$ARGS"
    python launch_gate.py run --profile refe_ss_s0red --pkg <pkg> --args "$ARGS" --out-dir <gate dir> --commit <landed 40-hex>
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
for _p in (HERE, HERE.parent):                                   # staged: beside l2_common ; landed: everything beside this file in refe/
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import l2_common  # noqa: E402,F401  (puts the parent machinery on sys.path)
import l2_gate as L2G  # noqa: E402
import l2_train as L2  # noqa: E402
import ssp_common as S  # noqa: E402
TREE = HERE if (HERE / "ssp_train.py").is_file() else HERE.parent      # where the trainer lives: beside this file once landed
import numpy as np  # noqa: E402
import gate_checks as C  # noqa: E402
import safehead_data as D  # noqa: E402

C1_SHA256 = L2G.C1_SHA256
DATA_FLAGS = L2G.DATA_FLAGS
OUTPUT_FLAGS = L2G.OUTPUT_FLAGS
CONTROL_FLAGS = ("--smoke-steps", "--build-only", "--smoke-unit")
SETTING_B = {"--trunk-precision": "fp32", "--scorer-precision": "fp32", "--tf32": "on", "--calib": "table"}        # card section 3 / section 6: pinned, no sweep
REGISTERED = {**L2G.REGISTERED, **SETTING_B, "--device": "cuda"}
FREE_BUT_REQUIRED = ("--io-threads", "--state-every", "--unit-steps")
ARM_ARGV = {"refe_ss_s0red": {"--seed": "0", "--arms": "s0,red", "--pool": "union"}, "refe_ss_s1": {"--seed": "1", "--arms": "s1", "--pool": "union"},
            "refe_l2p_s0red": {"--seed": "0", "--arms": "s0,red", "--pool": "real"}, "refe_l2p_s1": {"--seed": "1", "--arms": "s1", "--pool": "real"}}
BCE_GAMMA = "0.0"                      # PREREG_REFE_BCE section 2: the ONE changed flag
BCE_ARM_ARGV = {"refe_l2pbce_s0red": {"--seed": "0", "--arms": "s0,red", "--pool": "real", "--gamma": BCE_GAMMA},
                "refe_ssbce_s0red": {"--seed": "0", "--arms": "s0,red", "--pool": "union", "--gamma": BCE_GAMMA}}
ARM_ARGV.update(BCE_ARM_ARGV)
CHECKS = ("G-HYG", "G-DVB", "G-LIVE", "G-EVAL", "G-CKPT", "G-RESUME", "G-PODIDX", "G-SUITE")
SMOKE_STEPS = L2G.SMOKE_STEPS
RESUME_STEPS = 2                       # G-RESUME: N = 2 steps straight vs 1 + exit + resume + 1 (the second Adam step reads the restored moments and the schedule step)
EVAL_EXACT = L2G.EVAL_EXACT
EVAL_LOGIT_TOL = L2G.EVAL_LOGIT_TOL
SUITE = [{"script": "test_ssp_train.py", "args": ["--fast"], "token": "ZZSSPTRAIN_PASS"}, {"script": "test_ssp_folds.py", "args": ["--fast"], "token": "ZZSSPFOLDS_PASS"},
         {"script": "test_ssp_gate.py", "args": ["--fast"], "token": "ZZSSPGATE_PASS"}, {"script": "test_ssp_pod.py", "args": ["--fast"], "token": "ZZSSPPOD_PASS"},
         {"script": "test_l2_train.py", "args": ["--fast"], "token": "ZZL2TRAIN_PASS"}, {"script": "test_l2_data.py", "args": ["--fast"], "token": "ZZL2DATA_PASS"},
         {"script": "test_l2_gate.py", "args": ["--fast"], "token": "ZZL2GATE_PASS"}, {"script": "test_launch_gate.py", "args": ["--static", "--no-banked"], "token": "ZZLG_STATIC_PASS"}]
# G-DVB: EVERY parser dest of ssp_train.py's train parser and how it is judged (Level 2's table + the SSPOOL levers).  built | data | output | control | free: see l2_gate.DVB
DVB = {**L2G.DVB, "pool": "built", "state_every": "built", "unit_steps": "built", "smoke_unit": "control"}
REGISTERED_BUILT = L2G.REGISTERED_BUILT
N_FOLDS = S.N_FOLDS


def profiles() -> dict:
    out = {}
    for name, extra in ARM_ARGV.items():
        req = {**{f: None for f in DATA_FLAGS + OUTPUT_FLAGS + FREE_BUT_REQUIRED}, **REGISTERED, **extra}
        reg = {**REGISTERED, **{k: v for k, v in extra.items() if k == "--gamma"}}             # a BCE profile registers its own gamma; the four SSPOOL profiles register Level 2's, as landed
        out[name] = {"name": name, "runner": "ssp", "ssp_rules": True, "ssp_arms": extra["--arms"], "ssp_pool": extra["--pool"], "trainer": "refe/ssp_train.py", "parser_module": "ssp_train",
                     "trainer_src": "ssp_train.py", "namespace_funcs": ("build_config",), "live_terms": ("qfl_nc", "qfl_dac", "qfl_ep", "qfl_ttc", "qfl_c", "qfl_ddc"), "data_flags": DATA_FLAGS,
                     "output_flags": OUTPUT_FLAGS, "forbidden_flags": CONTROL_FLAGS, "required_flags": req, "registered": reg, "suite": [dict(e) for e in SUITE], "checks": CHECKS,
                     "na_ok": ("G-CLOCK",), "clock_na": "the label cache is fixed and sealed by sha256 (--index): there is no label clock", "mintable": True, "require_commit": True, "rehearsal": False,
                     "init_from_sha256": C1_SHA256, "smoke_steps": SMOKE_STEPS, "device_substr": S.POD_DEVICE_SUBSTR, "check_frames": True,
                     "card": "simscale/card/PREREG_SSPOOL.md (sha256 67f8a7d7...)"}
        if name in BCE_ARM_ARGV:
            out[name]["gamma_regression_arm"] = "l2_gamma_on"
            out[name]["card"] = "raw/2026-12-12-refe-bce/PREREG_REFE_BCE.md (parents: PREREG_SSPOOL.md + AMENDMENT_1, PREREG_LEVEL2.md)"
    return out


def gamma_regression_arm(prof: dict) -> str:
    """The G-DVB regression arm that turns the gamma check RED for this profile: l2_gamma_off (built 0 under an argv that says 2.0) is a no-op at gamma 0, so the BCE profiles use its mirror."""
    return prof.get("gamma_regression_arm", "l2_gamma_off")


def _same_gamma(a, b) -> bool:
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def profile_name_for_argv(argv: list) -> str:
    import gate_token as GT
    arms, seed, pool, gamma = GT.flag_values(argv, "--arms"), GT.flag_values(argv, "--seed"), GT.flag_values(argv, "--pool"), GT.flag_values(argv, "--gamma")
    for name, spec in ARM_ARGV.items():
        if (arms and arms[0] == spec["--arms"] and seed and int(seed[0]) == int(spec["--seed"]) and pool and pool[0] == spec["--pool"]
                and gamma and _same_gamma(gamma[0], spec.get("--gamma", REGISTERED["--gamma"]))):          # REFe-BCE: gamma tells the BCE arms from the SSPOOL arms
            return name
    raise SystemExit(f"REFUSED: the argv is no registered SSPOOL / REFe-BCE arm (--arms {arms}, --seed {seed}, --pool {pool}, --gamma {gamma})")


def refusals(prof: dict, argv: list) -> list:
    """What `required_flags` cannot say: the EXACT flag set (no extra lever, none twice), every parser dest covered by G-DVB, a fresh --out, a resumable pod run."""
    import gate_token as GT
    T = importlib.import_module(prof.get("parser_module", "ssp_train"))
    dests = {x.dest for x in T.build_train_parser()._actions if x.dest != "help"}
    out, name = [], prof["name"]
    no_dvb = sorted(dests - set(DVB))
    if no_dvb:
        out.append(f"{name}: parser flag(s) {no_dvb} have NO G-DVB entry (ssp_gate.DVB): a new lever without its check is refused")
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
    for f in ("--save-steps", "--arms", "--pool"):
        got = GT.flag_values(argv, f)
        reg = prof["required_flags"].get(f)
        if reg is not None and got and got[0] != reg:
            out.append(f"{name} PINS {f} {reg}; the argv has {f} {got[0]}")
    got = GT.flag_values(argv, "--gamma")                                                        # REFe-BCE: the other profile's gamma is refused here, numerically as launch_gate's required_flags are
    if got and not _same_gamma(got[0], prof["required_flags"]["--gamma"]):
        out.append(f"{name} PINS --gamma {prof['required_flags']['--gamma']}; the argv has --gamma {got[0]}")
    for f, reg in SETTING_B.items():
        got = GT.flag_values(argv, f)
        if got and got[0] != reg:
            out.append(f"{name} PINS setting (b): {f} {reg}; the argv has {f} {got[0]}")
    for f in ("--state-every", "--unit-steps"):
        got = GT.flag_values(argv, f)
        try:
            ok = bool(got) and int(got[0]) >= 1
        except ValueError:
            ok = False
        if got and not ok:
            out.append(f"{name}: {f} must be >= 1 on the pod (Q1: every pod run is resumable in units); the argv has {f} {got[0]}")
    o = GT.flag_values(argv, "--out")
    if o and Path(o[0]).is_dir() and any(Path(o[0]).iterdir()):
        out.append(f"{name}: --out {o[0]} exists and is not empty (a run never writes over another)")
    return out


# ============================================================================================ the checks
def _trainer_env(arm) -> dict:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="-1")
    env.pop(C.ARM_ENV, None)
    env.pop("TANITAD_SS_GATE_TOKEN", None)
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
    return subprocess.run([sys.executable, str(TREE / "ssp_train.py"), *argv], cwd=str(TREE), env=_trainer_env(arm), capture_output=True, text=True, encoding="utf-8", errors="replace")


def _tail(r) -> str:
    return ((r.stdout or "")[-400:] + " | " + (r.stderr or "")[-2000:]).replace("\n", " ")


def check_hyg(prof: dict, argv: list, arm=None, rehearsal=False) -> dict:
    T = importlib.import_module(prof["parser_module"])
    reasons, det = [], {}
    ns = T.build_train_parser().parse_args(argv)
    cls = T.SSConfig
    if C.arm_is("l2_hyg_cfg_guard_removed", arm):
        cls = dataclasses.make_dataclass("SSConfigUnguarded", [(f.name, f.type) for f in dataclasses.fields(T.SSConfig)])
    cfg = cls(**dataclasses.asdict(T.build_config(ns)))
    try:
        cfg._g_hyg_probe_undeclared = 1
        reasons.append("SSConfig ACCEPTED an undeclared attribute (the slots guard is absent)")
    except AttributeError:
        det["cfg_refuses_undeclared"] = True
    src = (TREE / prof["trainer_src"]).read_text(encoding="utf-8")
    if C.arm_is("l2_hyg_undeclared_read", arm):
        src += "\n\ndef build_config(a):\n    return a.undeclared_lever_g_hyg\n"
    dests = {x.dest for x in T.build_train_parser()._actions if x.dest != "help"}
    reads = C.namespace_reads(src, prof["namespace_funcs"])
    det["namespace_reads"] = sorted(reads)
    if reads - dests:
        reasons.append(f"the trainer reads namespace attributes its parser does not declare: {sorted(reads - dests)}")
    fields = {f.name for f in dataclasses.fields(T.SSConfig)}
    if fields != dests:
        reasons.append(f"config fields != parser dests: only-config {sorted(fields - dests)}, only-parser {sorted(dests - fields)}")
    return C.verdict("G-HYG", reasons, det, arm=arm, rehearsal=rehearsal)


def dvb_reasons(prof: dict, ns, b: dict, index_rows: list, T, extra_dests=()) -> list:
    """PURE: argv namespace `ns` against the BUILT record `b` (built.json) and the sealed index's rows.  = l2_gate.dvb_reasons with (a) the card's section 2.2 fold rule in place of the sorted-name rule,
    (b) the SSPOOL levers (--pool, --state-every, --unit-steps), (c) the pool's SimScale / real row counts read from the INDEX and compared with what the trainer built."""
    reasons = []
    dests = set(extra_dests) | {x.dest for x in T.build_train_parser()._actions if x.dest != "help"}
    if dests - set(DVB):
        reasons.append(f"parser flag(s) {sorted(dests - set(DVB))} have no G-DVB entry: REFUSED (a new lever arrives with its check)")
    arms = [x for x in ns.arms.split(",") if x]
    want = {"seed": ns.seed, "steps": ns.steps, "batch": ns.batch, "gamma": ns.gamma, "warmup": ns.warmup, "lr": ns.lr, "weight_decay": ns.weight_decay, "arms": arms,
            "save_steps": list(T.L2._ints(ns.save_steps)), "trunk_precision": ns.trunk_precision, "scorer_precision": ns.scorer_precision, "tf32": ns.tf32, "calib": ns.calib,
            "state_every": ns.state_every, "unit_steps": ns.unit_steps}
    for k, v in want.items():
        if b.get(k) != v:
            reasons.append(f"G-DVB {k}: argv {v!r} != built {b.get(k)!r}")
    want_tf32 = l2_common.expected_tf32(ns.tf32)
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
    # ---- the pool and its folds (card sections 2.1, 2.2)
    n_ss = sum(S.is_ss(r) for r in index_rows)
    kind = "union" if n_ss else "real"
    if ns.pool != kind:
        reasons.append(f"G-DVB pool: argv --pool {ns.pool} but the sealed index holds {n_ss} SimScale row(s) of {len(index_rows)} (that is a {kind} pool)")
    if b.get("pool_kind") != kind:
        reasons.append(f"G-DVB pool: the trainer built pool_kind {b.get('pool_kind')!r}, the index is a {kind} pool")
    if b.get("n_simscale_rows") != n_ss or b.get("n_real_rows") != len(index_rows) - n_ss:
        reasons.append(f"G-DVB pool: the trainer built {b.get('n_real_rows')} real + {b.get('n_simscale_rows')} SimScale rows, the sealed index holds {len(index_rows) - n_ss} + {n_ss}")
    reasons += ["G-DVB " + x for x in S.fold_rule_reasons(index_rows, b.get("fold_of_log"), b.get("n_log_fold_pairs"))]
    n_logs = len({r["log"] for r in index_rows})
    if b.get("n_train_tokens") != len(index_rows) or b.get("n_logs") != n_logs:
        reasons.append(f"G-DVB pool: the trainer built {b.get('n_train_tokens')} tokens / {b.get('n_logs')} logs, the sealed index holds {len(index_rows)} / {n_logs}")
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
    if r.returncode != 0 or "ZZSSP_BUILD_OK" not in r.stdout or not bj.is_file():
        reasons.append(f"the BUILD run failed (rc {r.returncode}): {_tail(r)}")
        return C.verdict("G-DVB", reasons, det, arm=arm, rehearsal=rehearsal)
    b = json.loads(bj.read_text(encoding="utf-8"))
    rows = S.read_index(ns.index)
    extra = ("undeclared_new_lever",) if C.arm_is("l2_dvb_new_flag", arm) else ()
    reasons += dvb_reasons(prof, ns, b, rows, T, extra)
    det["built"] = {k: b.get(k) for k in ("seed", "arms", "steps", "lr", "warmup", "weight_decay", "batch", "gamma", "save_steps", "n_models", "n_trainable_params_per_model", "red", "pool_kind",
                                          "n_real_rows", "n_simscale_rows", "n_logs", "n_log_fold_pairs", "state_every", "unit_steps", "index_sha256")}
    return C.verdict("G-DVB", reasons, det, arm=arm, rehearsal=rehearsal, inputs_read={f: data[f] for f in DATA_FLAGS if f in data})


def _metrics(p: Path) -> list:
    return L2G._metrics(p)


def expected_ntok(index_rows: list, ns, T) -> dict:
    """PURE: {1-based step: {model key: how many tokens of that step's batch the model may learn from}}, from the sealed index alone (folds = section 2.2's RULE, not the index's own fold column; the seed's batch
    plan over the pool in canonical (log, token) order).  A fold model that trains on its own held-out fold (`l2_fold_leak`) is RED."""
    rows = sorted(index_rows, key=lambda r: (r["log"], r["token"]))
    fold_of = S.expected_fold_of_log(rows)
    fold = np.array([fold_of[r["log"]] for r in rows])
    plan = L2.batch_plan(len(rows), ns.batch, SMOKE_STEPS, ns.seed)
    arms = [x for x in ns.arms.split(",") if x]
    out = {}
    for u, idx in enumerate(plan, 1):
        f = fold[idx]
        out[u] = {f"{a}/{m}": (len(idx) if m == "full" else int((f != int(m[1:])).sum())) for a in arms for m in [f"f{i}" for i in range(N_FOLDS)] + ["full"]}
    return out


def n_simscale_in_smoke(index_rows: list, ns) -> int:
    """How many SimScale rows the smoke's batches hold (from the seed's plan over the canonical pool order): the union profiles must show SimScale rows REACHING a training batch."""
    rows = sorted(index_rows, key=lambda r: (r["log"], r["token"]))
    plan = L2.batch_plan(len(rows), ns.batch, SMOKE_STEPS, ns.seed)
    return int(sum(S.is_ss(rows[int(i)]) for idx in plan for i in idx))


def check_live(prof: dict, argv: list, smoke: Path, r, data: dict, arm=None, rehearsal=False) -> dict:
    reasons, det = [], {"smoke_rc": r.returncode}
    if r.returncode != 0:
        reasons.append(f"the real-data smoke failed (rc {r.returncode}): {_tail(r)}")
        return C.verdict("G-LIVE", reasons, det, arm=arm, rehearsal=rehearsal)
    M = _metrics(smoke / "metrics.jsonl")
    cf = json.loads((smoke / "ctrl_frozen.json").read_text(encoding="utf-8"))
    b = json.loads((smoke / "built.json").read_text(encoding="utf-8"))
    ns = importlib.import_module(prof["parser_module"]).build_train_parser().parse_args(argv)
    rows = S.read_index(ns.index)
    exp = expected_ntok(rows, ns, importlib.import_module(prof["parser_module"]))
    reasons += L2G.live_reasons(M, b["n_models"], prof["live_terms"], cf["zg"], cf["frozen"], b["n_scorer_param_tensors"], exp)
    n_ss = n_simscale_in_smoke(rows, ns)
    det.update({"steps": len(M), "simscale_rows_in_smoke_batches": n_ss})
    if prof.get("ssp_pool") == "union" and n_ss == 0:
        reasons.append("G-LIVE: no SimScale row reached the smoke's training batches, so nothing shows that SimScale rows train (a union pool whose SimScale rows never enter a batch is a real-only run)")
    if prof.get("ssp_pool") == "real" and n_ss != 0:
        reasons.append(f"G-LIVE: a real pool's smoke batches hold {n_ss} SimScale row(s)")
    return C.verdict("G-LIVE", reasons, det, arm=arm, rehearsal=rehearsal, inputs_read={f: data[f] for f in DATA_FLAGS if f in data})


def check_eval(prof: dict, smoke: Path, r, arm=None, rehearsal=False) -> dict:
    return L2G.check_eval(prof, smoke, r, arm=arm, rehearsal=rehearsal)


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
    keys = sorted(sA1)
    shA1 = {k: L2G._state_sha(runs["A1"] / "ckpt" / "step00004.pt", k) for k in keys}
    shA2 = {k: L2G._state_sha(runs["A2"] / "ckpt" / "step00004.pt", k) for k in keys}
    det["n_models"] = len(keys)
    if shA1 != shA2 or (runs["A1"] / "metrics.jsonl").read_bytes() != (runs["A2"] / "metrics.jsonl").read_bytes():
        reasons.append("determinism: two runs of the same argv differ")
    if any(L2G._state_sha(runs["A1"] / "ckpt" / "step00002.pt", k) != L2G._state_sha(runs["B"] / "ckpt" / "step00002.pt", k) for k in keys):
        reasons.append("prefix: the step-2 models of a 4-step run are not the final models of a 2-step run")
    m = torch.load(runs["A1"] / "ckpt" / "step00004.pt", map_location="cpu", weights_only=False)
    if m.get("ckpt_sha256") != prof["init_from_sha256"]:
        reasons.append(f"checkpoint meta: init {str(m.get('ckpt_sha256'))[:12]} is not C1's")
    return C.verdict("G-CKPT", reasons, det, arm=arm, rehearsal=rehearsal)


def resume_reasons(straight: Path, units: Path, step: int = RESUME_STEPS) -> list:
    """PURE (file-level): the straight run's and the resumed run's step-`step` models, optimiser states, update counters, RNG state, step-`step` checkpoint and metrics lines, BIT for bit."""
    import torch
    import numpy as np_
    out = []
    ma = (straight / "metrics.jsonl").read_text(encoding="utf-8") if (straight / "metrics.jsonl").is_file() else None
    mb = (units / "metrics.jsonl").read_text(encoding="utf-8") if (units / "metrics.jsonl").is_file() else None
    if ma != mb:
        out.append("G-RESUME: the step losses differ between the straight run and the resumed run (metrics.jsonl)")
    try:
        sa = torch.load(straight / "state" / f"state_{step:05d}.pt", map_location="cpu", weights_only=False)
        sb = torch.load(units / "state" / f"state_{step:05d}.pt", map_location="cpu", weights_only=False)
    except FileNotFoundError as e:
        return out + [f"G-RESUME: a state file is missing ({Path(e.filename).name}): a run did not save the full state at step {step}"]

    def flat(x, path=""):
        if torch.is_tensor(x):
            yield path, x
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                yield from flat(x[k], f"{path}/{k}")
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                yield from flat(v, f"{path}[{i}]")
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            yield path, torch.tensor(float(x))
    n = 0
    for key in ("scorers", "opt", "n_updates"):
        A, B = dict(flat(sa[key])), dict(flat(sb[key]))
        n += len(A)
        if set(A) != set(B):
            out.append(f"G-RESUME: {key}: tensor name sets differ")
            continue
        bad = [k for k in A if A[k].shape != B[k].shape or not torch.equal(A[k], B[k])]
        if bad:
            out.append(f"G-RESUME: {key}: {len(bad)} of {len(A)} tensors differ after the resume (first {bad[:2]})")
    if not torch.equal(sa["rng"]["torch"], sb["rng"]["torch"]) or sa["rng"]["python"] != sb["rng"]["python"] or not np_.array_equal(sa["rng"]["numpy"][1], sb["rng"]["numpy"][1]):
        out.append("G-RESUME: the RNG state after the resume differs from the straight run's")
    ca = torch.load(straight / "ckpt" / f"step{step:05d}.pt", map_location="cpu", weights_only=False)["models"]
    cb = torch.load(units / "ckpt" / f"step{step:05d}.pt", map_location="cpu", weights_only=False)["models"]
    A, B = dict(flat(ca)), dict(flat(cb))
    if set(A) != set(B) or any(not torch.equal(A[k], B[k]) for k in A):
        out.append(f"G-RESUME: the step-{step} checkpoint's models differ after the resume")
    if n < 100:
        out.append(f"G-RESUME: only {n} tensors were compared: the comparison did not cover the 12 models' parameters and optimiser state")
    return out


def check_resume(prof: dict, argv: list, work: Path, arm=None, rehearsal=False) -> dict:
    """Q1 (MM resolution): N steps straight vs N/2 + checkpoint + resume + N/2, same seed, every trainable tensor and the step-N loss bit-identical.  The REAL trainer entry on the profile's own argv: one
    process runs N = 2 steps as one unit; another runs 1 step, EXITS (its state saved atomically), and a third process resumes from that state with the SAME argv for the second step.  A FAIL means each
    run must hold the GPU from step 0 to its end with no yield (a scheduling cost, not a design change)."""
    reasons, det = [], {}
    n = RESUME_STEPS
    common = ["--smoke-steps", str(n), "--save-steps", f"0,{n}"]
    A, B = work / "resume_straight", work / "resume_units"
    ra = _run_trainer(_derived(argv, A, [*common, "--smoke-unit", str(n)]), arm)
    rb1 = _run_trainer(_derived(argv, B, [*common, "--smoke-unit", str(n // 2)]), arm)
    rb2 = _run_trainer(_derived(argv, B, [*common, "--smoke-unit", str(n // 2)]), arm) if rb1.returncode == 0 else rb1
    det.update({"rc_straight": ra.returncode, "rc_unit1": rb1.returncode, "rc_unit2": rb2.returncode})
    for nm, r in (("straight", ra), ("unit 1", rb1), ("unit 2 (resume)", rb2)):
        if r.returncode != 0:
            reasons.append(f"G-RESUME: the {nm} run failed (rc {r.returncode}): {_tail(r)}")
    if not reasons:
        if "RESUME from step" not in rb2.stdout:
            reasons.append("G-RESUME: the second unit did not resume (no 'RESUME from step' line): it re-ran from step 0")
        reasons += resume_reasons(A, B, n)
    return C.verdict("G-RESUME", reasons, det, arm=arm, rehearsal=rehearsal)


def frames_missing(rows: list, extra_paths=()) -> list:
    miss = []
    for r in rows:
        for f in r["frames"].split("|"):
            if not os.path.isfile(f):
                miss.append(f)
    for f in extra_paths:
        if not os.path.isfile(f):
            miss.append(f)
    return miss


def check_podidx(prof: dict, argv: list, data: dict, arm=None, rehearsal=False) -> dict:
    """Q7 (the part a gate can read from its own argv): the pod index's frame files ALL exist, its rows obey section 2.2's fold rule, a union pool's real rows are Level 2's (src != simscale) and an L2p pool holds
    none of SimScale; the index and its sha256 are recorded.  The row-for-row comparison with the dev-box index needs that index and is `ssp_pod_check.py` (the chain's PRE stage, before step 0)."""
    import gate_token as GT
    reasons, det = [], {}
    ns = importlib.import_module(prof["parser_module"]).build_train_parser().parse_args(argv)
    rows = S.read_index(ns.index)
    det["index_sha256"] = S.sha256_file(ns.index)
    det["n_rows"] = len(rows)
    det["n_simscale_rows"] = sum(S.is_ss(r) for r in rows)
    if prof.get("check_frames", True):
        miss = frames_missing(rows, ("/nonexistent/ssp_gate_probe.jpg",) if C.arm_is("ssp_pod_frame_missing", arm) else ())
        det["n_frames_checked"] = 4 * len(rows)
        det["n_frames_missing"] = len(miss)
        if miss:
            reasons.append(f"G-PODIDX: {len(miss)} frame file(s) named by the index do not exist (first {miss[:2]})")
    reasons += ["G-PODIDX " + x for x in S.fold_rule_reasons(rows)]
    if (prof.get("ssp_pool") == "real") and det["n_simscale_rows"]:
        reasons.append(f"G-PODIDX: an L2p (real pool) index holds {det['n_simscale_rows']} SimScale row(s)")
    if len({r["token"] for r in rows}) != len(rows):
        reasons.append("G-PODIDX: duplicate tokens in the index")
    return C.verdict("G-PODIDX", reasons, det, arm=arm, rehearsal=rehearsal, inputs_read={f: data[f] for f in DATA_FLAGS if f in data})


def run_checks(prof: dict, argv: list, pkg, out_dir: Path, *, want, emit, arm=None, rehearsal=False, data=None, suite=None) -> None:
    """launch_gate.run_checks's branch for runner == "ssp".  Writes evidence through `emit` (the gate's own writer)."""
    data = data or {}
    work = Path(out_dir) / "work" / f"ssp_{time.time_ns()}"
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
    if "G-RESUME" in want:
        emit(check_resume(prof, argv, work, arm=arm, rehearsal=rehearsal))
    if "G-PODIDX" in want:
        emit(check_podidx(prof, argv, data, arm=arm, rehearsal=rehearsal))
    if "G-SUITE" in want:
        emit(suite() if suite is not None else C.check_suite(prof, arm=arm, rehearsal=rehearsal))
    if "G-CLOCK" in want:
        emit(C.evidence("G-CLOCK", "NA", [prof.get("clock_na", "no label clock")], {}, arm=arm, rehearsal=rehearsal))
