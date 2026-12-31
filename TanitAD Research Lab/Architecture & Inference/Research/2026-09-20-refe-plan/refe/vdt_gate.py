#!/usr/bin/env python3
"""VDT launch-gate profiles, refusals and checks (PREREG_VDAC_TRK section 4 "Launch gate"; CLAUDE.md "NO TRAINING LAUNCH WITHOUT A LAUNCH-GATE PASS", PI 2026-09-26).

Registered into refe/launch_gate.py's PROFILES as NEW dicts (no existing profile moves), routed by `runner == "vdt"` exactly as safehead_gate.py is:
AMENDMENT_2 (PI 2026-11-28 "50% pool"): every arm trains on POOL50 only (`--include-logs POOL50_logs.txt`, 524 logs, 49,841 keys, sha256 pinned), batch 8, `--epochs 2` (6,230 batches per
drop_last epoch, so 10,000 updates run into epoch 2 with a fresh shuffle).
  refe_vdt_s0     HT-s0   seed 0, 10,000 updates (the primary head)
  refe_vdt_s1     HT-s1   seed 1, 10,000 updates (the replicate)
  refe_vdt_shuf   HT-SHUF seed 0, 2,000 updates, `--shuffle-seed 0` (labels deranged over the training keys: the deliberate regression)
Checks: G-HYG, G-DVB, G-LIVE, G-EVAL, G-CKPT, G-SUITE (G-CLOCK: NA, the label store is pinned by sha256 and has no label clock).  Each has a deliberate-regression arm
(TANITAD_GATE_ARM) that must make the gate FAIL (refe/test_vdt.py proves every one):
  G-HYG   vdt_hyg_cfg_guard_removed | vdt_hyg_undeclared_read
  G-DVB   vdt_dvb_lr_drift (the optimiser is built at 2x the argv lr) | vdt_dvb_new_flag (a parser flag with no G-DVB entry) | vdt_dvb_shuf_fixed_point (the derangement has a fixed
          point) | VDT_MUTATE_NOEXCLUDE=1 on the trainer (the pool filter removed: HC40 and non-POOL50 keys reach the pool)
          | vdt_dvb_include_ignored (--include-logs read but not applied: the pre-AMENDMENT-2 pool of every store log minus HC40) | vdt_dvb_epochs_drift (the sampler is built for 1 epoch
          although the argv says 2: the 10,000 updates would exhaust the loader)
          | vdt_dvb_index_key_dropped (B1b: the --frame-index silently lacks one training key) | vdt_dvb_index_sha_unbound (B1b: the built record does not carry the index's sha256)
  G-LIVE  vdt_live_head_detached (the head's loss never reaches it) | VDT_MUTATE_TRUNK_LEAK (the ctx is not detached: the armed trunk parameters get a gradient)
          | VDT_MUTATE_TRUNK_DRIFT (C1's weights change during the run)
  G-EVAL  VDT_MUTATE_CTX_TAP (the head reads a ctx that is not the model's visual_ctx)
  G-CKPT  vdt_ckpt_head_dropped (the saved head is not the in-memory head)
  G-SUITE suite_failing_test

    python launch_gate.py refusals --profile refe_vdt_s0 --args "$ARGS"
    python launch_gate.py run --profile refe_vdt_s0 --pkg <pkg> --args "$ARGS" --out-dir <gate dir> --commit <landed 40-hex>
    python launch_gate.py verify --profile refe_vdt_s0 --token <PASS_*.json> --args "$ARGS" --pkg <pkg>
The frames (`--frames`) are READ by the smoke but are not a token-bound data flag (a 100,000-frame listing); `--db-root` is NOT a registered source (B1b: the registered arms read `--frame-index`, bound by sha256 as a data flag and as `--frame-index-sha256`); the label store, the exclusion list, C1, the navtest store and the
calibration table are bound by sha256 / listing.
"""
from __future__ import annotations

import dataclasses
import importlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import gate_checks as C  # noqa: E402

C1_SHA256 = "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4"          # MODEL_REGISTRY 14.6 C1 (= safehead_gate.C1_SHA256)
HC40_SHA256 = "d37db6af79d65e180b3bb33fc94eb24b1ec7dde16e7eaca5e019ccf02bcc71b9"        # PK/raw/2026-11-28-vdactrk/HC40.sha256 (the list file's bytes)
INCLUDE_SHA256 = "228af37cf052f4387e11e741138c5c09cb8eb9d2fb91f0c2184008a26da9caa1"      # PK/raw/2026-11-28-vdactrk/POOL50_logs.sha256 (the list file's bytes; AMENDMENT_2)
INCLUDE_LOGS = 524
FRAME_INDEX_SHA256 = "eddf32845a6136abb7628e3d65ca6fb673933f13be11c797074ddf9c9b73d674"     # F:/vdactrk_meta/frame_index_564.json (build_frame_index.py; B1b): the token -> 4-camera frame map for ALL 564 logs (POOL50 + HC40)
POOL_KEYS = 49841
HC40_LOGS = 40
HC40_FRAMES = 3482
STORE_SHA256 = "4a17db673b1548ba35724ab848a7dc551e4b0bc1e49c57ae93e6357454bf287a"       # aux_drivable_head.PINNED_STORE_SHA256
STORE_KEYS = 103139
HEAD_PARAMS = 2440450
DATA_FLAGS = ("--ckpt", "--exclude-logs", "--include-logs", "--frame-index", "--labels", "--navtest-store", "--calib")
OUTPUT_FLAGS = ("--out",)
CONTROL_FLAGS = ("--smoke-steps", "--smoke-batch", "--build-only")
CHECKS = ("G-HYG", "G-DVB", "G-LIVE", "G-EVAL", "G-CKPT", "G-SUITE")
LIVE_TERMS = ("bce", "huber")
SMOKE_STEPS = 3
SMOKE_BATCH = "2"                       # the gate's smoke runs C1 on a CPU: 3 updates x 2 frames x 4 cameras (a wiring test, not the recipe)
REGISTERED = {"--ckpt-sha256": C1_SHA256, "--exclude-sha256": HC40_SHA256, "--include-sha256": INCLUDE_SHA256, "--frame-index-sha256": FRAME_INDEX_SHA256, "--batch": "8", "--accum": "1", "--epochs": "2", "--lr": "0.0002", "--w-aux": "0.1", "--warmup": "50",
              "--aux-tap": "visual", "--aux-depth": "2", "--aux-feed": "off", "--backbone": "vitl16", "--workers": "3"}
ARMS = {"s0": {"seed": 0, "updates": 10000, "shuffle": None}, "s1": {"seed": 1, "updates": 10000, "shuffle": None}, "shuf": {"seed": 0, "updates": 2000, "shuffle": 0}}
PROFILE_NAME = {"s0": "refe_vdt_s0", "s1": "refe_vdt_s1", "shuf": "refe_vdt_shuf"}
CARD = "PK/raw/2026-11-28-vdactrk/PREREG_VDAC_TRK.md"
SUITE = [{"script": "test_vdt.py", "args": ["--fast"], "token": "ZZVDT_PASS"},
         {"script": "test_launch_gate.py", "args": ["--static", "--no-banked"], "token": "ZZLG_STATIC_PASS"}]
# G-DVB: EVERY parser dest of vdt_train.py and how it is judged.  A dest that is not here is REFUSED (a new lever must arrive with its check).
#   built = the argv value must equal what the trainer BUILT (built.json)   data = bound by sha256 / listing in the token's data manifest   output = where it writes (fresh)
#   free = result-neutral (read speed)                                       control = gate-only switch, FORBIDDEN in a launch argv
DVB = {"ckpt": "data", "ckpt_sha256": "built", "labels": "data", "exclude_logs": "data", "exclude_sha256": "built", "include_logs": "data", "include_sha256": "built", "navtest_store": "data", "frames": "free", "db_root": "free", "frame_index": "data", "frame_index_sha256": "built", "calib": "data",
       "out": "output", "seed": "built", "max_updates": "built", "batch": "built", "accum": "built", "epochs": "built", "lr": "built", "w_aux": "built", "warmup": "built",
       "aux_tap": "built", "aux_depth": "built", "aux_feed": "built", "shuffle_seed": "built", "backbone": "built", "workers": "free",
       "smoke_steps": "control", "smoke_batch": "control", "build_only": "control"}
REGISTERED_BUILT = {"optimizer": "AdamW", "betas": [0.9, 0.999], "weight_decay": 0.01}


def profiles(ckpt_sha256: str = C1_SHA256, exclude_sha256: str = HC40_SHA256, hc40_logs: int = HC40_LOGS, include_sha256: str = INCLUDE_SHA256, include_logs: int = INCLUDE_LOGS,
             pool_keys: int = POOL_KEYS, frame_index_sha256: str = FRAME_INDEX_SHA256) -> dict:
    out = {}
    for arm, spec in ARMS.items():
        req = {**{f: None for f in DATA_FLAGS + OUTPUT_FLAGS + ("--frames",)}, **REGISTERED, "--ckpt-sha256": ckpt_sha256, "--exclude-sha256": exclude_sha256, "--include-sha256": include_sha256, "--frame-index-sha256": frame_index_sha256,
               "--seed": str(spec["seed"]), "--max-updates": str(spec["updates"])}
        if spec["shuffle"] is not None:
            req["--shuffle-seed"] = str(spec["shuffle"])
        name = PROFILE_NAME[arm]
        out[name] = {"name": name, "runner": "vdt", "vdt_rules": True, "vdt_arm": arm, "trainer": "refe/vdt_train.py", "parser_module": "vdt_train", "trainer_src": "vdt_train.py",
                     "namespace_funcs": ("build_config", "run"), "live_terms": LIVE_TERMS, "data_flags": DATA_FLAGS, "output_flags": OUTPUT_FLAGS,
                     "forbidden_flags": CONTROL_FLAGS + (() if spec["shuffle"] is not None else ("--shuffle-seed",)), "required_flags": req,
                     "suite": [dict(e) for e in SUITE], "checks": CHECKS, "na_ok": ("G-CLOCK",),
                     "clock_na": "the label store is pinned by sha256 (aux_drivable_head.PINNED_STORE_SHA256): there is no label clock", "mintable": True, "require_commit": True,
                     "rehearsal": False, "ckpt_sha256": ckpt_sha256, "exclude_sha256": exclude_sha256, "hc40_logs": hc40_logs, "include_sha256": include_sha256, "include_logs": include_logs, "frame_index_sha256": frame_index_sha256, "pool_keys": pool_keys, "store_sha256": STORE_SHA256, "head_params": HEAD_PARAMS,
                     "smoke_steps": SMOKE_STEPS, "card": CARD}
    return out


def profile_name_for_argv(argv: list) -> str:
    import gate_token as GT
    sh = GT.flag_values(argv, "--shuffle-seed")
    if sh and int(sh[0]) >= 0:
        return PROFILE_NAME["shuf"]
    seed = GT.flag_values(argv, "--seed")
    for arm, spec in ARMS.items():
        if spec["shuffle"] is None and seed and int(seed[0]) == spec["seed"]:
            return PROFILE_NAME[arm]
    raise SystemExit(f"REFUSED: the argv is no registered VDT arm (seed {seed}, shuffle {sh})")


def refusals(prof: dict, argv: list) -> list:
    """What `required_flags` cannot say: the EXACT flag set (no extra lever, none twice), every parser dest covered by G-DVB, a fresh --out."""
    import gate_token as GT
    T = importlib.import_module(prof.get("parser_module", "vdt_train"))
    parser = T.build_parser()
    dests = {x.dest for x in parser._actions if x.dest != "help"}
    out, name = [], prof["name"]
    no_dvb = sorted(d for d in dests if d not in DVB)
    if no_dvb:
        out.append(f"{name}: parser flag(s) {no_dvb} have NO G-DVB entry (vdt_gate.DVB): a new lever without its check is refused")
    if argv and not str(argv[0]).startswith("--"):
        out.append(f"{name}: the argv starts with {argv[0]!r}, which belongs to no flag")
    seen: dict = {}
    for f, v in GT.flag_pairs(argv):
        seen[f] = seen.get(f, 0) + 1
    want = set(prof["required_flags"])
    for f in sorted(set(seen) - want):
        out.append(f"{name}: the argv carries {f}, which the arm does not register (its argv is exactly {sorted(want)})")
    for f in sorted(want - set(seen)):
        out.append(f"{name}: the argv does not NAME {f} (a flag whose default disables it must be named)")
    for f, n in sorted(seen.items()):
        if n > 1:
            out.append(f"{name}: {f} is carried {n} times")
    for f, v in prof["required_flags"].items():
        got = GT.flag_values(argv, f)
        if v is not None and got and got[0] != v:
            out.append(f"{name} PINS {f} {v}; the argv has {f} {got[0]}")
    o = GT.flag_values(argv, "--out")
    if o and Path(o[0]).is_dir() and any(Path(o[0]).iterdir()):
        out.append(f"{name}: --out {o[0]} exists and is not empty (a run never writes over another)")
    return out


# ============================================================================================ the checks
def _trainer_env(arm, extra=None) -> dict:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="-1")
    env.pop(C.ARM_ENV, None)
    env.pop("TANITAD_VDT_GATE_TOKEN", None)
    for k in ("VDT_MUTATE_NOEXCLUDE", "VDT_MUTATE_TRUNK_LEAK", "VDT_MUTATE_DROP_LOSS", "VDT_MUTATE_TRUNK_DRIFT", "VDT_MUTATE_CTX_TAP"):
        env.pop(k, None)
    if arm:
        if arm.startswith("VDT_MUTATE_"):
            env[arm] = "1"
        else:
            env[C.ARM_ENV] = arm
    env.update(extra or {})
    return env


def _derived(argv: list, out: Path, extra: list, drop=("--out",)) -> list:
    import gate_token as GT
    keep = []
    for f, v in GT.flag_pairs(argv):
        if f not in drop:
            keep += [f, *v]
    return keep + ["--out", str(out), *extra]


def _run_trainer(argv: list, arm, env_extra=None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HERE / "vdt_train.py"), *argv], cwd=str(HERE), env=_trainer_env(arm, env_extra), capture_output=True, text=True, encoding="utf-8", errors="replace")


def _tail(r) -> str:
    return ((r.stdout or "")[-400:] + " | " + (r.stderr or "")[-2000:]).replace("\n", " ")


def check_hyg(prof: dict, argv: list, arm=None, rehearsal=False) -> dict:
    T = importlib.import_module(prof["parser_module"])
    reasons, det = [], {}
    ns = T.build_parser().parse_args(argv)
    cls = T.VdtConfig
    if C.arm_is("vdt_hyg_cfg_guard_removed", arm):
        cls = dataclasses.make_dataclass("VdtConfigUnguarded", [(f.name, f.type) for f in dataclasses.fields(T.VdtConfig)])
    cfg = cls(**dataclasses.asdict(T.build_config(ns)))
    try:
        cfg._g_hyg_probe_undeclared = 1
        reasons.append("VdtConfig ACCEPTED an undeclared attribute (the frozen guard is absent)")
    except AttributeError:
        det["cfg_refuses_undeclared"] = True
    src = (HERE / prof["trainer_src"]).read_text(encoding="utf-8")
    if C.arm_is("vdt_hyg_undeclared_read", arm):
        src += "\n\ndef build_config(a):\n    return a.undeclared_lever_g_hyg\n"
    dests = {x.dest for x in T.build_parser()._actions if x.dest != "help"}
    reads = C.namespace_reads(src, prof["namespace_funcs"])
    det["namespace_reads"] = sorted(reads)
    if reads - dests:
        reasons.append(f"the trainer reads namespace attributes its parser does not declare: {sorted(reads - dests)}")
    fields = {f.name for f in dataclasses.fields(T.VdtConfig)}
    if fields != dests:
        reasons.append(f"config fields != parser dests: only-config {sorted(fields - dests)}, only-parser {sorted(dests - fields)}")
    return C.verdict("G-HYG", reasons, det, arm=arm, rehearsal=rehearsal)


def check_dvb(prof: dict, argv: list, work: Path, data: dict, arm=None, rehearsal=False) -> dict:
    T = importlib.import_module(prof["parser_module"])
    reasons, det = [], {}
    parser = T.build_parser()
    dests = {x.dest for x in parser._actions if x.dest != "help"}
    if C.arm_is("vdt_dvb_new_flag", arm):
        dests.add("undeclared_new_lever")
    if dests - set(DVB):
        reasons.append(f"parser flag(s) {sorted(dests - set(DVB))} have no G-DVB entry: REFUSED (a new lever arrives with its check)")
        det["note"] = "no build run: a flag without its check cannot be judged"
        return C.verdict("G-DVB", reasons, det, arm=arm, rehearsal=rehearsal)
    ns = parser.parse_args(argv)
    r = _run_trainer(_derived(argv, work / "build", ["--build-only"]), arm)
    det["build_rc"] = r.returncode
    bj = work / "build" / "built.json"
    if r.returncode != 0 or "ZZVDT_BUILD_OK" not in r.stdout or not bj.is_file():
        reasons.append(f"the BUILD run failed (rc {r.returncode}): {_tail(r)}")
        return C.verdict("G-DVB", reasons, det, arm=arm, rehearsal=rehearsal)
    b = json.loads(bj.read_text(encoding="utf-8"))
    au = b["audit"]
    det["built"] = {k: b.get(k) for k in ("seed", "max_updates", "total_updates", "batch", "accum", "epochs", "lr", "warmup", "w_aux", "tap", "depth", "feed", "head_params",
                                           "head_params_in_optimiser", "trunk_params_in_optimiser", "trunk_params_requiring_grad", "ckpt_sha256", "exclude_sha256", "include_sha256", "store_sha256")}
    det["sampler"] = b.get("sampler")
    det["audit"], det["shuffle"] = au, b["shuffle"]
    want = {"seed": ns.seed, "max_updates": ns.max_updates, "batch": ns.batch, "accum": ns.accum, "epochs": ns.epochs, "warmup": ns.warmup, "tap": ns.aux_tap, "depth": ns.aux_depth,
            "feed": ns.aux_feed, "w_aux": ns.w_aux, "ckpt_sha256": ns.ckpt_sha256, "exclude_sha256": ns.exclude_sha256, "include_sha256": ns.include_sha256}
    for k, v in want.items():
        if b.get(k) != v:
            reasons.append(f"G-DVB {k}: argv {v!r} != built {b.get(k)!r}")
    if not b.get("lr") or any(x != ns.lr for x in b["lr"]):
        reasons.append(f"G-DVB lr: argv {ns.lr!r} != the optimiser's {b.get('lr')!r}")
    if ns.ckpt_sha256 != prof["ckpt_sha256"] or b.get("ckpt_sha256") != prof["ckpt_sha256"]:
        reasons.append(f"G-DVB ckpt sha256: argv {ns.ckpt_sha256[:12]} / built {str(b.get('ckpt_sha256'))[:12]} is not C1's {prof['ckpt_sha256'][:12]} (MODEL_REGISTRY 14.6)")
    if ns.exclude_sha256 != prof["exclude_sha256"] or b.get("exclude_sha256") != prof["exclude_sha256"]:
        reasons.append(f"G-DVB HC40 sha256: argv {ns.exclude_sha256[:12]} / built {str(b.get('exclude_sha256'))[:12]} is not the registered {prof['exclude_sha256'][:12]}")
    if ns.include_sha256 != prof["include_sha256"] or b.get("include_sha256") != prof["include_sha256"]:
        reasons.append(f"G-DVB POOL50 sha256: argv {ns.include_sha256[:12]} / built {str(b.get('include_sha256'))[:12]} is not the registered {prof['include_sha256'][:12]} (AMENDMENT_2)")
    if au.get("frame_source") != "index" or ns.frame_index_sha256 != prof["frame_index_sha256"] or au.get("frame_index_sha256") != prof["frame_index_sha256"]:
        reasons.append(f"G-DVB frame map: source {au.get('frame_source')!r}, argv sha256 {ns.frame_index_sha256[:12]!r} / built {str(au.get('frame_index_sha256'))[:12]} is not the registered "
                       f"{prof['frame_index_sha256'][:12]} (B1b: --frame-index, --db-root is not a registered source)")
    if au.get("frame_index_keys_missing") != 0 or au.get("frame_index_logs_missing") != 0:
        reasons.append(f"G-DVB frame map: --frame-index lacks {au.get('frame_index_keys_missing')} training keys ({au.get('frame_index_logs_missing')} whole logs): both must be 0 (a key without its frame map is refused, never skipped)")
    if b.get("store_sha256") != prof["store_sha256"]:
        reasons.append(f"G-DVB label store sha256 {str(b.get('store_sha256'))[:12]} is not the pinned {prof['store_sha256'][:12]}")
    pool = au["pool_keys"]
    if pool != prof["pool_keys"]:
        reasons.append(f"G-DVB pool: {pool} training keys != the registered {prof['pool_keys']} (AMENDMENT_2: POOL50)")
    if au["include_logs"] != prof["include_logs"] or au["include_logs_in_store"] != au["include_logs"] or au["include_logs_in_excluded"] != 0 or au["include_logs_in_navtest"] != 0 \
            or au["pool_logs_outside_include"] != 0 or au["include_logs_missing_from_pool"] != 0:
        reasons.append(f"G-DVB POOL50: {au['include_logs']} listed logs (registered {prof['include_logs']}), {au['include_logs_in_store']} in the store, {au['include_logs_in_excluded']} in HC40, "
                       f"{au['include_logs_in_navtest']} in navtest, {au['pool_logs_outside_include']} pool logs outside the list, {au['include_logs_missing_from_pool']} listed logs missing from the pool")
    sm = b.get("sampler") or {}
    if sm.get("updates_reachable") is not True or sm.get("steps_per_epoch") != pool // ns.batch or sm.get("epochs_declared") != ns.epochs:
        reasons.append(f"G-DVB sampler: {sm}: the loader must reach {ns.max_updates} updates over {ns.epochs} drop_last epoch(s) of {pool // ns.batch} batches (a fresh shuffle each epoch)")
    exp_total = min(ns.max_updates, int(math.ceil(pool / ns.batch * ns.epochs / ns.accum)))
    if b.get("total_updates") != exp_total or ns.max_updates * ns.accum > (pool // ns.batch) * ns.epochs:
        reasons.append(f"G-DVB steps: built {b.get('total_updates')} updates, the argv implies {exp_total} on {pool} keys (drop_last epoch {pool // ns.batch} batches)")
    if b.get("head_params") != prof["head_params"] or b.get("head_params_in_optimiser") != prof["head_params"]:
        reasons.append(f"G-DVB head parameters {b.get('head_params')} / in the optimiser {b.get('head_params_in_optimiser')} != the registered {prof['head_params']}")
    if b.get("trunk_params_in_optimiser") != 0 or b.get("trunk_params_requiring_grad") != 0:
        reasons.append(f"G-DVB frozen trunk: {b.get('trunk_params_in_optimiser')} trunk parameters in the optimiser, {b.get('trunk_params_requiring_grad')} requiring grad (both must be 0)")
    if b.get("optimizer") != REGISTERED_BUILT["optimizer"] or any(list(x) != REGISTERED_BUILT["betas"] for x in b.get("betas", [None])) \
            or any(x != REGISTERED_BUILT["weight_decay"] for x in b.get("weight_decay", [None])):
        reasons.append(f"G-DVB optimiser {b.get('optimizer')}/{b.get('betas')}/{b.get('weight_decay')} != registered {REGISTERED_BUILT}")
    if au["pool_logs_in_excluded"] != 0 or au["pool_logs_in_navtest"] != 0:
        reasons.append(f"G-DVB exclusion: {au['pool_logs_in_excluded']} HC40 logs and {au['pool_logs_in_navtest']} navtest logs are in the training pool (both must be 0)")
    if au["exclude_logs"] != prof["hc40_logs"] or au["exclude_logs_in_store"] != au["exclude_logs"] or au["store_keys_in_excluded_logs"] <= 0:
        reasons.append(f"G-DVB exclusion: {au['exclude_logs']} listed logs ({au['exclude_logs_in_store']} in the store, {au['store_keys_in_excluded_logs']} keys); the card's HC40 has {prof['hc40_logs']}")
    # AMENDMENT_2 (MM 2026-11-29): the pool is the POOL50 keys, NOT "store - HC40" (that pre-amendment rule could never hold once
    # --include-logs restricts the pool). Blocked keys = every store key outside POOL50, HC40's among them.
    if pool != au["store_keys"] - au.get("store_keys_blocked", -1) or pool != au.get("pool_keys_expected") \
            or au.get("store_keys_blocked", -1) < au["store_keys_in_excluded_logs"]:
        reasons.append(f"G-DVB pool: {pool} keys != store {au['store_keys']} - blocked {au.get('store_keys_blocked')} (HC40's {au['store_keys_in_excluded_logs']} among them), "
                       f"or != the {au.get('pool_keys_expected')} keys of the POOL50 logs (AMENDMENT_2)")
    sh = b["shuffle"]
    if ns.shuffle_seed >= 0:
        if sh.get("seed") != ns.shuffle_seed or sh.get("fixed_points") != 0 or sh.get("keys") != pool or sh.get("domain_has_excluded") != 0 or sh.get("range_has_excluded") != 0 \
                or sh.get("range_has_navtest") != 0 or sh.get("domain_equals_pool") is not True:
            reasons.append(f"G-DVB derangement: argv seed {ns.shuffle_seed}, built {sh}: it must be a derangement (0 fixed points) of exactly the {pool} training keys, reaching no HC40 / navtest label")
    elif sh.get("seed") is not None:
        reasons.append(f"G-DVB: no --shuffle-seed but the trainer built a derangement {sh}")
    for f, k in (("--ckpt", "ckpt_sha256"), ("--exclude-logs", "exclude_sha256"), ("--include-logs", "include_sha256"), ("--frame-index", None)):
        if (data.get(f) or {}).get("sha256") != (b.get(k) if k else au.get("frame_index_sha256")):
            reasons.append(f"G-DVB {f}: the data manifest sha256 {str((data.get(f) or {}).get('sha256'))[:16]} != the trainer's read {str(b.get(k))[:16]}")
    return C.verdict("G-DVB", reasons, det, arm=arm, rehearsal=rehearsal, inputs_read={f: data[f] for f in DATA_FLAGS if f in data})


def _rows(p: Path) -> list:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()] if p.is_file() else []


def check_live(prof: dict, argv: list, smoke: Path, r, data: dict, arm=None, rehearsal=False) -> dict:
    reasons, det = [], {"smoke_rc": r.returncode}
    if r.returncode != 0 or not (smoke / "done.json").is_file():
        reasons.append(f"the real-data smoke failed (rc {r.returncode}): {_tail(r)}")
        return C.verdict("G-LIVE", reasons, det, arm=arm, rehearsal=rehearsal)
    M = [x for x in _rows(smoke / "smoke.jsonl") if x.get("event") == "train"]
    det["steps"] = len(M)
    if len(M) != SMOKE_STEPS:
        reasons.append(f"the smoke logged {len(M)} updates, not {SMOKE_STEPS}")
    for m in M:
        for t in LIVE_TERMS:
            if t not in m or not np.isfinite(m[t]):
                reasons.append(f"update {m.get('step')}: declared loss term {t!r} absent or non-finite")
        if not m.get("head_grad_abs", 0.0) > 0.0:
            reasons.append(f"update {m.get('step')}: the head received NO gradient (head_grad_abs {m.get('head_grad_abs')})")
    done = json.loads((smoke / "done.json").read_text(encoding="utf-8"))
    pr = done.get("probe") or {}
    det["probe"] = pr
    L, Z, P = pr.get("live", {}), pr.get("zero_w", {}), pr.get("positive_control", {})
    if not (L.get("head_grad_abs", 0.0) > 0.0 and L.get("head_n_with_grad") == L.get("head_n")):
        reasons.append(f"live probe: the head's gradient is {L.get('head_grad_abs')} on {L.get('head_n_with_grad')}/{L.get('head_n')} parameters (every head parameter must get a non-zero total)")
    if L.get("trunk_n_with_grad") != 0 or L.get("trunk_grad_abs_max") != 0.0:
        reasons.append(f"live probe: C1's trunk received a gradient ({L.get('trunk_n_with_grad')} of {L.get('trunk_n_armed')} armed parameters, max |g| {L.get('trunk_grad_abs_max')}); it must be EXACTLY 0.0")
    if Z.get("head_grad_abs") != 0.0 or Z.get("head_n_with_grad") != Z.get("head_n"):
        reasons.append(f"weight-0 control: the head's gradient is {Z.get('head_grad_abs')} on {Z.get('head_n_with_grad')}/{Z.get('head_n')} (must be tensors of EXACTLY 0.0)")
    if not (P.get("trunk_grad_abs_max", 0.0) > 0.0 and P.get("trunk_n_with_grad", 0) > 0):
        reasons.append("positive control: with the ctx left attached the armed trunk parameters got NO gradient, so the zero reading above is not a measurement")
    b = json.loads((smoke / "built.json").read_text(encoding="utf-8"))
    if done.get("trunk_unchanged") is not True or done.get("trunk_state_sha256_before") != b.get("trunk_state_sha256") or done.get("trunk_state_sha256_after") != b.get("trunk_state_sha256"):
        reasons.append("C1's weights changed during the smoke (trunk state sha256 after != before / != the build's)")
    if b.get("trunk_params_in_optimiser") != 0:
        reasons.append("a trunk parameter is in the optimiser")
    return C.verdict("G-LIVE", reasons, det, arm=arm, rehearsal=rehearsal, inputs_read={f: data[f] for f in DATA_FLAGS if f in data})


def check_eval(prof: dict, smoke: Path, r, arm=None, rehearsal=False) -> dict:
    import torch
    import aux_drivable_head as AUX
    reasons, det = [], {}
    if r.returncode != 0 or not (smoke / "probe.npz").is_file() or not (smoke / "aux_drv.pt").is_file():
        reasons.append(f"no smoke probe (rc {r.returncode})")
        return C.verdict("G-EVAL", reasons, det, arm=arm, rehearsal=rehearsal)
    done = json.loads((smoke / "done.json").read_text(encoding="utf-8"))
    cp = (done.get("probe") or {}).get("ctx_parity", {})
    det["ctx_parity"] = cp
    if cp.get("n_scene_proj_calls") != 2 or cp.get("max_abs_diff") != 0.0:
        reasons.append(f"ctx identity: the ctx the trainer feeds the head differs from the model's visual_ctx by {cp.get('max_abs_diff')} ({cp.get('n_scene_proj_calls')} scene_proj calls): the head would read another tensor")
    ck = torch.load(smoke / "aux_drv.pt", map_location="cpu", weights_only=False)
    m = ck.get("meta", {})
    if ck.get("format") != "aux_drv/1" or ck.get("feed") is not None or m.get("ckpt_sha256") != prof["ckpt_sha256"] or m.get("exclude_sha256") != prof["exclude_sha256"] or m.get("store_sha256") != prof["store_sha256"]:
        reasons.append(f"aux_drv.pt header: format {ck.get('format')}, ckpt {str(m.get('ckpt_sha256'))[:12]}, exclude {str(m.get('exclude_sha256'))[:12]}, store {str(m.get('store_sha256'))[:12]}")
    acfg = AUX.AuxDrivableConfig(**m["config"])
    head = AUX.build_head(acfg)
    head.load_state_dict(ck["head"])
    head.eval()
    p = np.load(smoke / "probe.npz", allow_pickle=False)
    with torch.no_grad():
        lg, sd = head(torch.from_numpy(p["ctx_in"]))
    dd = max(float(np.abs(lg.numpy() - p["logit"]).max()), float(np.abs(sd.numpy() - p["sdf"]).max()))
    det["max_abs_loaded_head_vs_trainer_forward"] = dd
    if not dd <= 1e-5:
        reasons.append(f"the head rebuilt from aux_drv.pt differs from the trainer's in-memory head by {dd:.3g} on the same ctx")
    return C.verdict("G-EVAL", reasons, det, arm=arm, rehearsal=rehearsal)


def check_ckpt(prof: dict, argv: list, work: Path, arm=None, rehearsal=False) -> dict:
    import torch
    reasons, det = [], {}
    runs = {}
    extra = ["--smoke-steps", "2", "--smoke-batch", SMOKE_BATCH]
    import gate_token as GT
    seed = int(GT.flag_values(argv, "--seed")[0])
    for nm, sd in (("A1", seed), ("A2", seed), ("B", seed + 1)):
        out = work / f"ckpt_{nm}"
        a2 = _derived(argv, out, extra, drop=("--out", "--seed")) + ["--seed", str(sd)]
        r = _run_trainer(a2, arm)
        runs[nm] = out
        if r.returncode != 0:
            reasons.append(f"ckpt run {nm} failed (rc {r.returncode}): {_tail(r)}")
    if reasons:
        return C.verdict("G-CKPT", reasons, det, arm=arm, rehearsal=rehearsal)
    ld = {k: torch.load(v / "aux_drv.pt", map_location="cpu", weights_only=False) for k, v in runs.items()}

    def hsha(ck):
        import hashlib
        h = hashlib.sha256()
        for k, v in sorted(ck["head"].items()):
            h.update(k.encode() + v.contiguous().numpy().tobytes())
        return h.hexdigest()
    det["sha_A1"], det["sha_A2"], det["sha_B_seed_plus1"] = hsha(ld["A1"]), hsha(ld["A2"]), hsha(ld["B"])
    p = np.load(runs["A1"] / "probe.npz", allow_pickle=False)
    import aux_drivable_head as AUX
    head = AUX.build_head(AUX.AuxDrivableConfig(**ld["A1"]["meta"]["config"]))
    head.load_state_dict(ld["A1"]["head"])
    head.eval()
    with torch.no_grad():
        lg, _ = head(torch.from_numpy(p["ctx_in"]))
    if float(np.abs(lg.numpy() - p["logit"]).max()) != 0.0:
        reasons.append("round trip: the head loaded from aux_drv.pt is not the in-memory head that was saved")
    if det["sha_A1"] != det["sha_A2"]:
        reasons.append("determinism: two runs of the same argv give different heads")
    if det["sha_A1"] == det["sha_B_seed_plus1"]:
        reasons.append("seed reach: seed and seed+1 give the SAME head (the seed lever does not reach the head / the sampler)")
    return C.verdict("G-CKPT", reasons, det, arm=arm, rehearsal=rehearsal)


def run_checks(prof: dict, argv: list, pkg, out_dir: Path, *, want, emit, arm=None, rehearsal=False, data=None, suite=None) -> None:
    """launch_gate.run_checks's branch for runner == "vdt".  Writes evidence through `emit` (the gate's own writer)."""
    data = data or {}
    work = Path(out_dir) / "work" / f"vdt_{time.time_ns()}"
    work.mkdir(parents=True, exist_ok=True)
    if "G-HYG" in want:
        emit(check_hyg(prof, argv, arm=arm, rehearsal=rehearsal))
    if "G-DVB" in want:
        emit(check_dvb(prof, argv, work, data, arm=arm, rehearsal=rehearsal))
    smoke, r = work / "smoke", None
    if "G-LIVE" in want or "G-EVAL" in want:
        r = _run_trainer(_derived(argv, smoke, ["--smoke-steps", str(SMOKE_STEPS), "--smoke-batch", SMOKE_BATCH]), arm)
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
