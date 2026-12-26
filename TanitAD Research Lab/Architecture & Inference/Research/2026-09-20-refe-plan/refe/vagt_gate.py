#!/usr/bin/env python3
"""VAGT launch-gate profiles, refusals and checks (modelled on refe/vdt_gate.py; CLAUDE.md "NO TRAINING LAUNCH WITHOUT A LAUNCH-GATE PASS", PI 2026-09-26).

STATUS (MM freeze edit, 2026-11-29, card section 13 item 1): the VAGT-TRK card is FROZEN (`CARD` below: repo path + sha256, landed 089bc3c9) and gate F2 read
"OUTCOME 2 STANDS (map-free)" (landed 9ea54954).  `refe_vagt_f8`, `refe_vagt_f8_s1` and `refe_vagt_f8_shuf` are `mintable: True` (`MINTABLE`); `refe_vagt_f0` stays
unmintable.  This file edits nothing of the VDAC-TRK closure; `patches/launch_gate_vagt.diff` registers it (4 hunks) in refe/launch_gate.py, landed only AFTER the
VDAC-TRK arms have launched (card section 13, launch order: a closure change voids bound records).

Profiles (routed by `runner == "vagt"`; ARMS maps each name to (--vagt-fut-steps, --vagt-seed, --vagt-label-derange)):
  refe_vagt_f0        (0, 0, 0)  box + velocity (constant-velocity forecast downstream)
  refe_vagt_f8        (8, 0, 0)  + 8 x (dx, dy, dyaw) at 0.5 s: HA-s0, the primary (UNCHANGED recipe)
  refe_vagt_f8_s1     (8, 1, 0)  HA-s1, the head-seed replicate (H-ESTIM-SEED-1): s0's recipe with only the seed moved
  refe_vagt_f8_shuf   (8, 0, 1)  HA-SHUF, the shuffled-label control: s0's recipe with only the labels deranged (seed 1 of the fixed derangement)
  Every argv names --vagt-label-derange (0 = off; no disabling default).  f8, f8_s1 and f8_shuf are mintable (the frozen card); f0 is not.
B-F3 (PREREG_VAGT_FORECAST.md, FROZEN sha256 12f583f7..., ERRATUM_1 f3b563ec...): three more profiles, routed to the FORECAST trainer forecast_train.py (history head).  Their names and levers
(ARMS_HF maps each to (--vagt-fut-steps, --vagt-seed, --vagt-label-derange, --vagt-hist-frames, --vagt-hist-mode, --vagt-hist-ego)):
  refe_vagt_hf8       (8, 0, 0, 3, true,   1)  HF-s0, the primary
  refe_vagt_hf8_s1    (8, 1, 0, 3, true,   1)  HF-s1, the head-seed replicate (H-ESTIM-SEED-1)
  refe_vagt_hf8_rep   (8, 0, 0, 3, repeat, 1)  HF-REP, the attribution arm: t0's image in all three slots
  Every argv names the five history flags; --vagt-hist-keys is a DATA flag (its sha256 is bound into the token) and --vagt-hist-keys-sha256 is pinned to HF_KEYS_SHA256.  The four VAGT arms above
  are byte-for-byte unchanged (their profile dicts, so their fingerprints, do not move).  MINTABLE_HF is EMPTY until the PI GPU go (card sec 9: PENDING-GO); flipping it is the MM's edit.
  G-DVB (new): hist_frames / hist_mode / hist_ego / hist_keys_sha256 argv == built; the built key count == the registered 15,571; the pinned list is the sampler's index; the built head parameter
  count (2,398,757 at ctx 256) and the added history parameters (e_time, W_ego); the preflight resolved every key READY; the schedule is the EPOCH CAP (floor(keys/batch) x epochs / accum).
  Deliberate-regression arms (each must make G-DVB FAIL): fcst_dvb_hist_frames_drift | fcst_dvb_hist_mode_drift | fcst_dvb_hist_ego_drift | fcst_dvb_hist_keys_ignored | fcst_dvb_hist_keys_sha_unbound;
  G-LIVE: fcst_live_ego_term_dropped (W_ego built, its term dropped from the keys: its gradient is exactly 0).
Checks G-HYG, G-DVB, G-LIVE, G-EVAL, G-CKPT, G-SUITE (G-CLOCK NA: labels are read from a store bound by its data-manifest listing; there is no label clock).
Deliberate-regression arms (TANITAD_GATE_ARM, or VAGT_MUTATE_* on the trainer), each must make its check FAIL (tests/test_vagt_gate.py):
  G-HYG   vagt_hyg_cfg_guard_removed | vagt_hyg_undeclared_read
  G-DVB   vagt_dvb_derange_identity (the flag is set but the labels are not deranged: fixed points = n) | vagt_dvb_new_flag | vagt_dvb_lr_drift | vagt_dvb_epochs_drift | vagt_dvb_include_ignored | VAGT_MUTATE_NOEXCLUDE | vagt_dvb_index_key_dropped | vagt_dvb_index_sha_unbound
          | vagt_dvb_fut_dropped (the future head is not built although the argv names it) | vagt_dvb_weight_drift (a loss weight differs from the argv)
          | vagt_dvb_backbone_drift (D12: the trunk is built as a different backbone than --vagt-backbone names)
  G-LIVE  vagt_live_head_detached | VAGT_MUTATE_TRUNK_LEAK | VAGT_MUTATE_TRUNK_DRIFT
  G-EVAL  VAGT_MUTATE_CTX_TAP (the head reads a ctx that is not the model's visual_ctx; maps to vdt_train's VDT_MUTATE_CTX_TAP)
  G-CKPT  vagt_ckpt_head_dropped
  G-SUITE suite_failing_test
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
import vagt_paths  # noqa: E402

vagt_paths.ensure_paths()
import numpy as np  # noqa: E402

import gate_checks as C  # noqa: E402  (refe/gate_checks.py, REUSED)

C1_SHA256 = "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4"
HC40_SHA256 = "d37db6af79d65e180b3bb33fc94eb24b1ec7dde16e7eaca5e019ccf02bcc71b9"
INCLUDE_SHA256 = "228af37cf052f4387e11e741138c5c09cb8eb9d2fb91f0c2184008a26da9caa1"
INCLUDE_LOGS = 524
FRAME_INDEX_SHA256 = "eddf32845a6136abb7628e3d65ca6fb673933f13be11c797074ddf9c9b73d674"
POOL_KEYS = 22582                          # MEASURED (OVERLAP_COUNT.json): label-store tokens of the 239 POOL50 logs that have a label; moves if the store is rebuilt
HC40_LOGS = 40
HEAD_PARAMS = {0: 2390797, 8: 2396965}     # MEASURED (agent_head.build_head(...).built_facts()['n_params'])
DATA_FLAGS = ("--vagt-ckpt", "--vagt-exclude-logs", "--vagt-include-logs", "--vagt-frame-index", "--vagt-labels", "--vagt-calib")
OUTPUT_FLAGS = ("--vagt-out",)
CONTROL_FLAGS = ("--vagt-smoke-steps", "--vagt-smoke-batch", "--vagt-smoke-pool", "--vagt-smoke-synth-frames", "--vagt-build-only")
CHECKS = ("G-HYG", "G-DVB", "G-LIVE", "G-EVAL", "G-CKPT", "G-SUITE")
LIVE_TERMS = {0: ("exist", "cls", "box", "yaw", "vel"), 8: ("exist", "cls", "box", "yaw", "vel", "fut")}
SMOKE_STEPS = 3
SMOKE_BATCH = "2"
PROFILE_NAME = {0: "refe_vagt_f0", 8: "refe_vagt_f8"}          # the s0 arms, by fut-steps
ARMS = {"refe_vagt_f0": (0, 0, 0), "refe_vagt_f8": (8, 0, 0), "refe_vagt_f8_s1": (8, 1, 0), "refe_vagt_f8_shuf": (8, 0, 1)}   # name -> (fut_steps, seed, label_derange)
REGISTERED = {"--vagt-ckpt-sha256": C1_SHA256, "--vagt-exclude-sha256": HC40_SHA256, "--vagt-include-sha256": INCLUDE_SHA256, "--vagt-frame-index-sha256": FRAME_INDEX_SHA256,
              "--vagt-seed": "0", "--vagt-label-derange": "0", "--vagt-max-updates": "5000", "--vagt-batch": "8", "--vagt-accum": "1", "--vagt-epochs": "2", "--vagt-lr": "0.0002", "--vagt-warmup": "50",
              "--vagt-ctx-dim": "256", "--vagt-width": "256", "--vagt-heads": "8", "--vagt-depth": "2", "--vagt-queries": "64", "--vagt-fut-source": "obs",
              "--vagt-w-exist": "1.0", "--vagt-w-cls": "1.0", "--vagt-w-box": "0.2", "--vagt-w-yaw": "1.0", "--vagt-w-vel": "0.1", "--vagt-backbone": "vitl16", "--vagt-workers": "3"}
CARD = ("TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/raw/2026-11-29-vagt/card/PREREG_VAGT_TRK.md "
        "sha256 3379186499a17de2f9ee1688ae93ab2f779d88f5ca09866940adbb2e3e001145 (FROZEN 2026-11-29, landed 089bc3c9)")
MINTABLE = ("refe_vagt_f8", "refe_vagt_f8_s1", "refe_vagt_f8_shuf")   # card section 13 item 1; refe_vagt_f0 stays unmintable
SUITE = [{"raw": [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(HERE / "tests" / "test_agent_head.py")], "token": " passed"}]
# ---- B-F3: the forecast (history) arms
HF_KEYS_SHA256 = "91903bac9ab48c0c8095ae0e8f236f798bf035ad362b092daf3bc1395f80c1f9"      # HF_POOL_KEYS.txt (MEASURED, forecast/build/HF_POOL_KEYS.sha256; ERRATUM_1 sec 1)
HF_POOL_KEYS = 15571                                  # its key count over 237 logs
HF_CTX_DIM = 256                                      # the head's ctx width (REGISTERED --vagt-ctx-dim)
ARMS_HF = {"refe_vagt_hf8": (8, 0, 0, 3, "true", 1), "refe_vagt_hf8_s1": (8, 1, 0, 3, "true", 1), "refe_vagt_hf8_rep": (8, 0, 0, 3, "repeat", 1)}   # name -> (fut, seed, derange, hist_frames, hist_mode, hist_ego)
MINTABLE_HF = ("refe_vagt_hf8", "refe_vagt_hf8_s1", "refe_vagt_hf8_rep")   # card sec 9: the PI GPU go for the three head trainings is given ("after the D7 dumps"); flipped by the MM
HF_DATA_FLAGS = DATA_FLAGS + ("--vagt-hist-keys",)
HF_CARD = ("vagt/forecast/PREREG_VAGT_FORECAST.md sha256 12f583f7f1726a490e579a3171f5b55efb306274335bb7a1612d4125eb61aecc (FROZEN 2026-12-01) + ERRATUM_1_FORECAST.md "
           "sha256 f3b563ecfc4a870682cc9ceb042176dc1348084f25ca161b8ec885c383279a6f")
TEST_ENV: dict = {}                                   # tests only: extra env for the trainer subprocess (e.g. FCST_TEST_HIST).  EMPTY in a real gate; never read from os.environ.


def hist_head_params(fut: int, frames: int, ego: int, ctx_dim: int = HF_CTX_DIM) -> int:
    """the registered head parameter count of a history head: the parent's + e_time [frames, ctx] + (W_ego Linear(3 -> ctx): 3*ctx + ctx)."""
    return HEAD_PARAMS[fut] + frames * ctx_dim + ((3 * ctx_dim + ctx_dim) if ego else 0)


SUITE_HF = SUITE + [{"raw": [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(HERE / "tests" / t)], "token": " passed"}
                    for t in ("test_forecast_head.py", "test_forecast_train.py", "test_zg_forecast.py")]
# G-DVB: EVERY parser dest of vagt_train.py and how it is judged (see vdt_gate.DVB for the vocabulary).  A dest that is not here is REFUSED.
DVB = {"vagt_ckpt": "data", "vagt_ckpt_sha256": "built", "vagt_labels": "data", "vagt_exclude_logs": "data", "vagt_exclude_sha256": "built", "vagt_include_logs": "data", "vagt_include_sha256": "built",
       "vagt_frames": "free", "vagt_frame_index": "data", "vagt_frame_index_sha256": "built", "vagt_calib": "data", "vagt_out": "output", "vagt_seed": "built", "vagt_max_updates": "built",
       "vagt_batch": "built", "vagt_accum": "built", "vagt_epochs": "built", "vagt_lr": "built", "vagt_warmup": "built", "vagt_ctx_dim": "built", "vagt_width": "built", "vagt_heads": "built",
       "vagt_depth": "built", "vagt_queries": "built", "vagt_fut_steps": "built", "vagt_fut_source": "built", "vagt_w_exist": "built", "vagt_w_cls": "built", "vagt_w_box": "built",
       "vagt_w_yaw": "built", "vagt_w_vel": "built", "vagt_w_fut": "built", "vagt_label_derange": "built", "vagt_backbone": "built", "vagt_workers": "free", "vagt_smoke_steps": "control", "vagt_smoke_batch": "control",
       "vagt_smoke_pool": "control", "vagt_smoke_synth_frames": "control", "vagt_build_only": "control",
       # B-F3: the five history levers.  Each is judged against the BUILT value (a regression arm per flag, fcst_dvb_*); the key list is a data flag bound by its sha256
       "vagt_hist_frames": "built", "vagt_hist_mode": "built", "vagt_hist_ego": "built", "vagt_hist_keys": "data", "vagt_hist_keys_sha256": "built"}
REGISTERED_BUILT = {"optimizer": "AdamW", "betas": [0.9, 0.999], "weight_decay": 0.01}


def profiles(ckpt_sha256: str = C1_SHA256, exclude_sha256: str = HC40_SHA256, hc40_logs: int = HC40_LOGS, include_sha256: str = INCLUDE_SHA256, include_logs: int = INCLUDE_LOGS,
             pool_keys: int = POOL_KEYS, frame_index_sha256: str = FRAME_INDEX_SHA256, suite=None, smoke_extra=(), hf_keys_sha256: str = HF_KEYS_SHA256, hf_pool_keys: int = HF_POOL_KEYS) -> dict:
    out = {}
    for name, (fut, seed, derange) in ARMS.items():
        req = {**{f: None for f in DATA_FLAGS + OUTPUT_FLAGS + ("--vagt-frames",)}, **REGISTERED, "--vagt-ckpt-sha256": ckpt_sha256, "--vagt-exclude-sha256": exclude_sha256,
               "--vagt-include-sha256": include_sha256, "--vagt-frame-index-sha256": frame_index_sha256, "--vagt-fut-steps": str(fut), "--vagt-w-fut": ("0.0" if fut == 0 else "0.1"), "--vagt-seed": str(seed), "--vagt-label-derange": str(derange)}
        out[name] = {"name": name, "runner": "vagt", "vagt_rules": True, "vagt_fut": fut, "vagt_seed": seed, "vagt_derange": derange, "trainer": "vagt/build/vagt_train.py", "parser_module": "vagt_train", "trainer_src": "vagt_train.py",
                     "namespace_funcs": ("build_config", "run"), "live_terms": LIVE_TERMS[fut], "data_flags": DATA_FLAGS, "output_flags": OUTPUT_FLAGS, "forbidden_flags": CONTROL_FLAGS,
                     "required_flags": req, "suite": [dict(e) for e in (SUITE if suite is None else suite)], "checks": CHECKS, "na_ok": ("G-CLOCK",),
                     "clock_na": "labels are read from a store bound by its data-manifest listing: there is no label clock", "mintable": name in MINTABLE, "require_commit": True, "rehearsal": False,
                     "ckpt_sha256": ckpt_sha256, "exclude_sha256": exclude_sha256, "hc40_logs": hc40_logs, "include_sha256": include_sha256, "include_logs": include_logs,
                     "frame_index_sha256": frame_index_sha256, "pool_keys": pool_keys, "head_params": HEAD_PARAMS[fut], "smoke_steps": SMOKE_STEPS, "smoke_extra": list(smoke_extra), "card": CARD}
    for name, (fut, seed, derange, hf, hmode, hego) in ARMS_HF.items():          # B-F3: NEW dicts only; the loop above is untouched
        req = {**{f: None for f in HF_DATA_FLAGS + OUTPUT_FLAGS + ("--vagt-frames",)}, **REGISTERED, "--vagt-ckpt-sha256": ckpt_sha256, "--vagt-exclude-sha256": exclude_sha256,
               "--vagt-include-sha256": include_sha256, "--vagt-frame-index-sha256": frame_index_sha256, "--vagt-fut-steps": str(fut), "--vagt-w-fut": "0.1", "--vagt-seed": str(seed),
               "--vagt-label-derange": str(derange), "--vagt-hist-frames": str(hf), "--vagt-hist-mode": hmode, "--vagt-hist-ego": str(hego), "--vagt-hist-keys-sha256": hf_keys_sha256,
               "--vagt-workers": "1"}   # MM 2026-12-02: throughput-only lever (PREREG_VAGT_TRK.md l.172 "free (throughput only)"); 1 worker, same for all three HF arms: HF batches are 566 MB (3x the parent), 3 workers ESTIMATED ~18 GB commit vs ~12.6 GB at 1; loader supply 2.9 s/batch/worker (MEASURED) < ~11 s/update GPU (ESTIMATED). Parent profiles keep 3.
        out[name] = {"name": name, "runner": "vagt", "vagt_rules": True, "vagt_fut": fut, "vagt_seed": seed, "vagt_derange": derange, "trainer": "vagt/forecast/build/forecast_train.py",
                     "parser_module": "forecast_train", "trainer_src": "forecast_train.py", "config_cls": "ForecastTrainConfig", "vagt_hist": {"frames": hf, "mode": hmode, "ego": hego},
                     "namespace_funcs": ("build_config", "run"), "live_terms": LIVE_TERMS[fut], "data_flags": HF_DATA_FLAGS, "output_flags": OUTPUT_FLAGS, "forbidden_flags": CONTROL_FLAGS,
                     "required_flags": req, "suite": [dict(e) for e in (SUITE_HF if suite is None else suite)], "checks": CHECKS, "na_ok": ("G-CLOCK",),
                     "clock_na": "labels are read from a store bound by its data-manifest listing: there is no label clock", "mintable": name in MINTABLE_HF, "require_commit": True, "rehearsal": False,
                     "ckpt_sha256": ckpt_sha256, "exclude_sha256": exclude_sha256, "hc40_logs": hc40_logs, "include_sha256": include_sha256, "include_logs": include_logs,
                     "frame_index_sha256": frame_index_sha256, "pool_keys": hf_pool_keys, "head_params": hist_head_params(fut, hf, hego), "smoke_steps": SMOKE_STEPS, "smoke_extra": list(smoke_extra),
                     "hf_keys_sha256": hf_keys_sha256, "card": HF_CARD}
    return out


def profile_name_for_argv(argv: list) -> str:
    import gate_token as GT
    hf = GT.flag_values(argv, "--vagt-hist-frames")
    if hf:                                                       # B-F3: an argv that names the history levers routes among the forecast arms only
        f, sd, dr, hm, he = (GT.flag_values(argv, k) for k in ("--vagt-fut-steps", "--vagt-seed", "--vagt-label-derange", "--vagt-hist-mode", "--vagt-hist-ego"))
        try:
            key = (int(f[0]), int(sd[0]), int(dr[0]), int(hf[0]), str(hm[0]), int(he[0]))
        except (IndexError, ValueError):
            raise SystemExit(f"REFUSED: the argv names no complete (fut-steps, seed, label-derange, hist-frames, hist-mode, hist-ego) = ({f}, {sd}, {dr}, {hf}, {hm}, {he})")
        for name, k in ARMS_HF.items():
            if k == key:
                return name
        raise SystemExit(f"REFUSED: the argv is no registered VAGT forecast arm ((fut-steps, seed, label-derange, hist-frames, hist-mode, hist-ego) = {key}; registered {sorted(ARMS_HF.values())})")
    f, sd, dr = (GT.flag_values(argv, k) for k in ("--vagt-fut-steps", "--vagt-seed", "--vagt-label-derange"))
    try:
        key = (int(f[0]), int(sd[0]), int(dr[0]))
    except (IndexError, ValueError):
        raise SystemExit(f"REFUSED: the argv names no (--vagt-fut-steps, --vagt-seed, --vagt-label-derange) = ({f}, {sd}, {dr})")
    for name, k in ARMS.items():
        if k == key:
            return name
    raise SystemExit(f"REFUSED: the argv is no registered VAGT arm ((fut-steps, seed, label-derange) = {key}; registered {sorted(ARMS.values())})")


def refusals(prof: dict, argv: list) -> list:
    import gate_token as GT
    T = importlib.import_module(prof.get("parser_module", "vagt_train"))
    dests = {x.dest for x in T.build_parser()._actions if x.dest != "help"}
    out, name = [], prof["name"]
    no_dvb = sorted(d for d in dests if d not in DVB)
    if no_dvb:
        out.append(f"{name}: parser flag(s) {no_dvb} have NO G-DVB entry (vagt_gate.DVB): a new lever without its check is refused")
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
    fs, wf = GT.flag_values(argv, "--vagt-fut-steps"), GT.flag_values(argv, "--vagt-w-fut")
    if fs and wf:
        try:
            if (int(fs[0]) > 0) != (float(wf[0]) > 0):
                out.append(f"{name}: --vagt-fut-steps {fs[0]} with --vagt-w-fut {wf[0]}: a future head needs a positive weight, and a weight needs a built head (the untrained-head class)")
        except ValueError:
            out.append(f"{name}: --vagt-fut-steps / --vagt-w-fut are not numbers")
    if prof.get("vagt_hist"):
        hk = GT.flag_values(argv, "--vagt-hist-keys")
        if hk and not str(hk[0]).strip():
            out.append(f"{name}: --vagt-hist-keys is empty: the forecast arms train on the pinned HF_POOL_KEYS.txt")
    o = GT.flag_values(argv, "--vagt-out")
    if o and Path(o[0]).is_dir() and any(Path(o[0]).iterdir()):
        out.append(f"{name}: --vagt-out {o[0]} exists and is not empty (a run never writes over another)")
    return out


# ============================================================================================ the checks
_MUT = ("VAGT_MUTATE_NOEXCLUDE", "VAGT_MUTATE_TRUNK_LEAK", "VAGT_MUTATE_DROP_LOSS", "VAGT_MUTATE_TRUNK_DRIFT", "VAGT_MUTATE_CTX_TAP", "VDT_MUTATE_CTX_TAP")


def _trainer_env(arm, extra=None) -> dict:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="-1")
    env.pop(C.ARM_ENV, None)
    env.pop("TANITAD_VAGT_GATE_TOKEN", None)
    for k in _MUT:
        env.pop(k, None)
    if arm:
        if arm == "VAGT_MUTATE_CTX_TAP":
            env["VDT_MUTATE_CTX_TAP"] = "1"                 # vdt_train.ctx_parity (reused) flips the ctx it compares
        elif arm.startswith("VAGT_MUTATE_"):
            env[arm] = "1"
        else:
            env[C.ARM_ENV] = arm
    env.update(TEST_ENV)
    env.update(extra or {})
    return env


def _derived(argv: list, out: Path, extra: list, drop=("--vagt-out",)) -> list:
    import gate_token as GT
    keep = []
    for f, v in GT.flag_pairs(argv):
        if f not in drop:
            keep += [f, *v]
    return keep + ["--vagt-out", str(out), *extra]


def _trainer_path(prof: dict) -> Path:
    """the trainer script of a profile: next to this file when landed (refe/vagt_train.py, refe/forecast_train.py), else the module file the profile's parser module was imported from."""
    src = prof.get("trainer_src", "vagt_train.py")
    p = HERE / src
    if p.is_file():
        return p
    return Path(importlib.import_module(prof.get("parser_module", "vagt_train")).__file__)


def _run_trainer(argv: list, arm, env_extra=None, trainer=None) -> subprocess.CompletedProcess:
    script = Path(trainer) if trainer else HERE / "vagt_train.py"
    return subprocess.run([sys.executable, str(script), *argv], cwd=str(script.parent), env=_trainer_env(arm, env_extra), capture_output=True, text=True, encoding="utf-8", errors="replace")


def _tail(r) -> str:
    return ((r.stdout or "")[-400:] + " | " + (r.stderr or "")[-2000:]).replace("\n", " ")


def check_hyg(prof: dict, argv: list, arm=None, rehearsal=False) -> dict:
    T = importlib.import_module(prof["parser_module"])
    reasons, det = [], {}
    ns = T.build_parser().parse_args(argv)
    CFG = getattr(T, prof.get("config_cls", "VagtTrainConfig"))
    cls = CFG
    if C.arm_is("vagt_hyg_cfg_guard_removed", arm):
        cls = dataclasses.make_dataclass("VagtTrainConfigUnguarded", [(f.name, f.type) for f in dataclasses.fields(CFG)])
    cfg = cls(**dataclasses.asdict(T.build_config(ns)))
    try:
        cfg._g_hyg_probe_undeclared = 1
        reasons.append("VagtTrainConfig ACCEPTED an undeclared attribute (the frozen guard is absent)")
    except AttributeError:
        det["cfg_refuses_undeclared"] = True
    src = _trainer_path(prof).read_text(encoding="utf-8")
    if C.arm_is("vagt_hyg_undeclared_read", arm):
        src += "\n\ndef build_config(a):\n    return a.undeclared_lever_g_hyg\n"
    dests = {x.dest for x in T.build_parser()._actions if x.dest != "help"}
    reads = C.namespace_reads(src, prof["namespace_funcs"])
    det["namespace_reads"] = sorted(reads)
    if reads - dests:
        reasons.append(f"the trainer reads namespace attributes its parser does not declare: {sorted(reads - dests)}")
    fields = {"vagt_" + f.name for f in dataclasses.fields(CFG)}
    if fields != dests:
        reasons.append(f"config fields != parser dests: only-config {sorted(fields - dests)}, only-parser {sorted(dests - fields)}")
    if dests - reads:
        reasons.append(f"parser dests no namespace-taking function reads (a lever that reaches nothing): {sorted(dests - reads)}")
    return C.verdict("G-HYG", reasons, det, arm=arm, rehearsal=rehearsal)


def backbone_reasons(argv_backbone, built: dict) -> list:
    """D12: `--vagt-backbone` is judged `built`.  The argv value must equal the BUILT trunk's backbone (built.json `backbone` = model.cfg.backbone) and, when the checkpoint's meta names one
    (`ckpt_meta_backbone`), the checkpoint meta's.  A built.json that records no backbone is itself a failure (the fact must be carried)."""
    out = []
    if built.get("backbone") is None:
        out.append("G-DVB backbone: built.json records no backbone (the built fact is missing)")
    elif built["backbone"] != argv_backbone:
        out.append(f"G-DVB backbone: argv {argv_backbone!r} != built {built['backbone']!r}")
    m = built.get("ckpt_meta_backbone")
    if m is not None and m != argv_backbone:
        out.append(f"G-DVB backbone: argv {argv_backbone!r} != the checkpoint meta's {m!r}")
    return out


def check_dvb(prof: dict, argv: list, work: Path, data: dict, arm=None, rehearsal=False) -> dict:
    T = importlib.import_module(prof["parser_module"])
    reasons, det = [], {}
    dests = {x.dest for x in T.build_parser()._actions if x.dest != "help"}
    if C.arm_is("vagt_dvb_new_flag", arm):
        dests.add("undeclared_new_lever")
    if dests - set(DVB):
        reasons.append(f"parser flag(s) {sorted(dests - set(DVB))} have no G-DVB entry: REFUSED (a new lever arrives with its check)")
        det["note"] = "no build run: a flag without its check cannot be judged"
        return C.verdict("G-DVB", reasons, det, arm=arm, rehearsal=rehearsal)
    ns = T.build_parser().parse_args(argv)
    r = _run_trainer(_derived(argv, work / "build", ["--vagt-build-only"] + prof.get("smoke_extra", [])), arm, trainer=_trainer_path(prof))
    det["build_rc"] = r.returncode
    bj = work / "build" / "built.json"
    if r.returncode != 0 or "ZZVAGT_BUILD_OK" not in r.stdout or not bj.is_file():
        reasons.append(f"the BUILD run failed (rc {r.returncode}): {_tail(r)}")
        return C.verdict("G-DVB", reasons, det, arm=arm, rehearsal=rehearsal)
    b = json.loads(bj.read_text(encoding="utf-8"))
    au = b["audit"]
    det["built"] = {k: b.get(k) for k in ("seed", "max_updates", "total_updates", "batch", "accum", "epochs", "lr", "warmup", "ctx_dim", "width", "heads", "depth", "queries", "fut_steps", "fut_source",
                                           "weights", "label_derange", "head_params", "head_params_in_optimiser", "trunk_params_in_optimiser", "trunk_params_requiring_grad", "ckpt_sha256", "exclude_sha256", "include_sha256",
                                           "backbone", "ckpt_meta_backbone")}
    det["sampler"], det["audit"] = b.get("sampler"), au
    want = {"seed": ns.vagt_seed, "max_updates": ns.vagt_max_updates, "batch": ns.vagt_batch, "accum": ns.vagt_accum, "epochs": ns.vagt_epochs, "warmup": ns.vagt_warmup, "ctx_dim": ns.vagt_ctx_dim,
            "width": ns.vagt_width, "heads": ns.vagt_heads, "depth": ns.vagt_depth, "queries": ns.vagt_queries, "fut_steps": ns.vagt_fut_steps, "fut_source": ns.vagt_fut_source,
            "ckpt_sha256": ns.vagt_ckpt_sha256, "exclude_sha256": ns.vagt_exclude_sha256, "include_sha256": ns.vagt_include_sha256}
    hist = prof.get("vagt_hist")
    if hist:                                                       # B-F3: the history levers, argv == built (each has its fcst_dvb_* regression arm)
        want.update({"hist_frames": ns.vagt_hist_frames, "hist_mode": ns.vagt_hist_mode, "hist_ego": ns.vagt_hist_ego, "hist_keys_sha256": ns.vagt_hist_keys_sha256})
        det["hist_built"] = {k: b.get(k) for k in ("hist_frames", "hist_mode", "hist_ego", "hist_keys_sha256", "hist_keys_n", "e_time_built", "w_ego_built", "n_hist_params", "n_slots", "slot_offsets_s")}
    for k, v in want.items():
        if b.get(k) != v:
            reasons.append(f"G-DVB {k}: argv {v!r} != built {b.get(k)!r}")
    reasons.extend(backbone_reasons(ns.vagt_backbone, b))
    ld, ldn = b.get("label_derange") or {}, ns.vagt_label_derange
    det["label_derange"] = ld
    if ld.get("seed") != ldn or ld.get("applied") is not (ldn > 0):
        reasons.append(f"G-DVB label_derange: argv {ldn!r} != built {ld}")
    elif ldn > 0:
        want_perm = T.label_derangement(ld.get("n", 0), ldn) if ld.get("n", 0) >= 2 else None
        if ld.get("n") != au["pool_keys"] or ld.get("fixed_points") != 0:
            reasons.append(f"G-DVB label_derange: the label map has {ld.get('fixed_points')} fixed points over {ld.get('n')} keys (must be 0 over the {au['pool_keys']} pool keys): the labels are not deranged")
        elif want_perm is None or ld.get("perm_sha256") != __import__("hashlib").sha256(want_perm.astype("<i8").tobytes()).hexdigest():
            reasons.append("G-DVB label_derange: the built label map is not the Sattolo derangement of its seed")
    bw = b.get("weights") or {}
    for k in ("exist", "cls", "box", "yaw", "vel", "fut"):
        if bw.get(k) != getattr(ns, f"vagt_w_{k}"):
            reasons.append(f"G-DVB loss weight {k}: argv {getattr(ns, f'vagt_w_{k}')!r} != built {bw.get(k)!r}")
    if not b.get("lr") or any(x != ns.vagt_lr for x in b["lr"]):
        reasons.append(f"G-DVB lr: argv {ns.vagt_lr!r} != the optimiser's {b.get('lr')!r}")
    for k, flag, regk in (("ckpt_sha256", ns.vagt_ckpt_sha256, "ckpt_sha256"), ("exclude_sha256", ns.vagt_exclude_sha256, "exclude_sha256"), ("include_sha256", ns.vagt_include_sha256, "include_sha256")):
        if flag != prof[regk] or b.get(k) != prof[regk]:
            reasons.append(f"G-DVB {k}: argv {flag[:12]} / built {str(b.get(k))[:12]} is not the registered {prof[regk][:12]}")
    if ns.vagt_frame_index_sha256 != prof["frame_index_sha256"] or au.get("frame_index_sha256") != prof["frame_index_sha256"]:
        reasons.append(f"G-DVB frame map: argv sha256 {ns.vagt_frame_index_sha256[:12]} / built {str(au.get('frame_index_sha256'))[:12]} is not the registered {prof['frame_index_sha256'][:12]}")
    if au.get("frame_index_keys_missing") != 0:
        reasons.append(f"G-DVB frame map: --vagt-frame-index lacks {au.get('frame_index_keys_missing')} training keys (must be 0; a key without its frame map is refused, never skipped)")
    if hist:
        if (ns.vagt_hist_frames, ns.vagt_hist_mode, ns.vagt_hist_ego) != (hist["frames"], hist["mode"], hist["ego"]) or ns.vagt_hist_keys_sha256 != prof["hf_keys_sha256"] or b.get("hist_keys_sha256") != prof["hf_keys_sha256"]:
            reasons.append(f"G-DVB history: argv ({ns.vagt_hist_frames}, {ns.vagt_hist_mode}, {ns.vagt_hist_ego}) keys {ns.vagt_hist_keys_sha256[:12]} / built keys {str(b.get('hist_keys_sha256'))[:12]} is not the registered "
                           f"({hist['frames']}, {hist['mode']}, {hist['ego']}) keys {prof['hf_keys_sha256'][:12]}")
        if b.get("hist_keys_n") != prof["pool_keys"]:
            reasons.append(f"G-DVB history keys: the sampler's index holds {b.get('hist_keys_n')} keys, the registered pinned list {prof['pool_keys']}: the list is not what the head trains on")
        exp_hp = (hist["frames"] * ns.vagt_ctx_dim) + ((hist["frames"] * ns.vagt_ctx_dim + ns.vagt_ctx_dim) if hist["ego"] else 0)
        if b.get("n_hist_params") != exp_hp or b.get("e_time_built") is not True or b.get("w_ego_built") is not bool(hist["ego"]) or b.get("n_slots") != hist["frames"]:
            reasons.append(f"G-DVB history head: built e_time {b.get('e_time_built')} W_ego {b.get('w_ego_built')} adding {b.get('n_hist_params')} parameters over {b.get('n_slots')} slots; the argv implies {exp_hp} (W_ego {bool(hist['ego'])}) over {hist['frames']}")
        pf = au.get("hist_preflight") or {}
        if pf.get("keys") != prof["pool_keys"] or pf.get("not_ready") != 0 or pf.get("ctrl_failed") != 0:
            reasons.append(f"G-DVB history preflight: {pf}: every training key must resolve READY and pass CTRL-FRAME (and CTRL-REP-ID in repeat mode) before any GPU time is spent")
        if au.get("hist_keys_outside_pool") != 0:
            reasons.append(f"G-DVB history keys: {au.get('hist_keys_outside_pool')} keys outside the training pool")
    pool = au["pool_keys"]
    if pool != prof["pool_keys"]:
        reasons.append(f"G-DVB pool: {pool} training keys != the registered {prof['pool_keys']}")
    if au["include_logs"] != prof["include_logs"] or au["include_logs_in_excluded"] != 0 or au["pool_logs_outside_include"] != 0:
        reasons.append(f"G-DVB POOL50: {au['include_logs']} listed logs (registered {prof['include_logs']}), {au['include_logs_in_excluded']} in HC40, {au['pool_logs_outside_include']} pool logs outside the list")
    if au["pool_logs_in_excluded"] != 0:
        reasons.append(f"G-DVB exclusion: {au['pool_logs_in_excluded']} HC40 logs are in the training pool (must be 0)")
    if au["exclude_logs"] != prof["hc40_logs"] or au["exclude_logs_in_store"] <= 0:
        reasons.append(f"G-DVB exclusion: {au['exclude_logs']} listed logs ({au['exclude_logs_in_store']} in the store); the registered HC40 has {prof['hc40_logs']}")
    sm = b.get("sampler") or {}
    if sm.get("updates_reachable") is not True or sm.get("steps_per_epoch") != pool // ns.vagt_batch or sm.get("epochs_declared") != ns.vagt_epochs:
        reasons.append(f"G-DVB sampler: {sm}: the loader must reach {ns.vagt_max_updates} updates over {ns.vagt_epochs} drop_last epoch(s) of {pool // ns.vagt_batch} batches")
    exp_total = min(ns.vagt_max_updates, int(math.ceil(pool / ns.vagt_batch * ns.vagt_epochs / ns.vagt_accum)))
    if hist:                                                       # B-F3: the card's epoch cap binds below max-updates (sec 3); the schedule is the floor form (no partial third epoch)
        exp_total = min(ns.vagt_max_updates, (pool // ns.vagt_batch) * ns.vagt_epochs // ns.vagt_accum)
        det["schedule"] = {"steps_per_epoch": pool // ns.vagt_batch, "epoch_cap_updates": (pool // ns.vagt_batch) * ns.vagt_epochs // ns.vagt_accum, "total_updates": b.get("total_updates")}
    if b.get("total_updates") != exp_total:
        reasons.append(f"G-DVB steps: built {b.get('total_updates')} updates, the argv implies {exp_total} on {pool} keys")
    if b.get("head_params") != prof["head_params"] or b.get("head_params_in_optimiser") != prof["head_params"]:
        reasons.append(f"G-DVB head parameters {b.get('head_params')} / in the optimiser {b.get('head_params_in_optimiser')} != the registered {prof['head_params']}")
    if b.get("trunk_params_in_optimiser") != 0 or b.get("trunk_params_requiring_grad") != 0:
        reasons.append(f"G-DVB frozen trunk: {b.get('trunk_params_in_optimiser')} trunk parameters in the optimiser, {b.get('trunk_params_requiring_grad')} requiring grad (both must be 0)")
    if b.get("optimizer") != REGISTERED_BUILT["optimizer"] or any(list(x) != REGISTERED_BUILT["betas"] for x in b.get("betas", [None])) or any(x != REGISTERED_BUILT["weight_decay"] for x in b.get("weight_decay", [None])):
        reasons.append(f"G-DVB optimiser {b.get('optimizer')}/{b.get('betas')}/{b.get('weight_decay')} != registered {REGISTERED_BUILT}")
    if b.get("n_classes") != 4:
        reasons.append(f"G-DVB class head: {b.get('n_classes')} classes != 4 {{vehicle, pedestrian, bicycle, static}}")
    for f, k in (("--vagt-ckpt", "ckpt_sha256"), ("--vagt-exclude-logs", "exclude_sha256"), ("--vagt-include-logs", "include_sha256"), ("--vagt-frame-index", None), *((("--vagt-hist-keys", "hist_keys_sha256"),) if hist else ())):
        if f in data and (data.get(f) or {}).get("sha256") != (b.get(k) if k else au.get("frame_index_sha256")):
            reasons.append(f"G-DVB {f}: the data manifest sha256 {str((data.get(f) or {}).get('sha256'))[:16]} != the trainer's read")
    return C.verdict("G-DVB", reasons, det, arm=arm, rehearsal=rehearsal, inputs_read={f: data[f] for f in (prof.get("data_flags") or DATA_FLAGS) if f in data})


def GT_flag(argv: list, flag: str) -> str:
    import gate_token as GT
    v = GT.flag_values(argv, flag)
    return v[0] if v else "0"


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
        for t in prof["live_terms"]:
            if t not in m or not np.isfinite(m[t]):
                reasons.append(f"update {m.get('step')}: declared loss term {t!r} absent or non-finite")
        if not m.get("head_grad_abs", 0.0) > 0.0:
            reasons.append(f"update {m.get('step')}: the head received NO gradient (head_grad_abs {m.get('head_grad_abs')})")
    done = json.loads((smoke / "done.json").read_text(encoding="utf-8"))
    pr = done.get("probe") or {}
    det["probe"] = pr
    L, Z, P = pr.get("live", {}), pr.get("zero_w", {}), pr.get("positive_control", {})
    if not (L.get("head_grad_abs", 0.0) > 0.0 and L.get("head_n_with_grad") == L.get("head_n") and L.get("head_n_zero_grad") == 0):
        reasons.append(f"live probe: head gradient {L.get('head_grad_abs')} on {L.get('head_n_with_grad')}/{L.get('head_n')} parameters, {L.get('head_n_zero_grad')} exactly-zero "
                       f"({L.get('head_zero_grad_names')}): EVERY head parameter must get a non-zero gradient")
    if "fut" in prof["live_terms"] and not (L.get("n_counts") or {}).get("fut", 0) > 0:
        reasons.append("live probe: the future term was computed over ZERO items (no GT-observed future in the probe batch): the future head is untested")
    if L.get("trunk_n_with_grad") != 0 or L.get("trunk_grad_abs_max") != 0.0:
        reasons.append(f"live probe: C1's trunk received a gradient ({L.get('trunk_n_with_grad')} of {L.get('trunk_n_armed')} armed parameters, max |g| {L.get('trunk_grad_abs_max')}); it must be EXACTLY 0.0")
    if Z.get("head_grad_abs") != 0.0 or Z.get("head_n_with_grad") != Z.get("head_n"):
        reasons.append(f"weight-0 control: the head's gradient is {Z.get('head_grad_abs')} on {Z.get('head_n_with_grad')}/{Z.get('head_n')} (must be tensors of EXACTLY 0.0)")
    if not (P.get("trunk_grad_abs_max", 0.0) > 0.0 and P.get("trunk_n_with_grad", 0) > 0):
        reasons.append("positive control: with the ctx left attached the armed trunk parameters got NO gradient, so the zero reading above is not a measurement")
    if prof.get("vagt_hist"):                                      # B-F3: e_time and W_ego each receive a finite non-zero gradient; the weight-0 control reads exactly 0.0
        if not (L.get("e_time_grad_abs") or 0.0) > 0.0:
            reasons.append(f"live probe: e_time received NO gradient (|g| {L.get('e_time_grad_abs')})")
        if prof["vagt_hist"]["ego"] and not (L.get("w_ego_grad_abs") or 0.0) > 0.0:
            reasons.append(f"live probe: W_ego received NO gradient (|g| {L.get('w_ego_grad_abs')}): the ego term does not reach the keys")
        if Z.get("e_time_grad_abs") != 0.0 or (prof["vagt_hist"]["ego"] and Z.get("w_ego_grad_abs") != 0.0):
            reasons.append(f"weight-0 control: e_time |g| {Z.get('e_time_grad_abs')} / W_ego |g| {Z.get('w_ego_grad_abs')} (must be EXACTLY 0.0)")
    ldd, ldn = done.get("label_derange") or {}, int(GT_flag(argv, "--vagt-label-derange"))
    det["label_derange"] = ldd
    if ldn > 0 and not (ldd.get("applied") is True and ldd.get("dataset_n", 0) >= 2 and ldd.get("dataset_fixed_points") == 0):
        reasons.append(f"label derange {ldn}: the DATASET serves {ldd.get('dataset_fixed_points')} of {ldd.get('dataset_n')} items with their own labels (must be 0): the flag does not reach the data")
    if ldn == 0 and not (ldd.get("applied") is False and ldd.get("dataset_fixed_points") == ldd.get("dataset_n")):
        reasons.append(f"label derange 0 (off): the dataset's labels are not each token's own ({ldd})")
    b = json.loads((smoke / "built.json").read_text(encoding="utf-8"))
    if done.get("trunk_unchanged") is not True or done.get("trunk_state_sha256_before") != b.get("trunk_state_sha256") or done.get("trunk_state_sha256_after") != b.get("trunk_state_sha256"):
        reasons.append("C1's weights changed during the smoke (trunk state sha256 after != before / != the build's)")
    if b.get("trunk_params_in_optimiser") != 0:
        reasons.append("a trunk parameter is in the optimiser")
    return C.verdict("G-LIVE", reasons, det, arm=arm, rehearsal=rehearsal, inputs_read={f: data[f] for f in (prof.get("data_flags") or DATA_FLAGS) if f in data})


FORECAST_FORMAT = "vagt_forecast_head/1"


def _load_head(ck):
    if ck.get("format") == FORECAST_FORMAT:                        # B-F3: a history head; forecast_head is imported only for it
        import forecast_head as FH
        h = FH.build_forecast_head(FH.ForecastConfig(**ck["meta"]["head_config"]))
    else:
        import agent_head as AH
        h = AH.build_head(AH.VagtConfig(**ck["meta"]["head_config"]))
    h.load_state_dict(ck["head"])
    return h.eval()


def _head_apply(head, p):
    """the head's forward on a probe.npz: ctx_in (+ ego_in when the head was built with W_ego)."""
    import torch
    ctx = torch.from_numpy(p["ctx_in"])
    cfg = head.cfg
    if getattr(cfg, "hist_frames", 0):
        return head(ctx, torch.from_numpy(p["ego_in"]) if cfg.hist_ego else None)
    return head(ctx)


def check_eval(prof: dict, smoke: Path, r, arm=None, rehearsal=False) -> dict:
    import torch
    reasons, det = [], {}
    if r.returncode != 0 or not (smoke / "probe.npz").is_file() or not (smoke / "vagt_head.pt").is_file():
        reasons.append(f"no smoke probe (rc {r.returncode})")
        return C.verdict("G-EVAL", reasons, det, arm=arm, rehearsal=rehearsal)
    done = json.loads((smoke / "done.json").read_text(encoding="utf-8"))
    cp = (done.get("probe") or {}).get("ctx_parity", {})
    det["ctx_parity"] = cp
    if cp.get("n_scene_proj_calls") != 2 or cp.get("max_abs_diff") != 0.0:
        reasons.append(f"ctx identity: the ctx the trainer feeds the head differs from the model's visual_ctx by {cp.get('max_abs_diff')} ({cp.get('n_scene_proj_calls')} scene_proj calls)")
    ck = torch.load(smoke / "vagt_head.pt", map_location="cpu", weights_only=False)
    m = ck.get("meta", {})
    if ck.get("format") != (FORECAST_FORMAT if prof.get("vagt_hist") else "vagt_head/1") or m.get("ckpt_sha256") != prof["ckpt_sha256"] or m.get("exclude_sha256") != prof["exclude_sha256"] or m.get("include_sha256") != prof["include_sha256"]:
        reasons.append(f"vagt_head.pt header: format {ck.get('format')}, ckpt {str(m.get('ckpt_sha256'))[:12]}, exclude {str(m.get('exclude_sha256'))[:12]}, include {str(m.get('include_sha256'))[:12]}")
    head = _load_head(ck)
    p = np.load(smoke / "probe.npz", allow_pickle=False)
    with torch.no_grad():
        o = _head_apply(head, p)
    dd = max(float(np.abs(v.numpy() - p[k]).max()) for k, v in o.items())
    det["max_abs_loaded_head_vs_trainer_forward"] = dd
    if not dd <= 1e-5:
        reasons.append(f"the head rebuilt from vagt_head.pt differs from the trainer's in-memory head by {dd:.3g} on the same ctx")
    return C.verdict("G-EVAL", reasons, det, arm=arm, rehearsal=rehearsal)


def check_ckpt(prof: dict, argv: list, work: Path, arm=None, rehearsal=False) -> dict:
    import hashlib

    import gate_token as GT
    import torch
    reasons, det, runs = [], {}, {}
    extra = ["--vagt-smoke-steps", "2", "--vagt-smoke-batch", SMOKE_BATCH] + prof.get("smoke_extra", [])
    seed = int(GT.flag_values(argv, "--vagt-seed")[0])
    for nm, sd in (("A1", seed), ("A2", seed), ("B", seed + 1)):
        out = work / f"ckpt_{nm}"
        r = _run_trainer(_derived(argv, out, extra, drop=("--vagt-out", "--vagt-seed")) + ["--vagt-seed", str(sd)], arm, trainer=_trainer_path(prof))
        runs[nm] = out
        if r.returncode != 0:
            reasons.append(f"ckpt run {nm} failed (rc {r.returncode}): {_tail(r)}")
    if reasons:
        return C.verdict("G-CKPT", reasons, det, arm=arm, rehearsal=rehearsal)
    ld = {k: torch.load(v / "vagt_head.pt", map_location="cpu", weights_only=False) for k, v in runs.items()}

    def hsha(ck):
        h = hashlib.sha256()
        for k, v in sorted(ck["head"].items()):
            h.update(k.encode() + v.contiguous().numpy().tobytes())
        return h.hexdigest()
    det["sha_A1"], det["sha_A2"], det["sha_B_seed_plus1"] = hsha(ld["A1"]), hsha(ld["A2"]), hsha(ld["B"])
    p = np.load(runs["A1"] / "probe.npz", allow_pickle=False)
    head = _load_head(ld["A1"])
    with torch.no_grad():
        o = _head_apply(head, p)
    if max(float(np.abs(v.numpy() - p[k]).max()) for k, v in o.items()) != 0.0:
        reasons.append("round trip: the head loaded from vagt_head.pt is not the in-memory head that was saved")
    if det["sha_A1"] != det["sha_A2"]:
        reasons.append("determinism: two runs of the same argv give different heads")
    if det["sha_A1"] == det["sha_B_seed_plus1"]:
        reasons.append("seed reach: seed and seed+1 give the SAME head")
    return C.verdict("G-CKPT", reasons, det, arm=arm, rehearsal=rehearsal)


def run_checks(prof: dict, argv: list, pkg, out_dir: Path, *, want, emit, arm=None, rehearsal=False, data=None, suite=None) -> None:
    """launch_gate.run_checks's branch for runner == "vagt"."""
    data = data or {}
    work = Path(out_dir) / "work" / f"vagt_{time.time_ns()}"
    work.mkdir(parents=True, exist_ok=True)
    if "G-HYG" in want:
        emit(check_hyg(prof, argv, arm=arm, rehearsal=rehearsal))
    if "G-DVB" in want:
        emit(check_dvb(prof, argv, work, data, arm=arm, rehearsal=rehearsal))
    smoke, r = work / "smoke", None
    if "G-LIVE" in want or "G-EVAL" in want:
        r = _run_trainer(_derived(argv, smoke, ["--vagt-smoke-steps", str(SMOKE_STEPS), "--vagt-smoke-batch", SMOKE_BATCH] + prof.get("smoke_extra", [])), arm, trainer=_trainer_path(prof))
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
