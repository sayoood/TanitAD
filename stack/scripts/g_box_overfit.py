#!/usr/bin/env python3
"""g_box_overfit.py -- G-BOX-OVERFIT (SPEC_REFCV7 §14 A9, §15.1 A10): can the refcv7 LAUNCH box path memorise 16
real TRAIN frames?

The protocol is the box-head audit's ``raw/PREREG_G_BOX_OVERFIT.md`` (md5 ``594c71196cc5bbd527fee40b2cb0e3f1``)
VERBATIM, with A10's one reconciliation: rows with vis_frac < 0.05 (the prereg's "DROPPED", 49 rows) are IGNORE, so
control C3 reads **113 POSITIVE / 77 IGNORE**, and the loss mask and the DontCare scoring use all 77. Rows removed by
``visible_target_filter`` stay outside the target set.

LITERALS (changing one after a run is a goalpost move):
  * frames: ``raw/visibility/gbo_frameset.json`` (md5 b291404c...), 16 TRAIN windows; NOW = t + 7;
  * model: the LAUNCH box path (the launch argv's perception branch, reading the launch trunk and BEV), built fresh
    at seed 0 through the trainer's own pin; trainable = every tensor the box loss reaches (GATING) or box decoder +
    box memory only (``frozen_trunk``, informative);
  * loss: EXACTLY the launch box loss -- the trainer's own ``compute_losses_v3`` term ``box3d`` (focal presence,
    per-layer supervision, VIS-1 POSITIVES + the 77-row IGNORE mask, the launch class weights, z and h);
  * ⭐ A13 (SPEC_REFCV7 §18): the LAUNCH optimiser AS BUILT -- the trainer's own ``build_optimizer`` on the launch
    argv (``--opt dd --lr 1e-4``: AdamW, DD's two groups, the trunk at 0.5 x lr, weight decay 1e-4) and
    ``clip_grad_norm_`` 10.0 every step, held at those PEAK lrs, no warm-up. (The early runs' AdamW 2e-4
    on every tensor, no clip, contradicted the prereg's own claim to test the launch box path.) ⭐ A17 (SPEC_REFCV7
    §22, the PI): both groups hold the peaks for steps 0-1,799, then follow a COSINE decay from peak to 0 over steps
    1,800-2,000 (the final 10 %), one factor for every group so their ratio is kept. The config is the
    refcv7 canonical argv + the A9 flags, so the box head reads NEW-2's pooled BEV (``--bev-source
    map_hires_pool``) and the replay builds the 10 cm branch and attaches its fine store as ``train()`` does;
  * batch 4 frames per step by a seeded ``randperm`` over the 16 (seed 0); N = 2,000 steps (500 passes);
  * log every 100 steps; score on all 16 frames in eval mode under the eval rule (P0 / A9: greedy 2 m BEV,
    POSITIVE ∪ IGNORE, DontCare) at the declared gate sigma(presence) >= 0.5.

PASS at step 2,000 iff ALL of: (1) AP@2 m >= 0.90; (2) P >= 0.90 AND R >= 0.90; (3) |Σ confident - 113| / 113 <=
0.10; (4) Hungarian-pair median centre error <= 0.30 m, median |dl|+|dw| <= 0.30 m, median |dz| <= 0.15 m; (5) greedy-
TP class accuracy >= 0.90; (6) the loss finite at every step and the presence term <= 0.25 x its step-0 value.
MUST FAIL: ``memory_zeros`` fails (1); ``presence_w0`` fails (2) and (3) -- if either passes the result is VOID.
CONTROLS: C1 GT-as-slots reads AP 1.0, P = R = 1.0, Σ confident = 113 exactly; C2 constant presence reads AUROC 0.5
exactly; C3 113 / 77 with per-frame POS and IGN + DROP of the frame set and its md5; C4 step 0 is reported.

⭐ OPTION B (H-NT-DECIDE-1, 2026-10-22): ONE FROZEN FRAME SET PER LAUNCH PROFILE. ``--frameset-profile`` (default
``refcv8``, whose path is unchanged) picks the frame-set file, its md5 and the C3 literals from ``FRAMESETS``; the
§5 bars, the arms, the optimiser and the schedule are SHARED. ``refcv8-nt``'s frames come from the SAME frozen
selector (``SELECTOR_MD5``) run labels-only on the NT launch's TRAIN token-episodes
(``stack/ops/refcv8nt_box_audit/raw/PREREG_G_BOX_OVERFIT_ADDENDUM_NT.md``, whose md5 the record carries), and the
launch gate re-judges ``frameset_profile`` / ``frameset_md5`` / ``addendum_md5`` / ``literals.n_pos`` /
``literals.n_ign`` / the C3 totals against its own ``PROFILES["refcv8-nt"]["box_overfit"]``.

``--binding`` is OFF by default: an early run stamps ``"binding": false`` and a ``commit`` field that can never
equal a launch sha, so the launch gate cannot consume it (Master Mind, 2026-09-27). A11 (SPEC_REFCV7 §16): a
BINDING record binds through the code closure that ``stack/scripts/closure_run.py`` records around this UNMODIFIED
script (every in-tree module in ``sys.modules`` -- ``_load_by_path`` registers the trainer there, and the audit
loader is VENDORED as ``tanitad.eval.refcv6_loader`` so it lies in stack/, the tree the closure is verified on --
the data-contract sha256s, the argv, this record's sha256, the exit status), not through ``--commit``.
``--launch-argv`` takes the CANONICAL run file (``stack/ops/runs.d/<run>.argv.json``, an object with ``"argv"``) or a
plain list; the record's ``launch_argv_sha256`` is over the argv list as compact JSON (the gate's form).
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
STACK = HERE.parents[1]
SCRIPTS = STACK / "scripts"
for _p in (str(STACK), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

PREREG_MD5 = "594c71196cc5bbd527fee40b2cb0e3f1"
FRAMESET_MD5 = "b291404c36f83c3e397e3b90367e8e7b"
SELECTOR_MD5 = "f9f93f92b60a979b581b8f78be2ec6db"
N_FRAMES, N_POS, N_IGN = 16, 113, 77
#: ⭐ OPTION B: the FROZEN frame set of each launch profile -- the file under ``<audit>/raw/visibility/``, its md5, the
#: C3 literals (POS, IGN + DROP after A10) and the prereg addendum (under ``<audit>/raw/``) that registers it. Every
#: entry comes from the SAME selector (``SELECTOR_MD5``) and is scored against the SAME ``BARS``. ``launch_gate.PROFILES
#: [<profile>]["box_overfit"]`` holds its own copy of these values and re-judges the record against it.
FRAMESETS = {
    "refcv8": {"file": "gbo_frameset.json", "md5": FRAMESET_MD5, "n_frames": N_FRAMES, "n_pos": N_POS,
               "n_ign": N_IGN, "addendum": None, "addendum_md5": None},
    "refcv8-nt": {"file": "gbo_frameset_nt.json", "md5": "bb60278ce8d763cc5151cbcc1cb32735", "n_frames": 16,
                  "n_pos": 122, "n_ign": 108, "addendum": "PREREG_G_BOX_OVERFIT_ADDENDUM_NT.md",
                  "addendum_md5": "a9515574d356a359e08fc39dbac46d71"},
}
STEPS, BATCH, LR, LOG_EVERY, SEED = 2000, 4, 2e-4, 100, 0
BARS = {"ap2m": 0.90, "prec": 0.90, "rec": 0.90, "count_rel": 0.10, "centre_p50_m": 0.30,
        "size_p50_m": 0.30, "z_p50_m": 0.15, "cls_acc": 0.90, "presence_ratio": 0.25}
ARMS = ("main", "memory_zeros", "presence_w0", "frozen_trunk", "targets_filter_only")
MUST_FAIL = {"memory_zeros": ("1",), "presence_w0": ("2", "3")}
INFORMATIVE = ("frozen_trunk", "targets_filter_only")
#: A14 (SPEC_REFCV7 §19) + A14.1 (§19.1): the ONE-FRAME test. The frame = the frame-set frame with the most VIS-1
#: POSITIVES (ties -> first): 384cb23868d0 t = 149, 13 POSITIVE -- the ladder's frame. PASS iff BOTH at step 500:
#: (i) the median sigmoid presence of the Hungarian-matched slots (eval rule) >= 0.50; (ii) the mean share of targets
#: keeping their matched ANCHOR over the final 100 steps, in 25-step windows, >= 0.80 -- the anchor is the selected CELL
#: under HQS (``--slot-query-select heatmap``: a top-K rank index churns as scores move, the cell does not) and the
#: QUERY otherwise (``learned_ref``, and the ``unanchored`` red arm = the MAIN decoder, run as its own invocation).
ONE_FRAME_STEPS, ONE_FRAME_EVERY = 500, 25
ONE_FRAME_BARS = {"p_matched_median": 0.50, "assign_keep_final100": 0.80}
ONE_FRAME_ARMS = ("main", "anchors_removed")
#: A13: the trainer's ``clip_grad_norm_(model.parameters(), 10.0)`` in ``train()`` -- a LITERAL there, so a test reads
#: it back out of the trainer's source (``trainer_clip_literal``) and holds this constant to it.
CLIP_NORM = 10.0
OPTIMIZER_RULE = ("A13 (SPEC_REFCV7 §18): the trainer's build_optimizer(model, launch args) -- --opt dd: AdamW, "
                  "DD's two groups (core.encoder.* at --encoder-lr-mult x lr, the rest at --lr), --weight-decay -- "
                  "at those PEAK lrs, no warm-up; clip_grad_norm_(model.parameters(), 10.0) every step; A17 (§22): "
                  "the peaks held through step 1,799, then a cosine decay to 0 over steps 1,800-2,000")
#: A17 (SPEC_REFCV7 §22): the lr SCHEDULE of every G-BOX-OVERFIT arm, as a literal the launch gate compares. Every
#: group's lr at optimiser step s (1-based; the update that produces step s) = its peak x ``lr_factor(s)``.
LR_SCHEDULE = {"rule": "A17", "hold_peak_through_step": 1799, "decay": "cosine", "decay_from_step": 1800,
               "decay_to_step": 2000, "final_factor": 0.0}
#: the A17 factor at the steps the SPEC names -- a LITERAL table a schedule is held to (the constant A13 schedule
#: fails it at 1,900 and 2,000)
A17_FACTOR_TABLE = {0: 1.0, 1799: 1.0, 1800: 1.0, 1900: 0.5, 2000: 0.0}


def md5_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def log(msg: str) -> None:
    print(f"[gbo {time.strftime('%H:%M:%S')}] {msg}", flush=True)


GPU_JOB_PATTERNS = ("gmo_early", "gate_", "launch_gate", "refc_v3_train.py", "g_box_overfit.py")


def other_gpu_jobs(patterns=GPU_JOB_PATTERNS, proc_root: str = "/proc", me: int | None = None) -> list:
    """Other python processes whose command line names a GPU job (Thor's nvidia-smi reports no per-process usage),
    INCLUDING another harness run (a concurrent +R6 arm shares the GPU exactly as a foreign job does). Stamped on
    every log row as ``gpu_shared_with``: a shared GPU makes s/step informative only (Master Mind 2026-09-27). Only
    this process's own pid is excluded; nothing is ever signalled."""
    out = []
    me = os.getpid() if me is None else int(me)
    try:
        for d in sorted(os.listdir(proc_root)):
            if not d.isdigit() or int(d) == me:
                continue
            try:
                with open(os.path.join(proc_root, d, "cmdline"), "rb") as fh:
                    cmd = fh.read().replace(b"\x00", b" ").decode("utf-8", "replace")
            except OSError:
                continue
            if "python" in cmd and any(p in cmd for p in patterns):
                out.append(f"pid {d}: {cmd[:120]}")
    except OSError:
        return [f"<unreadable {proc_root}>"]
    return out


# --------------------------------------------------------------------------------------------------------- #
# the literal pieces (pure; unit-tested)                                                                   #
# --------------------------------------------------------------------------------------------------------- #
def lr_factor(step: int, steps: int = STEPS) -> float:
    """A17: the multiplier on EVERY group's peak lr at optimiser step ``step`` of an arm of ``steps`` steps: 1.0 before
    the final 10 % (``start = steps - steps // 10`` = 1,800 of 2,000), then ``0.5 * (1 + cos(pi * (step - start) /
    (steps - start)))`` -- 1.0 at ``start``, 0.5 half-way, 0.0 at ``steps`` (and beyond)."""
    steps = int(steps)
    start = steps - steps // 10
    if step < start:
        return 1.0
    if step >= steps:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * (step - start) / float(steps - start)))


def schedule_mismatches(fn, table: dict | None = None, steps: int = STEPS) -> list:
    """Every step of A17's literal table at which ``fn(step, steps)`` differs (1e-12) -> [] for the A17 schedule."""
    table = A17_FACTOR_TABLE if table is None else table
    out = []
    for st, want in sorted(table.items()):
        got = float(fn(st, steps))
        if abs(got - float(want)) > 1e-12:
            out.append(f"step {st}: factor {got} != A17's {want}")
    return out


def trainer_clip_literal(src: str) -> float:
    """The max-norm literal of the ONE ``clip_grad_norm_(model.parameters(), <x>)`` call inside the trainer's
    ``train()``; refuses zero or several (a second clip site would make "the launch's clip" ambiguous)."""
    import ast
    tree = ast.parse(src)
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train"]
    if len(fn) != 1:
        raise SystemExit(f"[gbo] {len(fn)} top-level train() functions in the trainer source")
    vals = []
    for n in ast.walk(fn[0]):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", None)) == "clip_grad_norm_":
            if len(n.args) < 2 or not isinstance(n.args[1], ast.Constant):
                raise SystemExit("[gbo] a clip_grad_norm_ call in train() without a literal max-norm")
            vals.append(float(n.args[1].value))
    if len(vals) != 1:
        raise SystemExit(f"[gbo] {len(vals)} clip_grad_norm_ calls in train(); A13 reads exactly one")
    return vals[0]


def optimizer_spec(opt, clip) -> dict:
    """What an optimiser IS, comparably: its class, every group's name / lr / weight decay / betas / eps and tensor
    ids, and the clip applied before each step (None = no clip)."""
    groups = []
    for g in opt.param_groups:
        groups.append({"name": g.get("name"), "lr": float(g["lr"]), "weight_decay": float(g.get("weight_decay", 0.0)),
                       "betas": [float(x) for x in g.get("betas", ())], "eps": float(g.get("eps", 0.0)),
                       "n_tensors": len(g["params"]), "param_ids": sorted(id(q) for q in g["params"])})
    return {"class": type(opt).__name__, "groups": groups, "clip": None if clip is None else float(clip)}


def spec_mismatches(got: dict, want: dict) -> list:
    """Every difference between two ``optimizer_spec``s, named; [] means equal."""
    out = []
    if got["class"] != want["class"]:
        out.append(f"class {got['class']} != {want['class']}")
    if got["clip"] != want["clip"]:
        out.append(f"clip {got['clip']} != {want['clip']}")
    if len(got["groups"]) != len(want["groups"]):
        out.append(f"groups {len(got['groups'])} != {len(want['groups'])}")
        return out
    for i, (a, b) in enumerate(zip(got["groups"], want["groups"])):
        for k in ("name", "lr", "weight_decay", "betas", "eps", "n_tensors", "param_ids"):
            if a[k] != b[k]:
                out.append(f"group {i} {k}: {a[k] if k != 'param_ids' else len(a[k])} != "
                           f"{b[k] if k != 'param_ids' else len(b[k])}")
    return out


def public_spec(spec: dict) -> dict:
    """``optimizer_spec`` for a record (tensor ids dropped: they are process-local)."""
    return {**spec, "groups": [{k: v for k, v in g.items() if k != "param_ids"} for g in spec["groups"]]}


def launch_optimizer(tr, model, args):
    """A13: the LAUNCH optimiser AS BUILT -- ``tr.build_optimizer(model, args)``, never a re-spelling of it -- held
    at its peak lrs (no LambdaLR is attached), with the trainer's clip. -> (optimizer, spec)."""
    opt = tr.build_optimizer(model, args)
    return opt, optimizer_spec(opt, CLIP_NORM)


def batch_schedule(n_frames: int = N_FRAMES, batch: int = BATCH, steps: int = STEPS, seed: int = SEED) -> list:
    """The harness's seeded ``randperm`` over the frames, ``batch`` per step, passes back to back."""
    g = torch.Generator().manual_seed(int(seed))
    out = []
    while len(out) < steps:
        perm = torch.randperm(int(n_frames), generator=g).tolist()
        for k in range(0, int(n_frames), int(batch)):
            out.append(perm[k:k + int(batch)])
    return out[:steps]


def ece_10bin(p, y) -> float:
    """10-bin ECE of sigma(presence) vs the Hungarian-matched label -- INFORMATIVE (the prereg logs it; A10: no
    calibration map is fitted and no check reads this)."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if p.size == 0:
        return float("nan")
    bins = np.minimum((p * 10).astype(int), 9)
    e = 0.0
    for k in range(10):
        m = bins == k
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def score_packs(packs: list) -> dict:
    """The prereg's per-log-point numbers from the eval rule's packs (``detection_metrics`` for everything it
    defines; the size / z medians and the ECE here)."""
    from tanitad.eval import detection_metrics as DM
    m = DM.summarise(packs, "box3d")
    sz = np.concatenate([pk.get("pair_size_err", np.zeros(0)) for pk in packs]) if packs else np.zeros(0)
    zz = np.concatenate([pk.get("pair_z_err", np.zeros(0)) for pk in packs]) if packs else np.zeros(0)
    P = np.concatenate([1.0 / (1.0 + np.exp(-pk["logit"].astype(np.float64)))[~pk["exempt"]] for pk in packs]) \
        if packs else np.zeros(0)
    M = np.concatenate([pk["matched"][~pk["exempt"]] for pk in packs]) if packs else np.zeros(0, bool)
    pr = DM.pr_equal_gate(packs) if packs else {"gate": float("nan"), "precision": float("nan"),
                                                 "recall": float("nan")}
    return {"ap2m": m["eval_box3d_ap2m"], "prec": m["eval_box3d_prec@gate"], "rec": m["eval_box3d_rec@gate"],
            "n_conf": m["eval_box3d_n_conf"], "n_pos": m["eval_box3d_n_pos"], "n_ignore": m["eval_box3d_n_ignore"],
            "conf_ratio": m["eval_box3d_conf_ratio"], "centre_p50_m": m["eval_box3d_centre_err_p50"],
            "size_p50_m": float(np.median(sz)) if sz.size else float("nan"),
            "z_p50_m": float(np.median(zz)) if zz.size else float("nan"),
            "cls_acc": m["eval_box3d_cls_acc_tp"], "auroc_matched": m["eval_box3d_auroc_matched"],
            "presence_ece_matched_informative": ece_10bin(P, M),
            # INFORMATIVE (Master Mind 2026-09-27): the TRAIN P = R gate on these frames -- AP is threshold-free and
            # shows whether RANKING is learning even while no slot crosses the declared 0.5
            "pr_equal_gate_informative": pr["gate"], "pr_equal_prec_informative": pr["precision"],
            "pr_equal_rec_informative": pr["recall"]}


def criteria(s: dict, *, presence_step0: float, presence_end: float, finite: bool, n_pos: int = N_POS) -> dict:
    """PREREG §5, literally. Each entry: value(s), bar, pass. NaN never passes. ``n_pos`` = the frame set's POSITIVES
    (criterion 3's count; ``FRAMESETS[<profile>]["n_pos"]``)."""
    def ge(v, b):
        return bool(v == v and v >= b)

    def le(v, b):
        return bool(v == v and v <= b)
    cnt = abs(float(s["n_conf"]) - n_pos) / n_pos
    ratio = (presence_end / presence_step0) if presence_step0 and presence_step0 == presence_step0 else float("nan")
    c = {"1": {"what": "AP@2 m BEV >= 0.90", "value": s["ap2m"], "pass": ge(s["ap2m"], BARS["ap2m"])},
         "2": {"what": "precision >= 0.90 AND recall >= 0.90 at the declared gate",
               "value": [s["prec"], s["rec"]], "pass": ge(s["prec"], BARS["prec"]) and ge(s["rec"], BARS["rec"])},
         "3": {"what": f"|sum confident - {n_pos}| / {n_pos} <= 0.10", "value": [s["n_conf"], cnt],
               "pass": le(cnt, BARS["count_rel"])},
         "4": {"what": "median centre <= 0.30 m, |dl|+|dw| <= 0.30 m, |dz| <= 0.15 m (Hungarian pairs)",
               "value": [s["centre_p50_m"], s["size_p50_m"], s["z_p50_m"]],
               "pass": le(s["centre_p50_m"], BARS["centre_p50_m"]) and le(s["size_p50_m"], BARS["size_p50_m"])
               and le(s["z_p50_m"], BARS["z_p50_m"])},
         "5": {"what": "greedy-TP class accuracy >= 0.90", "value": s["cls_acc"], "pass": ge(s["cls_acc"], BARS["cls_acc"])},
         "6": {"what": "loss finite every step AND presence(2000) <= 0.25 x presence(0)",
               "value": [bool(finite), presence_step0, presence_end, ratio],
               "pass": bool(finite) and le(ratio, BARS["presence_ratio"])}}
    c["PASS"] = all(v["pass"] for k, v in c.items() if k != "PASS")
    return c


def arm_verdict(arm: str, crit: dict) -> str:
    """``main`` -> PASS / FAIL; a must-fail arm -> 'failed as required' or VOID; informative arms -> reported."""
    if arm == "main":
        return "PASS" if crit["PASS"] else "FAIL"
    if arm in MUST_FAIL:
        failed = all(not crit[k]["pass"] for k in MUST_FAIL[arm])
        return "failed as required" if failed else "VOID (a must-fail arm passed its criteria)"
    return "informative: " + ("would pass" if crit["PASS"] else "would fail")


def gt_as_slot_packs(packs: list) -> list:
    """C1: every POSITIVE written into the slot format (presence +20, the true class), all other slots empty (-20)
    and parked at (1000, 1000) m; IGNORE rows get no slot."""
    out = []
    for pk in packs:
        n = len(pk["logit"])
        pos = np.nonzero(pk["pos"])[0]
        q = copy.deepcopy(pk)
        q["logit"] = np.full(n, -20.0, np.float32)
        q["xy"] = np.full((n, 2), 1000.0, np.float32)
        q["cls"] = np.zeros(n, np.int16)
        q["matched"] = np.zeros(n, bool)
        q["exempt"] = np.zeros(n, bool)
        for s, g in enumerate(pos.tolist()[:n]):
            q["logit"][s] = 20.0
            q["xy"][s] = pk["gt_xy"][g]
            q["cls"][s] = pk["gt_cls"][g]
            q["matched"][s] = True
        q["cls_corr"] = q["cls"].copy()
        q["pair_err"] = np.zeros(len(pos))
        q["pair_size_err"] = np.zeros(len(pos))
        q["pair_z_err"] = np.zeros(len(pos))
        out.append(q)
    return out


def constant_presence_packs(packs: list) -> list:
    out = []
    for pk in packs:
        q = copy.deepcopy(pk)
        q["logit"] = np.zeros_like(pk["logit"])
        out.append(q)
    return out


def control_c1_c2(packs: list, n_pos: int = N_POS) -> dict:
    from tanitad.eval import detection_metrics as DM
    s1 = score_packs(gt_as_slot_packs(packs))
    c1 = {"ap2m": s1["ap2m"], "prec": s1["prec"], "rec": s1["rec"], "n_conf": s1["n_conf"],
          "pass": s1["ap2m"] == 1.0 and s1["prec"] == 1.0 and s1["rec"] == 1.0 and s1["n_conf"] == float(n_pos)}
    m2 = DM.summarise(constant_presence_packs(packs), "box3d")
    c2 = {"auroc_matched": m2["eval_box3d_auroc_matched"], "pass": m2["eval_box3d_auroc_matched"] == 0.5}
    return {"C1": c1, "C2": c2}


def control_c3(per_frame: list, frameset: dict, frameset_md5: str, literals: dict | None = None) -> dict:
    """``per_frame`` = [(sha12, t, n_pos, n_ign)] in the frame set's order, from ``vis1.vis1_split`` on the
    harness's OWN target blocks. A10: POS and IGN + DROP of the frame set; totals 113 / 77 (``literals`` = the
    profile's ``FRAMESETS`` entry; default refcv8's)."""
    w = FRAMESETS["refcv8"] if literals is None else literals
    lit = (int(w["n_pos"]), int(w["n_ign"]))
    want = [(f["sha12"], int(f["t"]), int(f["positive"]), int(f["ignore"]) + int(f["dropped"]))
            for f in frameset["frames"]]
    got = [(str(a), int(b), int(c), int(d)) for (a, b, c, d) in per_frame]
    tot = (sum(x[2] for x in got), sum(x[3] for x in got))
    return {"per_frame_equal": got == want, "totals": list(tot), "want_totals": list(lit),
            "frameset_md5": frameset_md5, "frameset_md5_ok": frameset_md5 == w["md5"],
            "mismatch": [(g, x) for g, x in zip(got, want) if g != x][:8],
            "pass": got == want and tot == lit and frameset_md5 == w["md5"]}


# --------------------------------------------------------------------------------------------------------- #
# the loop (adapter-agnostic)                                                                              #
# --------------------------------------------------------------------------------------------------------- #
def run_arm(adapter, arm: str, *, steps: int = STEPS, log_every: int = LOG_EVERY, lr: float | None = None,
            seed: int = SEED, n_frames: int = N_FRAMES, batch: int = BATCH, n_pos: int = N_POS) -> dict:
    """One arm. ``adapter`` provides: ``setup(arm, seed)``, ``params(arm)``, ``optimizer(arm, params, lr) ->
    (optimizer, spec)``, ``clip()`` (applied before every step when the spec carries a clip), ``loss(idx) ->
    tensor``, ``evaluate() -> (packs, presence)``, ``teardown()``. ``lr`` is for TOY adapters only: the real adapter
    REFUSES it (A13 -- the launch optimiser, as built)."""
    adapter.setup(arm, seed)
    t0 = time.time()
    sched = batch_schedule(n_frames, batch, steps, seed)
    packs0, pres0 = adapter.evaluate()
    rows = [{"step": 0, **score_packs(packs0), "presence": pres0}]
    params = adapter.params(arm)
    opt, ospec = adapter.optimizer(arm, params, lr=lr)
    do_clip = ospec.get("clip") is not None
    # ⭐ A17: every group's PEAK, read off the optimiser as built; the update of step s runs at peak x lr_factor(s)
    peaks = [float(g["lr"]) for g in opt.param_groups]
    finite = True
    losses = []
    t_steps = time.time()
    for step, idx in enumerate(sched, start=1):
        fac = lr_factor(step, steps)
        for g, pk in zip(opt.param_groups, peaks):
            g["lr"] = pk * fac
        opt.zero_grad(set_to_none=True)
        L = adapter.loss(idx)
        if not bool(torch.isfinite(L).all()):
            finite = False
            log(f"{arm}: NON-FINITE loss at step {step}")
            break
        L.backward()
        if do_clip:
            adapter.clip()
        opt.step()
        losses.append(float(L.detach()))
        if step % log_every == 0 or step == steps:
            pk, pres = adapter.evaluate()
            row = {"step": step, "loss_mean_since_last": float(np.mean(losses[-log_every:])),
                   **score_packs(pk), "presence": pres,
                   "s_per_step": (time.time() - t_steps) / step,
                   "lr_factor": fac, "group_lrs": [float(g["lr"]) for g in opt.param_groups]}
            if torch.cuda.is_available():
                row["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
            row["gpu_shared_with"] = other_gpu_jobs()
            rows.append(row)
            log(f"{arm} step {step}: AP {row['ap2m']:.3f} P {row['prec']:.3f} R {row['rec']:.3f} "
                f"conf {row['n_conf']:.0f} centre {row['centre_p50_m']:.3f} pres {pres:.4f}")
    final = rows[-1]
    crit = criteria(final, presence_step0=pres0, presence_end=final["presence"], finite=finite and
                    final["step"] == steps, n_pos=n_pos)
    res = {"arm": arm, "rows": rows, "criteria": crit, "verdict": arm_verdict(arm, crit),
           "n_trainable_tensors": len(params), "n_trainable_params": int(sum(p.numel() for p in params)),
           "wall_s": round(time.time() - t0, 1), "s_per_step": final.get("s_per_step"),
           "peak_mem_gb": final.get("peak_mem_gb"), "optimizer": public_spec(ospec),
           "lr_schedule": dict(LR_SCHEDULE),
           "controls_step0_packs": packs0}
    adapter.teardown()
    return res


def one_frame_index(per_frame) -> int:
    """The frame with the most VIS-1 POSITIVES (ties -> the first): the ladder's frame."""
    return int(np.argmax([int(x[2]) for x in per_frame]))


def keep_share(prev: list | None, cur: list | None):
    """The share of targets whose matched slot index is unchanged between two assignments ({target: slot} per
    frame), or None when either is missing."""
    if prev is None or cur is None:
        return None
    tot = sum(len(b) for b in cur)
    same = sum(int(a.get(k) == v) for a, b in zip(prev, cur) for k, v in b.items())
    return same / tot if tot else None


def one_frame_verdict(rows: list, final_p: float | None, steps: int = ONE_FRAME_STEPS,
                      every: int = ONE_FRAME_EVERY, key: str = "keep") -> dict:
    """A14/A14.1's literals from the logged rows: (i) ``final_p`` (the eval-rule median presence of the matched slots at
    the last step) >= 0.50; (ii) the mean of the ``key`` shares logged in the final 100 steps >= 0.80 (``key`` =
    ``"anchor_keep"`` under HQS -- the matched CELL -- and ``"keep"`` -- the matched QUERY -- otherwise). NaN never
    passes."""
    fin = [r[key] for r in rows if r.get(key) is not None and r["step"] > steps - 100]
    m = float(np.mean(fin)) if fin else float("nan")
    i_ok = bool(final_p is not None and final_p == final_p and final_p >= ONE_FRAME_BARS["p_matched_median"])
    ii_ok = bool(m == m and m >= ONE_FRAME_BARS["assign_keep_final100"])
    return {"i_p_matched_median": final_p, "i_pass": i_ok, "ii_keep_final100": m, "ii_key": key,
            "ii_windows": len(fin), "ii_pass": ii_ok, "PASS": i_ok and ii_ok}


def run_one_frame(adapter, arm: str, *, steps: int = ONE_FRAME_STEPS, every: int = ONE_FRAME_EVERY) -> dict:
    """A14's one-frame test for one arm: the ladder's frame, batch 1, the adapter's (A13) optimiser and clip -- at the
    CONSTANT peak lrs (A14.1 as registered; A17's decay names the G-BOX-OVERFIT arms only); the
    last layer's assignment captured inside ``box3d_loss_row`` at every logged TRAINING step; the eval rule every
    ``every`` steps."""
    from tanitad.models import agent_slots as _AS
    from tanitad.models import box3d_head as _B3
    adapter.setup(arm, SEED)
    br_ = getattr(getattr(adapter, "model", None), "_perception", None)
    anchor_is_cell = getattr(br_, "box_heat", None) is not None and arm != "anchors_removed"
    params = adapter.params(arm)
    opt, ospec = adapter.optimizer(arm, params, lr=None)
    do_clip = ospec.get("clip") is not None
    fi = one_frame_index(adapter.per_frame)
    all_items = adapter.items
    adapter.items = [all_items[fi]]
    PB = adapter.tr._perc
    # refcv9 B3: a loss-changing lever (--r9-box-quality / -dn / -inloss-nms) routes the box row to ``box_b3.box3d_loss_row_b3``
    # (``box_b3_flag.box3d_row``, which imports it at CALL time), NOT to ``PB.box3d_loss_row`` -- so wrapping only the latter captures nothing
    # under B3 (the ``inside`` flag never rises and every ``keep`` reads None). Both entry points are wrapped; OFF never calls the second.
    from tanitad.models import box_b3 as _BB3
    b3_cfg = getattr(getattr(adapter, "model", None), "_r9_box_b3", None)       # None: no own-head lever on this build
    cap = {"on": False, "inside": False, "calls": [], "pred": None}
    o_row, o_ms, o_b3, o_b3row = PB.box3d_loss_row, _AS.match_slots, _B3.match_slots, _BB3.box3d_loss_row_b3

    def _inside(fn):
        def wrapped(*aa, **kk):
            cap["inside"] = True
            try:
                return fn(*aa, **kk)
            finally:
                cap["inside"] = False
        return wrapped
    row, row_b3 = _inside(o_row), _inside(o_b3row)

    def ms(pred, tgt, *, presence_cost="sigmoid"):
        mm = o_ms(pred, tgt, presence_cost=presence_cost)
        if cap["on"] and cap["inside"]:
            cap["calls"].append(mm)
            cap["pred"] = pred
        return mm
    PB.box3d_loss_row, _AS.match_slots, _B3.match_slots, _BB3.box3d_loss_row_b3 = row, ms, ms, row_b3
    rows, prev, prev_anchor, t0 = [], None, None, time.time()
    try:
        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            cap["on"], cap["calls"], cap["pred"] = step % every == 0, [], None
            L = adapter.loss([0])
            if not bool(torch.isfinite(L).all()):
                rows.append({"step": step, "non_finite": True})
                break
            L.backward()
            cap["on"] = False
            if do_clip:
                adapter.clip()
            opt.step()
            if step % every:
                continue
            cur = None
            anchor_of = None
            if b3_cfg is not None and not cap["calls"]:
                # REFUSE, DO NOT SKIP (the tac_goal_tok_head class): under B3 the row ran but no assignment was captured, so every `keep`
                # would read None and (ii) could never pass -- a silent failure of the instrument, not a verdict about the head.
                raise SystemExit(f"[gbo] one-frame {arm} step {step}: --r9-box-* is on ({b3_cfg.as_dict()}) but NO assignment was captured "
                                 f"from the box loss row: the capture wraps refcv6_perception_branch.box3d_loss_row and "
                                 f"box_b3.box3d_loss_row_b3 and the row reached neither (or reached no match_slots); refusing instead of "
                                 f"scoring (ii) on an empty capture")
            if cap["calls"]:
                m = cap["calls"][-1]
                cur = [{int(c): int(r) for r, c in zip(R.tolist(), C.tolist())} for R, C in zip(m["rows"], m["cols"])]
                anc = cap["pred"].get("anchors") if cap["pred"] is not None else None
                if anc is not None:            # HQS: which anchor CELL each target's slot sat on (informative)
                    a0 = anc.detach().float().cpu()
                    anchor_of = [{k: (round(float(a0[b, v, 0]), 3), round(float(a0[b, v, 1]), 3))
                                  for k, v in cur[b].items()} for b in range(len(cur))]
            packs, pres = adapter.evaluate()
            pk = packs[0]
            pm = 1.0 / (1.0 + np.exp(-pk["logit"][pk["matched"]].astype(np.float64)))
            sc = score_packs(packs)
            rows.append({"step": step, "loss": float(L.detach()), "keep": keep_share(prev, cur),
                         "anchor_keep": keep_share(prev_anchor, anchor_of),
                         "p_matched_median": float(np.median(pm)) if pm.size else None,
                         "p_matched_max": float(pm.max()) if pm.size else None,
                         "n_conf": sc["n_conf"], "ap2m": sc["ap2m"], "centre_p50_m": sc["centre_p50_m"],
                         "presence": pres})
            prev, prev_anchor = cur, anchor_of
            log(f"one-frame {arm} step {step}: p_matched median {rows[-1]['p_matched_median']} keep "
                f"{rows[-1]['keep']} anchor-keep {rows[-1]['anchor_keep']} conf {sc['n_conf']:.0f} "
                f"AP {sc['ap2m']:.3f} loss {rows[-1]['loss']:.3f}")
    finally:
        PB.box3d_loss_row, _AS.match_slots, _B3.match_slots, _BB3.box3d_loss_row_b3 = o_row, o_ms, o_b3, o_b3row
        adapter.items = all_items
        adapter.teardown()
    final_p = rows[-1].get("p_matched_median") if rows and rows[-1]["step"] == steps else None
    key = "anchor_keep" if anchor_is_cell else "keep"
    return {"arm": arm, "anchor_identity": "cell" if anchor_is_cell else "query",
            "frame_index": fi, "frame": {"sha12": adapter.per_frame[fi][0],
                                                     "t": int(adapter.per_frame[fi][1]),
                                                     "n_pos": int(adapter.per_frame[fi][2])},
            "rows": rows, "verdict": one_frame_verdict(rows, final_p, steps, every, key=key),
            "optimizer": public_spec(ospec), "wall_s": round(time.time() - t0, 1)}


# --------------------------------------------------------------------------------------------------------- #
# the REAL adapter: the launch box path through the trainer's own loss                                     #
# --------------------------------------------------------------------------------------------------------- #
def _load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


#: A11: the audit's loader, VENDORED into stack/ (the closure is verified on Thor's stack/taniteval/tools tree)
LOADER_MODULE = "tanitad.eval.refcv6_loader"
AUDIT_LOADER_BLOB = "4e823c7373d1c31aa6240306196fefcc23d7860e"   # the audit body (11808258) + the I3 stamped-queries patch (refcv7 restart package 2026-09-28)
VENDOR_END = "== END VENDOR PROVENANCE ==\n"
ARGV_HASH_FORM = 'sha256(json.dumps(argv, separators=(",", ":")))'


def git_blob_sha1(data: bytes) -> str:
    """``git hash-object --no-filters`` of these bytes."""
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def vendored_audit_blob(source: str) -> str:
    """The git blob of the AUDIT file a vendored copy was made from: strip the provenance block (the only addition,
    from the opening quotes to the END line) and re-hash the rest. A copy without the block is refused."""
    if not source.startswith('"""VENDORED COPY') or VENDOR_END not in source:
        raise SystemExit("[gbo] the vendored loader carries no provenance block")
    return git_blob_sha1(('"""' + source[source.index(VENDOR_END) + len(VENDOR_END):]).encode("utf-8"))


def load_vendored_loader():
    """-> (the loader module, its record). The module reads REFCV6_REPO at import: the env is set first, and a copy
    imported earlier against another repo is REFUSED. Its code must re-hash to the audit blob."""
    os.environ["REFCV6_REPO"] = str(STACK.parent)
    L = importlib.import_module(LOADER_MODULE)
    if os.path.normcase(os.path.abspath(str(L.STACK))) != os.path.normcase(os.path.abspath(str(STACK))):
        raise SystemExit(f"[gbo] the loader resolved the repo's stack to {L.STACK}, not {STACK} "
                         "(imported before REFCV6_REPO was set?)")
    raw = Path(L.__file__).read_bytes()
    blob = vendored_audit_blob(raw.decode("utf-8"))
    if blob != AUDIT_LOADER_BLOB:
        raise SystemExit(f"[gbo] the vendored loader is not the audit's: blob {blob} != {AUDIT_LOADER_BLOB}")
    return L, {"module": LOADER_MODULE, "file": str(L.__file__), "file_sha256": hashlib.sha256(raw).hexdigest(),
               "audit_blob": blob}


def load_launch_argv(path) -> tuple:
    """-> (argv, record fields). ``path`` is the CANONICAL run file (``stack/ops/runs.d/<run>.argv.json``, an OBJECT
    whose ``"argv"`` is the list) or a plain JSON list of strings; anything else is refused. The sha256 is over the
    ARGV only, as compact JSON (the launch gate's form, A11), never over a wrapping object."""
    raw = Path(path).read_bytes()
    obj = json.loads(raw.decode("utf-8"))
    shape = "list"
    if isinstance(obj, dict):
        if "argv" not in obj:
            raise SystemExit(f"[gbo] {path}: a JSON object without an 'argv' key")
        obj, shape = obj["argv"], "object['argv']"
    if not isinstance(obj, list) or not all(isinstance(x, str) for x in obj):
        raise SystemExit(f"[gbo] {path}: the argv must be a list of strings")
    argv = list(obj)
    return argv, {"launch_argv_file": str(path), "launch_argv_file_sha256": hashlib.sha256(raw).hexdigest(),
                  "launch_argv_shape": shape, "launch_argv_sha256_form": ARGV_HASH_FORM,
                  "launch_argv_sha256": hashlib.sha256(json.dumps(argv, separators=(",", ":")).encode("utf-8"))
                  .hexdigest()}


#: refcv9 B3 (open item E1-BOX-OWN-RECORD): a launch argv that carries any ``--r9-box-*`` token is the B3 head. The harness runs it under
#: the SAME inherited protocol literals (optimizer, clip, lr schedule, batch, seed, bars, frame set: ``rec["literals"]`` is not touched)
#: -- and the record carries this schema string plus the flags, which is what the launch gate's binding row matches.
#: ⛔ WHO BUILDS WHAT (corrected 2026-11-03; this comment used to say "the trainer's own ``compute_losses_v3`` already builds the B3 decoder",
#: which was WRONG -- MEASURED on Thor 18:09Z, ``r9e1_bind.sh box-b3 B3``: the replayed build ran B3 as OFF and G-DVB refused it with 5
#: mismatches). The loss DISPATCH (``_bbf.prepare`` before the forward, ``_bbf.box3d_row`` for the row) is the trainer's own inside
#: ``compute_losses_v3`` / ``compute_losses_perc_rig``; the decoder's B3 STATE (``enable_b3``, ``model._r9_box_b3``, the sqrt class weight) is
#: built only by ``_bbf.attach(model, args)``, which ``train()`` calls right after ``build_perception_branch`` (refc_v3_train.py:10092) and
#: which ``TrainerAdapter._build_model`` now calls at the same point -- the trainer's own function, never a re-implementation.
B3_SCHEMA = "tanitad.g_box_overfit_record/2-b3"
#: ⭐ C5-S8: `--r9-box-layers` (B4's decoder depth) joins the own-head set -- pinned equal to ``launch_gate.E1_BOX_OWN_FLAGS`` by a test. It is a VALUED flag
#: (``--r9-box-layers 6`` or ``--r9-box-layers=6``): every membership test below reads the flag HEAD (``_flag_head``), never a bare token.
B3_FLAGS = ("--r9-box-quality", "--r9-box-dn", "--r9-box-class-sqrt", "--r9-box-inloss-nms", "--r9-box-layers", "--r9-box-s8-horizon", "--r9-box-perframe-queries")
#: ⭐ C5-PFQ (lever 4, `--r9-box-perframe-queries`): the SEEDS come from the perspective head (`--r9-box-persp-aux`, an AUX flag this harness STRIPS and cannot train on frozen frames),
#: so the replay builds the per-frame-query head with a RANDOM, FROZEN, deterministic stand-in seed head (`_bc5.attach(m, a, seed_standin=True)`; stamped `seed_source` in `built_c5`).
#: What the overfit therefore certifies is the DECODE path (300 anchored slots, the global anchors + position embed, the LR x10 `box_anchor` group, the staged camera) under ARBITRARY
#: seeds -- NEVER the seeds' quality. The record says so (`PFQ_STAMP`); the launch gate must require seed QUALITY elsewhere (see C5-PFQ HANDOFF: G-LIVE with the real persp head + a
#: seed-recall read of the first dump), and a /1 judge for this stamp is the MM's (launch_gate.py is classification-only for this brief).
PFQ_FLAG = "--r9-box-perframe-queries"
PFQ_STAMP = "perframe_seeds_not_certified"
PFQ_STAMP_WHY = "perframe_seeds_not_certified_why"
PFQ_WHY = ("per-frame query seeds come from the perspective head, which this harness neither builds nor trains (frozen frames): the replay uses a RANDOM FROZEN stand-in head; "
           "this record certifies the decode path / global anchors / box_anchor LR group under arbitrary seeds, NOT the seeds' quality")


def _flag_head(tok) -> str | None:
    """``--flag=value`` -> ``--flag``; a plain ``--flag`` -> itself; a value token / non-flag -> None."""
    t = str(tok)
    return t.split("=", 1)[0] if t.startswith("--") else None


def b3_build_fields(stamp: dict | None, c5_stamp: dict | None = None) -> dict:
    """What the record says about the B3 model it BUILT, read off the built model (``box_b3_flag.stamp``): ``{}`` when no flag was built, so any
    other launch argv's record is untouched. (The eval pass is the trainer's own row: ``box_b3_flag.box3d_row`` reads a DN config with DN off in eval.)
    C5-S8: ``c5_stamp`` = ``box_c5_flag.stamp`` read off the built model (the decoder's BUILT depth + params); ``built_c5`` only when ``--r9-box-layers`` or ``--r9-box-s8-horizon`` was built (the latter carries the band row0 + its evidence)."""
    out = {"built": stamp} if stamp else {}
    if c5_stamp:
        out["built_c5"] = c5_stamp
    return out


#: refcv9 E1-REC3 (MM 207ebd, PINNED): the TRAINING-ONLY auxiliary heads -- B1 depth (C3), B2 perspective and B2c BEV2 (C4). This harness
#: certifies the INFERENCE box head in isolation on frozen frames. An aux head is never called at inference and its effect (shaping the trunk)
#: cannot show in a frozen-frame overfit, so it is NOT built here: the harness's build argv drops the aux flag AND its weight flag
#: (``strip_aux``), the record stamps ``aux_heads_not_certified`` (+ a one-line reason), and the launch gate's /1 judge passes such a record only
#: when that stamp EQUALS the argv's aux set (``launch_gate.box_aux_stamp_reasons``). The aux head's liveness is G-LIVE's (its loss key finite,
#: every new parameter with a gradient) and the post-run zero-gradient gate's. The flag set is pinned to ``launch_gate.E1_BOX_AUX_FLAGS`` by a test.
AUX_FLAGS = ("--r9-box-depth-aux", "--r9-box-persp-aux", "--r9-box-bev2-aux")
AUX_WEIGHT_FLAGS = {"--r9-box-depth-aux": "--w-box-depth", "--r9-box-persp-aux": "--w-box-persp", "--r9-box-bev2-aux": "--w-box-bev2"}
AUX_STAMP = "aux_heads_not_certified"
AUX_STAMP_WHY = "aux_heads_not_certified_why"
AUX_WHY = ("training-only auxiliary head(s): never called at inference and not built by this harness; this record certifies the INFERENCE "
           "box head in isolation on frozen frames -- the aux head's liveness is G-LIVE's and the post-run zero-gradient gate's")


#: refcv9 E1-REC4 (MM 207ebd, PINNED): T1, the TEMPORAL BEV WARP (``--r9-bev-warp`` + its lags + its shuffle control) changes the heads' INPUT, not their
#: structure. This harness replays ``train()``'s build on FROZEN frames: a T1-built model would hit the lift hook with no staged history (T1 refuses a
#: forward without it), and a frozen-frame overfit cannot show a temporal effect anyway. So a T1 flag in the launch argv is NOT built (the build argv drops
#: the flag and the lags' value tokens: ``strip_t1``), the record stamps ``bev_warp_not_certified`` (+ a one-line reason), and the launch gate's judges pass
#: such a record only when that stamp EQUALS the argv's T1 flag set (``launch_gate.bev_warp_stamp_reasons``). At gate 0 the certified head IS the base's
#: (tests/test_bev_warp.py); T1's liveness is G-LIVE's and the post-run zero-gradient gate's. Pinned to ``launch_gate.E1_T1_FLAGS`` by a test.
T1_FLAGS = ("--r9-bev-warp", "--r9-bev-warp-lags", "--r9-bev-warp-shuffle", "--r9-bev-warp-supervise-hist", "--r9-bev-warp-fuse-init", "--r9-bev-warp-fill-only", "--r9-hist-supervise-geom")
#: the T1 flags that carry a VALUE token (``--r9-bev-warp-lags 0.5,1.0``; T1h-INIT ``--r9-bev-warp-fuse-init identity``): ``strip_t1`` drops the value with the flag.
T1_VALUE_FLAGS = ("--r9-bev-warp-lags", "--r9-bev-warp-fuse-init")
T1_STAMP = "bev_warp_not_certified"
T1_STAMP_WHY = "bev_warp_not_certified_why"
T1_WHY = ("temporal BEV warp (T1): changes the heads' INPUT, not their structure; not built by this harness (frozen frames, no staged history) -- this "
          "record certifies the base head as built without it; T1's liveness is G-LIVE's and the post-run zero-gradient gate's")


def strip_t1(launch_argv: list) -> tuple:
    """-> (the argv without the T1 flags and the lags flag's value tokens, the T1 flags that were present, in ``T1_FLAGS`` order). A ``--flag=value`` token
    is one token. Nothing else is touched (a value token is dropped only when it follows ``--r9-bev-warp-lags`` or ``--r9-bev-warp-fuse-init``)."""
    out, i, present = [], 0, []
    while i < len(launch_argv):
        t = launch_argv[i]
        head = str(t).split("=", 1)[0] if str(t).startswith("--") else None
        if head in T1_FLAGS:
            if head not in present:
                present.append(head)
            i += 1
            if head in T1_VALUE_FLAGS and "=" not in str(t):                # flag + its value token(s)
                while i < len(launch_argv) and not str(launch_argv[i]).startswith("--"):
                    i += 1
        else:
            out.append(t)
            i += 1
    return out, [f for f in T1_FLAGS if f in present]


def strip_aux(launch_argv: list) -> tuple:
    """-> (the argv without the aux flags and their weight flag + value, the aux flags that were present, in ``AUX_FLAGS`` order)."""
    weights = set(AUX_WEIGHT_FLAGS.values())
    out, i = [], 0
    while i < len(launch_argv):
        t = launch_argv[i]
        if t in AUX_FLAGS:                                    # valueless
            i += 1
        elif t in weights:                                    # flag + its value token(s)
            i += 1
            while i < len(launch_argv) and not str(launch_argv[i]).startswith("--"):
                i += 1
        else:
            out.append(t)
            i += 1
    return out, [f for f in AUX_FLAGS if f in launch_argv]


#: refcv10 E1-REC5 (MM, PINNED): the R10 TRAINING-ONLY heads -- R10-BEV (``--r10-bev-sem``: BEV semantic head + its dose controller) and R10-WPS
#: (``--r10-wps``). Built exactly like E1-REC3's aux heads: never called at inference, ``loss_term`` is None in eval and it REFUSES a training batch without
#: R10 labels (the box harness's frozen frames carry none), so the harness does NOT build them. The build argv drops each switch and its value flags
#: (``strip_r10``), the record stamps ``r10_heads_not_certified`` (+ a one-line reason), and the launch gate's /1 judge passes such a record only when
#: that stamp EQUALS the argv's R10 switch set (``launch_gate.box_r10_stamp_reasons``). Their liveness is G-LIVE's and the post-run zero-gradient gate's.
#: ``--online-pdm-scorer`` (R10-SCR) is an INFERENCE lever and is NEVER stripped. ``--grad-share-*`` is untouched. Switch set pinned to
#: ``launch_gate.E1_R10_TRAINONLY_FLAGS`` by a test.
R10_TRAINONLY = {
    "--r10-bev-sem": ("--w-r10-bev-sem", "--r10-bev-labels", "--r10-bev-labels-md5", "--r10-bev-share-target", "--r10-bev-share-every",
                      "--r10-bev-share-group", "--r10-bev-w-bounds"),
    "--r10-wps": ("--w-r10-wps", "--r10-wps-labels", "--r10-wps-labels-md5"),
}
R10_FLAGS = tuple(R10_TRAINONLY)
#: The P4 dose controller's five flags go WITH their heads (each takes exactly one value token): a dose on a term whose head is stripped would exit in
#: ``r10_dose_wire`` ("dosed but --r10-wps is off"). A dose naming a stripped term AND a still-built one is REFUSED (the harness cannot re-scope it).
#: Pinned equal to ``launch_gate._R10D_FLAGS`` / ``_R10D_ENABLE`` by a test (no launch_gate import: closure weight).
R10_DOSE_TERMS_FLAG = "--r10-dose-terms"
R10_DOSE_FLAGS = (R10_DOSE_TERMS_FLAG, "--r10-dose-band", "--r10-dose-every", "--r10-dose-w-hi", "--r10-dose-damping")
R10_DOSE_ENABLE = {"r10_bev_sem": "--r10-bev-sem", "r10_wps": "--r10-wps"}
R10_STAMP = "r10_heads_not_certified"
R10_STAMP_WHY = "r10_heads_not_certified_why"
R10_WHY = ("training-only R10 head(s) (BEV semantic / waypoint-score): never called at inference and not built by this harness (they refuse a batch "
           "without R10 labels, which frozen frames do not carry); this record certifies the INFERENCE heads in isolation -- the R10 head's liveness "
           "is G-LIVE's and the post-run zero-gradient gate's")

#: refcv10 R10-SCR (MM, 2026-12-07): the per-term PDM scorer HEADS are built by this harness (`_build_model`: `tr._r10s.attach`, as the eval loader does); the LABELLER is not.
R10_SCR_WHY = ("the R10-SCR heads (core.decoder.r10_scr) are built exactly as train() / the eval loader build them; the PDM labeller (metric cache, token table, "
               "label workers) is NOT: frozen frames carry no token, so the scorer loss does not run here -- its liveness is G-LIVE's and the post-run "
               "zero-gradient gate's")


def strip_r10(launch_argv: list) -> tuple:
    """-> (the argv without the R10 training-only switches and their value flags + value token(s), the R10 switches present, in ``R10_FLAGS`` order).
    ``--flag=value`` is one token. When a switch is stripped and ``--r10-dose-terms`` names only stripped terms, the five dose flags go too; a dose naming
    a stripped AND a built term is refused (SystemExit). Nothing else is touched."""
    valued = {v for vs in R10_TRAINONLY.values() for v in vs}
    present = [f for f in R10_FLAGS if any(str(x).split("=", 1)[0] == f for x in launch_argv)]
    drop_dose = False
    if present:
        stripped = {t for t, sw in R10_DOSE_ENABLE.items() if sw in present}
        for k, t in enumerate(launch_argv):
            if str(t).split("=", 1)[0] == R10_DOSE_TERMS_FLAG:
                val = str(t).split("=", 1)[1] if "=" in str(t) else (str(launch_argv[k + 1]) if k + 1 < len(launch_argv) else "")
                named = {x.strip() for x in val.split(",") if x.strip()}
                if named & stripped:
                    if not named <= stripped:
                        raise SystemExit(f"[gbo] {R10_DOSE_TERMS_FLAG} {sorted(named)} mixes R10 term(s) {sorted(named & stripped)} whose head this harness "
                                         f"strips with term(s) {sorted(named - stripped)} that stay built: the harness cannot re-scope a mixed dose")
                    drop_dose = True
                break
    dose = set(R10_DOSE_FLAGS) if drop_dose else set()
    out, i = [], 0
    while i < len(launch_argv):
        t = launch_argv[i]
        head = str(t).split("=", 1)[0] if str(t).startswith("--") else None
        if head in R10_TRAINONLY:                                   # valueless switch
            i += 1
        elif head in valued or head in dose:                        # flag + its value token(s)
            i += 1
            if "=" not in str(t):
                while i < len(launch_argv) and not str(launch_argv[i]).startswith("--"):
                    i += 1
        else:
            out.append(t)
            i += 1
    return out, present


def b3_record_fields(launch_argv: list) -> dict:
    """``{}`` for a launch argv with no ``--r9-box-*`` token (the record is then byte-for-byte what it was). B3's flags -> the ``/2-b3`` schema +
    the flags; aux flags -> ``aux_heads_not_certified`` + its reason (a B3 + aux argv gets both). An unknown ``--r9-box-*`` token is REFUSED."""
    stray = [x for x in launch_argv if str(x).startswith("--r9-box-") and _flag_head(x) not in B3_FLAGS and _flag_head(x) not in AUX_FLAGS]
    if stray:
        raise SystemExit(f"[gbo] unknown --r9-box-* token(s) {stray}: not in {B3_FLAGS} (own-head levers) nor {AUX_FLAGS} (training-only aux heads)")
    out: dict = {}
    heads = {_flag_head(x) for x in launch_argv}                       # C5-S8: a valued flag (`--r9-box-layers 6` / `=6`) is read by its HEAD
    on = [f for f in B3_FLAGS if f in heads]
    if on:
        out.update({"schema": B3_SCHEMA, "b3": {"flags": on, "literals": "inherited unchanged (rec['literals']): no new free literal"}})
    aux = [f for f in AUX_FLAGS if f in launch_argv]
    if aux:
        out.update({AUX_STAMP: aux, AUX_STAMP_WHY: AUX_WHY})
    if PFQ_FLAG in heads:                                      # C5-PFQ: the seeds are a stand-in in this replay; the record says so
        out.update({PFQ_STAMP: [PFQ_FLAG], PFQ_STAMP_WHY: PFQ_WHY})
    t1 = strip_t1(launch_argv)[1]
    if t1:                                                    # E1-REC4: the temporal BEV warp is not built here; the record says so
        out.update({T1_STAMP: t1, T1_STAMP_WHY: T1_WHY})
    r10 = strip_r10(launch_argv)[1]
    if r10:                                                   # E1-REC5: the R10 training-only heads are not built here; the record says so
        out.update({R10_STAMP: r10, R10_STAMP_WHY: R10_WHY})
    return out


def harness_build_argv(launch_argv: list) -> tuple:
    """-> (the argv the harness BUILDS from, record fields): the launch argv minus ``--trunk-compile`` -- DECLARED,
    the harness runs eager (Master Mind 2026-09-27); ``trunk_compile`` in the record is what the harness RAN.
    E1-REC3: minus the training-only aux flags and their weights (``strip_aux``) -- the inference box head is what is certified; the record
    says so (``aux_flags_not_built``, only when the launch argv carries any). E1-REC4: minus T1's flags (``strip_t1``; ``bev_warp_flags_not_built``)."""
    build, aux = strip_aux([x for x in launch_argv if x != "--trunk-compile"])
    build, t1 = strip_t1(build)                              # E1-REC4: T1's flags (and the lags' value) are not built either
    build, r10 = strip_r10(build)                            # E1-REC5: the R10 training-only heads (and their value flags) are not built either
    rec = {"trunk_compile": False, "trunk_compile_in_launch_argv": "--trunk-compile" in launch_argv,
           "trunk_compile_why": ("harness: the launch argv's --trunk-compile (torch.compile of the backbone call only) is "
                                 "dropped for G-BOX-OVERFIT -- eager numerics, no compile warm-up; the binding run "
                                 "decides whether the launch path needs it (Master Mind 2026-09-27)")}
    if aux:
        rec["aux_flags_not_built"] = aux
    if t1:
        rec["bev_warp_flags_not_built"] = t1
    if r10:
        rec["r10_flags_not_built"] = r10
    return build, rec


#: refcv9 E1-REUSE (MM 207ebd, PINNED): the GPU-FREE IDENTITY of this harness invocation (`--identity-only OUT.json`: the harness's OWN argv
#: parsing + `harness_build_argv` strip + data-root resolution, then exit BEFORE any model, data or GPU). Two launch argvs with the SAME `identity_sha256`
#: (under the same harness arguments) make this harness compute the SAME thing -- the record of one is the record of the other, which is what lets an arm
#: take a REUSE binding (`tanitad.overfit_reuse/1`, launch_gate.py) in place of a 2,294 s Thor run. Only the launch-argv REFERENCES differ between arms
#: and are NOT hashed: the `--launch-argv` file, the record location `--out`, the audit-dir LOCATION (its prereg / frame-set / addendum CONTENT md5s are
#: hashed instead), the `--candidate` label (it names the argv sha), and the per-arm stamps (`aux_heads_not_certified`, `bev_warp_not_certified`, which are
#: reported next to the hash, never in it). The launch argv's own `--out` (the trainer's run directory) is dropped from the hash because the build path
#: never reads it: `args.out` is read once in `refc_v3_train.train()`, which this harness never calls (tests/test_launch_gate_e1rig_reuse.py pins that).
IDENTITY_SCHEMA = "tanitad.overfit_identity/1"
IDENTITY_KEYS = ("schema", "tool", "effective_build_argv", "build_facts", "data_roots", "other_args", "audit_inputs")
IDENTITY_ARGV_EXCLUDE = ("--out",)


def _drop_argv_flags(argv: list, flags: tuple) -> tuple:
    """-> (argv without each `flag value...` / `flag=value` group, {flag: [values]} of what was dropped)."""
    out, dropped, i = [], {}, 0
    while i < len(argv):
        t = str(argv[i])
        head = t.split("=", 1)[0] if t.startswith("--") else None
        if head in flags:
            vals = [t.split("=", 1)[1]] if "=" in t else []
            i += 1
            if "=" not in t:
                while i < len(argv) and not str(argv[i]).startswith("--"):
                    vals.append(argv[i])
                    i += 1
            dropped[head] = vals
        else:
            out.append(argv[i])
            i += 1
    return out, dropped


def _path_like(v) -> bool:
    v = str(v)
    return v.startswith("/") or (len(v) > 2 and v[1] == ":" and v[2] in "/\\")


def identity_sha256(core: dict) -> str:
    """sha256 of the canonical JSON of the IDENTITY_KEYS (ONE formula with launch_gate.overfit_identity_sha256; a test pins the two)."""
    return hashlib.sha256(json.dumps({k: core[k] for k in IDENTITY_KEYS}, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode("utf-8")).hexdigest()


def identity_block(launch_argv: list, harness: dict) -> dict:
    """The identity of (this harness's non-argv inputs `harness` = {other_args, audit_inputs, roots}) x (the launch argv). Pure: no file, no GPU.
    Refuses (SystemExit, as the real run does) an argv with an unknown `--r9-box-*` token."""
    b3_record_fields(launch_argv)
    build, tc = harness_build_argv(launch_argv)
    ib, dropped = _drop_argv_flags(build, IDENTITY_ARGV_EXCLUDE)
    roots = {}
    for f, v in _flag_groups(ib):
        if v and all(_path_like(x) for x in v):
            roots[f] = list(v)
    roots.update(harness.get("roots") or {})
    core = {"schema": IDENTITY_SCHEMA, "tool": "g_box_overfit.py", "effective_build_argv": ib, "build_facts": {},
            "data_roots": roots, "other_args": dict(harness["other_args"]), "audit_inputs": dict(harness["audit_inputs"])}
    return dict(core, identity_sha256=identity_sha256(core),
                launch_argv_sha256=hashlib.sha256(json.dumps(launch_argv, separators=(",", ":")).encode("utf-8")).hexdigest(),
                effective_build_argv_exact=build, excluded_from_identity=dropped,
                stamps=dict({AUX_STAMP: list(tc.get("aux_flags_not_built", [])), T1_STAMP: list(tc.get("bev_warp_flags_not_built", []))},
                            **({R10_STAMP: list(tc["r10_flags_not_built"])} if tc.get("r10_flags_not_built") else {})),
                harness=harness)


def _flag_groups(argv: list) -> list:
    out = []
    for t in argv:
        t = str(t)
        if t.startswith("--"):
            f, _, v = t.partition("=")
            out.append((f, [v] if "=" in t else []))
        elif out:
            out[-1][1].append(t)
    return out


def identity_harness_part(a, audit_inputs: dict) -> dict:
    """The harness arguments that are NOT the launch argv: the ones that change what it computes (the audit-dir LOCATION, `--out` and the `--candidate`
    label are references, not inputs: see IDENTITY_SCHEMA)."""
    return {"other_args": {"arms": a.arms, "steps": int(a.steps), "device": a.device, "binding": bool(a.binding), "commit": a.commit,
                           "check_build": bool(a.check_build), "frameset_profile": a.frameset_profile, "one_frame": bool(a.one_frame)},
            "audit_inputs": dict(audit_inputs), "roots": {}}


def rig_eval_dataset(L, cfg, args, config: dict, *, dataset_cls=None):
    """refcv9 E1 rig (``--r9-perc-rig``): the TRAIN dataset the RIG reads -> (dataset, episodes, record).

    ``L.build_eval_dataset`` (the VENDORED audit loader, pinned by ``AUDIT_LOADER_BLOB`` and left untouched) REFUSES an
    argv with no ``--eval-labels`` ("the run's argv has no --eval-labels"), and the rig argv carries no ``--v7-labels``
    by design: ``train()`` builds the rig's dataset with no tactical / nav / speed label and calls ``enable_clip_clock``
    only under ``--v7-labels``. This is that loader's body MINUS its label block (v7 labels, label clock, nav,
    max-speed, tactical-goal targets), taken line for line, plus ``train()``'s ``ds.newest_row_only`` (refcv9 S1: the
    rig's loader ships the ONE row it reads). The agent join, the 0.5 m map store and the 3-D join are the loader's.
    The caller is OFF-path-safe: only ``TrainerAdapter._build_items`` under ``args.r9_perc_rig`` reaches it."""
    if dataset_cls is not None:
        raise SystemExit("[gbo] the rig dataset build takes no dataset_cls (--window-starts is a planner-rig lever)")
    if bool(getattr(args, "graft_lan", False) or getattr(args, "goal_str", None)):
        raise SystemExit("[gbo] --graft-lan / --goal-str build a planner-side dataset the rig does not read")
    from tanitad.data.v2_dataset import build_v2_providers
    tr = L.trainer()
    rec: dict = {"rig": True}
    kw = dict(window=cfg.core.window, max_horizon=20, channels=cfg.core.encoder.in_channels)
    e_eps = build_v2_providers([args.eval_cache], lru_size=args.v2_lru)
    e_ds = tr.V3Dataset(e_eps, **kw)
    u8 = bool(getattr(args, "u8_batches", False))
    e_ds.u8_frames = u8
    e_ds.newest_row_only = u8                      # train(): bool(_r9rig_on and u8)
    rec["labels"] = None
    rec["label_clock"] = ("NOT ATTACHED: the rig reads no v7 label (train() calls enable_clip_clock only under "
                          "--v7-labels); the box labels come from the agent join")
    if getattr(args, "agent_join", None):
        from train_p8_occupancy import JoinFileReader as _JFR
        pad = int(((config.get("agent_join_stats") or {}).get("train") or {}).get("agent_pad", 0))
        if pad <= 0:
            raise SystemExit("[gbo] config carries no train agent_pad")
        t_j = time.time()
        _e_rd = _JFR(args.agent_join, episode_ids={int(e.episode_id) for e in e_eps},
                     with_rates=not bool(getattr(args, "agent_join_no_rates", False)),
                     with_track_ids=bool(getattr(args, "join3d", None)))
        rec["agent_join"] = e_ds.enable_agent_join(
            _e_rd, pad=pad, allow_legacy_ids=bool(getattr(args, "agent_join_allow_legacy_ids", False)))
        rec["agent_join"]["pad_source"] = "config.json agent_join_stats.train.agent_pad"
        rec["agent_join"]["load_s"] = round(time.time() - t_j, 1)
    if getattr(args, "map_gt_root", None) or getattr(args, "join3d", None):
        _e_clip, _e_ns = tr._clip_table_for_caches([args.eval_cache])
        if getattr(args, "map_gt_root", None):
            rec["map_gt"] = e_ds.enable_map_gt(
                tr._perception_targets.MapGTStore(Path(args.map_gt_root),
                                                  max_open=int(getattr(args, "map_lru", 4) or 4)),
                _e_clip, _e_ns, min_coverage=getattr(args, "map_min_coverage", None))
        if getattr(args, "join3d", None) and e_ds.agent_join is not None:
            if e_ds.map_clip_of_ep is None:
                e_ds.map_clip_of_ep, e_ds.map_n_stack = _e_clip, _e_ns
            t_j = time.time()
            rec["join3d"] = e_ds.enable_join3d(tr.require_join3d(
                tr._agent_cuboid.open_join3d(args.join3d, clips=set(_e_clip.values())),
                args.join3d, len(set(_e_clip.values())), split="eval"))
            rec["join3d"]["load_s"] = round(time.time() - t_j, 1)
    rec["n_episodes"] = len(e_eps)
    rec["n_windows"] = len(e_ds)
    return e_ds, e_eps, rec


class TrainerAdapter:
    """The refcv7 LAUNCH box path: the model the launch argv builds (seed 0, fresh -- ImageNet trunk init, no
    checkpoint), the 16 TRAIN windows through the trainer's dataset (the audit loader's recipe with the TRAIN
    override, as ``bha_dump --set train``) with the VIS-1 sidecar joined, and the trainer's OWN ``box3d`` loss term.

    ⛔ The model build replays ``refc_v3_train.train()``'s build lines (as the audit loader does) PLUS the A9 box
    refinement, and is then checked by ``declared_vs_built.check`` against the launch argv: a replay that drifted
    from the launch would be NAMED, not trained."""

    def __init__(self, tr, loader, launch_argv: list, frameset: dict, device: str, pad: int = 400):
        self.tr, self.L, self.device = tr, loader, device
        self.argv = list(launch_argv)
        self.args = tr.build_parser().parse_args(self.argv)
        if not getattr(self.args, "slot_vis1", False) or not getattr(self.args, "vis1_sidecar", None):
            raise SystemExit("[gbo] the launch argv carries no --slot-vis1 / --vis1-sidecar: the prereg scores "
                             "VIS-1 positives and cannot run without the sidecar")
        self.config = {"argv": self.argv, "agent_join_stats": {"train": {"agent_pad": int(pad)}}}
        self.frameset = frameset
        self._hooks = []
        self._patched = []
        self.items, self.per_frame = self._build_items()

    # -- data -------------------------------------------------------------------------------------------- #
    def _build_items(self):
        tr, L = self.tr, self.L
        from tanitad.data import vis1 as V
        from tanitad.data import v2_dataset as v2d
        a = copy.copy(self.args)
        a.eval_cache = a.v2_cache[0] if isinstance(a.v2_cache, (list, tuple)) else a.v2_cache
        a.eval_labels = a.v7_labels
        a.speed_max_sidecar_v6_eval = getattr(a, "speed_max_sidecar_v6", None)
        man = v2d.load_or_build_manifest(a.eval_cache, verbose=False)
        by12 = {hashlib.sha256(str(c).encode()).hexdigest()[:12]: str(c) for c in man["clip_id"]}
        want = [(f["sha12"], int(f["t"])) for f in self.frameset["frames"]]
        miss = [s for s, _ in want if s not in by12]
        if miss:
            raise SystemExit(f"[gbo] {len(miss)} frame-set clips are not in the TRAIN cache: {miss[:4]}")
        keep = {by12[s] for s, _ in want}
        _orig = v2d.build_v2_providers

        def clip_of(ep):
            fp = ep.frames
            return Path(fp._cache.files[fp._clip]).name.split(".")[0]

        def _only(*aa, **kk):
            eps = _orig(*aa, **kk)
            ks = [e for e in eps if clip_of(e) in keep]
            if len(ks) != len(keep):
                raise SystemExit(f"[gbo] provider filter kept {len(ks)} of {len(keep)}")
            return ks
        v2d.build_v2_providers = _only
        try:
            cfg = tr._pin_trainer_cfg(tr.v3.refc_v3_sized_config(a.size, hier=a.arm == "hier"), a)
            # ⭐ A13 / refcv7 A6: under --map-hires on, train() attaches ONLY the 10 cm fine store (no 0.5 m
            # MapGTStore: a /3 file past the old window has no /2 twin). The vendored (refcv6-era) loader would
            # attach the 0.5 m store for any --map-gt-root, so it is handed a copy WITHOUT it, and the fine store is
            # attached below exactly as train() attaches it.
            hires = bool(getattr(tr, "_map_hires_on", lambda _a: False)(a))
            a_loader = copy.copy(a)
            if hires:
                a_loader.map_gt_root = None
            # ⛔ OPTION B (MEASURED 2026-10-22 on Thor, NT launch argv): the vendored loader attaches the set-speed
            # channel through ``enable_max_speed_v6``, which REFUSES an all-UNKNOWN sidecar ("NOT ONE of the
            # sidecar's 99400 rows carries a valid ceiling") -- and ``--r8-speed-unknown-always`` DECLARES exactly
            # that sidecar. ``train()`` attaches it through ``enable_r8_speed_label(..., all_unknown=True)``
            # (refc_v3_train.py, "H-NT-DECIDE-1"), so under that flag the loader's attach is skipped and the
            # trainer's is replayed below. Every other argv (refcv8) takes the loader's path, unchanged.
            spd_all_unknown = bool(getattr(a, "r8_speed_unknown_always", False))
            if spd_all_unknown:
                a_loader.max_speed_input_v6 = False
            # ⛔ OPTION B (MEASURED 2026-10-22, same run): ``--window-starts first`` keeps ONE window per
            # token-episode (t = 0) and ``train()`` applies it RIGHT AFTER the dataset is constructed, BEFORE any
            # ``enable_*`` join walks ``ds.index`` (``restrict_window_starts``). The loader does not, so its dataset
            # held 40 windows per NT token-episode and the v9 join refused the first t >= 1 window ("frame k=10
            # outside clip"). The trainer's own filter runs at the same point here, through the loader's
            # ``dataset_cls`` hook; an argv without the flag (refcv8) passes no class and is unchanged. The class
            # derives from the LOADER's trainer module (``refc_v3_train_for_arm``, a second module object of the same
            # file): the loader refuses a ``dataset_cls`` that does not subclass ITS ``V3Dataset``.
            ws = getattr(a, "window_starts", "all")
            ds_kw = {}
            if ws not in (None, "all"):
                _ltr = L.trainer()
                _base = (_ltr.lan_dataset_class(_ltr.V3Dataset) if bool(getattr(a, "graft_lan", False)
                                                                          or getattr(a, "goal_str", None))
                         else _ltr.V3Dataset)

                class _LaunchWindows(_base):
                    def __init__(self, *aa, **kk):
                        super().__init__(*aa, **kk)
                        self.window_starts_stats = _ltr.restrict_window_starts(self, ws)
                ds_kw["dataset_cls"] = _LaunchWindows
            if bool(getattr(a, "r9_perc_rig", False)):       # refcv9 E1 rig; OFF: the line below, unchanged
                e_ds, e_eps, self.dataset_record = rig_eval_dataset(L, cfg, a_loader, self.config, **ds_kw)
            else:
                e_ds, e_eps, self.dataset_record = L.build_eval_dataset(None, cfg, a_loader, self.config,
                                                                        with_perception_targets=True, **ds_kw)
            if ds_kw:
                self.dataset_record["window_starts"] = e_ds.window_starts_stats
            if spd_all_unknown and getattr(a, "max_speed_input_v6", False):
                if getattr(a, "r8_speed_input", None) != tr.r8train.R8_SPEED_LABEL:
                    raise SystemExit("[gbo] --r8-speed-unknown-always without --r8-speed-input label: train() "
                                     "would not attach the all-unknown sidecar either")
                from tanitad.data import v7_labels as _v7l
                _lab, _man = _v7l.load_v7_labels(a.eval_labels, allow_oracle_nav=True)
                del _lab
                self.dataset_record["r8_speed_label"] = e_ds.enable_r8_speed_label(
                    str(a.speed_max_sidecar_v6), _man, all_unknown=True)
            if hires:
                _e_clip, _e_ns = tr._clip_table_for_caches([a.eval_cache])
                self.dataset_record["map_hires"] = e_ds.enable_map_hires(
                    tr._sem_fine.FineMapGTStore(Path(a.map_gt_root), max_open=int(getattr(a, "map_lru", 4) or 4),
                                                extent=tr._mhr.declared_extent(a)),
                    _e_clip, _e_ns, min_coverage=getattr(a, "map_min_coverage", None))
        finally:
            v2d.build_v2_providers = _orig
        # ⛔ refcv8 (MEASURED 2026-10-14, the first refcv8 binding run on Thor): the launch argv builds the v9
        # constraint heads (--w-r8-v9-cons > 0) and a refcv8 decoder that reads the v9 inputs, but this loader never
        # attached the v9 release, so the refcv8 guard refused the first batch ("the batch carries no r8_v9_*
        # targets") and the harness exited 1 before any step. Attach it EXACTLY as train() does (refc_v3_train.py,
        # "refcv8 WP-B: the v9 release"): the same join, the same nav-from-v9 / targets / cons switches. NOT replayed:
        # train()'s v9 re-derivation of the tactical GOAL pos_weight on the model -- this harness judges the box head.
        if getattr(a, "r8_v9_labels", None):
            _j8 = tr.r8train.load_v9_join(a.r8_v9_labels, expect_md5=a.r8_v9_md5, rc_variant=a.r8_rc_variant,
                                          lat_variant=a.r8_v9_lat_variant)
            e_ds.r8_nav_from_v9 = bool(getattr(a, "r8_nav_from_v9", False))
            _c8 = e_ds.enable_r8_v9(_j8, targets=bool(getattr(a, "refcv8", False)))
            e_ds.r8_v9_cons = float(getattr(a, "w_r8_v9_cons", 0.0) or 0.0) > 0.0
            self.dataset_record["r8_v9"] = {"split": _j8.manifest.get("split"), "md5": _j8.manifest.get("md5"),
                                            "n_joined": _c8.get("n_joined"), "n_clips": _c8.get("n_clips"),
                                            "targets": bool(e_ds.r8_v9_targets), "cons": bool(e_ds.r8_v9_cons),
                                            "nav_from_v9": bool(e_ds.r8_nav_from_v9)}
        # ⭐ refcv10 S3 L8-C (MM 4a3d05, 2026-12-15): train() joins the strategic labels onto the dataset (refc_v3_train.py:11576, `_r10str.attach_dataset`); the strategic loss
        # REFUSES a training batch without them (refcv10_str.loss_term), so the replay joins them the same way. OFF (no --r10-strategic-tac): nothing.
        if getattr(getattr(tr, "_r10str", None), "is_on", lambda _a: False)(a):     # a stand-in trainer without the module (tests) joins nothing, as the
            # `_map_hires_on` line above; the real trainer always has it, and a missing join is LOUD (the strategic loss refuses the batch)
            self.dataset_record["r10_str"] = tr._r10str.attach_dataset(e_ds, a, tr._clip_table_for_caches(a.v2_cache)[0])
        sc = V.VIS1Sidecar(a.vis1_sidecar)
        self.sidecar_stamp = sc.stamp()
        self.vis1_stats = e_ds.enable_vis1(sc, split="train")
        pos_of = {}
        for i, (e_i, t) in enumerate(e_ds.index):
            eid = int(e_eps[e_i].episode_id)
            pos_of[(e_ds._vis1_sha12[eid], int(t))] = i
        items, per_frame = [], []
        for s12, t in want:
            if (s12, t) not in pos_of:
                raise SystemExit(f"[gbo] frame ({s12}, t={t}) is not a window of the TRAIN dataset")
            it = e_ds[pos_of[(s12, t)]]
            items.append(it)
            b = torch.utils.data.default_collate([it])
            tgt = {"box": b["agent_box"], "valid": b["agent_valid"]}
            sp = V.vis1_split(tgt, n_full=b["agent_vis_full"], n_vis=b["agent_vis_px"],
                              vis_known=b["agent_vis_known"])
            per_frame.append((s12, t, int(sp["pos"]["valid"].sum()), int(sp["ignore"].sum())))
        return items, per_frame

    def _batch(self, idx):
        return torch.utils.data.default_collate([self.items[i] for i in idx])

    # -- model -------------------------------------------------------------------------------------------- #
    def _build_model(self):
        tr, a, dev = self.tr, self.args, self.device
        from tanitad.refs import refc
        from tanitad.refs import refc_v3 as v3
        tr._check_nav_from_v7_args(a)
        tr._check_max_speed_args(a)
        tr._check_goal_point_args(a)
        tr.check_effective_weights(a)
        art = tr._read_anchor_artifact(a)
        cfg = tr._pin_trainer_cfg(v3.refc_v3_smoke_config(a.arm == "hier") if a.smoke else
                                  v3.refc_v3_sized_config(a.size, hier=a.arm == "hier"), a)
        tr._check_anchor_artifact_against_cfg(art, cfg, a)
        if a.graft_lan or a.goal_str:
            cfg.core.lan = refc.LanConfig(k=len(a.lan_arclengths))
        # refcv9 C7 / E1 rig (``--r9-perc-rig``): train() pins the args, then builds ``RefCV3Model(cfg, perc_rig=True)`` (no
        # planner / tactical module). The replay does exactly that; OFF (the flag absent) is the original single line.
        rig_on = bool(getattr(a, "r9_perc_rig", False))
        if rig_on:
            tr._r9rig_mod.pin_args(a)
        m = (v3.RefCV3Model(cfg, perc_rig=True) if rig_on else v3.RefCV3Model(cfg)).to(dev)
        m._w_agent = float(getattr(a, "w_agent", tr.AGENT_WEIGHT_DEFAULT))
        m._w_bev_aux = float(getattr(a, "w_bev_aux", 0.0))
        m._bev_shuffle = bool(getattr(a, "bev_aux_shuffle", False))
        m._cls_class_weight, m._cls_class_weight_stamp = None, None
        if str(getattr(a, "agent_cls_weight", "off")) != "off":
            _n, _line = tr.CLS_WEIGHT_CHOICES[str(a.agent_cls_weight)]
            _line, _pop, _src = tr._cls_weight_expectation(a, _line)
            _cw, _cws = tr._agent_slots.load_cls_class_weight(_n, expect_corpus_line=_line, target_population=_pop)
            m._cls_class_weight, m._cls_class_weight_stamp = _cw.to(dev), _cws
        m._w_map = float(getattr(a, "w_map", 0.0) or 0.0)
        m._w_box3d = float(getattr(a, "w_box3d", 0.0) or 0.0)
        m._map_lift_valid_mask = bool(getattr(a, "map_lift_valid_mask", True))
        m._box3d_visible_filter = bool(getattr(a, "box3d_visible_filter", True))
        m._vis1 = bool(getattr(a, "slot_vis1", False))
        m._perception, m._lift_bank = None, None
        if m._w_box3d <= 0.0:
            raise SystemExit("[gbo] the launch argv builds no box head (--w-box3d 0)")
        _perc = tr._perc
        # ---- refcv7 NEW-2 + A6/A7: the 10 cm branch, replayed from train() (BUILT FIRST: under A6 the perception
        # branch's pool reads its 0.25 m encoder); off => nothing, exactly as train() ------------------------- #
        m._w_map_hires, m._map_hires, m._lift_bank_hires = 0.0, None, None
        m._map_hires_class_weight = m._map_hires_class_weight_stamp = None
        if bool(getattr(tr, "_map_hires_on", lambda _a: False)(a)):
            _mhr = tr._mhr
            _hext = _mhr.declared_extent(a)
            m.core.encoder.enable_s8_tap()
            _hcw, _hcws = _mhr.load_class_weights(a.map_hires_class_weights, extent=_hext)
            _hcfg = _mhr.MapHiresConfig(
                w_map_hires=float(a.w_map_hires), x_max_m=float(_hext.x_max_m), y_half_m=float(_hext.y_half_m),
                grad_ckpt=bool(_mhr.declared_grad_ckpt(a)),
                # NEW-2 R2/R3 (A12/A15), exactly as train() declares them (refc_v3_train.py:8023-8024): without
                # them the replay under the A18 launch argv is not the launch model, and G-DVB refuses it
                near_lift_x_m=float(_mhr.declared_near_lift_m(a)),
                near_refine_blocks=int(_mhr.declared_near_refine_blocks(a)),
                class_weights_sha256=str(_hcws["sha256"]),
                own_enc_lift64=bool(tr._moe64.is_on(a)),     # E1-M3N20L64: default False builds nothing new (its own line: the 3-line fix block stays verbatim)
                fpn=bool(getattr(a, "r9_map_fpn", False)), pv_aux=bool(getattr(a, "r9_map_pv_aux", False)),     # refcv9 F1: default False builds nothing new
                decision_rule=str(getattr(a, "map_hires_decision_rule", _mhr.DECISION_RULES[0])),
                # refcv9 C1 / C2 (BRIEF_BOX_HARNESS_BANDED; MEASURED on Thor 2026-11-03 17:21Z, r9e1_bind.sh box M1): train() declares
                # the banded head and the map's own encoder through the FLAG MODULES' own `is_on` (refc_v3_train.py:9997-9998). The
                # replay never passed them, so an `--r9-map-banded` argv built the 8-way branch and G-DVB refused it (2 mismatches).
                # Both default False = the refcv8 branch (no new module, parameter or key): an argv without the flags is bit-identical.
                banded=bool(tr._mbf.is_on(a)), own_enc=bool(tr._moe.is_on(a)),
                # E1-NEAR20: the replay builds the launch model's near band (`--r9-map-banded-near-m`; unset = 10 m, the tip's), else an M1N20
                # argv would replay a 10 m head under a 20 m near lift and G-DVB (or the MapHiresConfig itself) would refuse it
                banded_near_m=float(tr._mbf.near_m(a)))
            m._map_hires = _mhr.build_map_hires_branch(m, _hcfg).to(dev)
            m._w_map_hires = float(a.w_map_hires)
            tr._mgs.attach(m, a)                  # train(): --map-hires-trunk-grad-scale (1.0: nothing set)
            tr._fam1.attach_weight(m, a)          # train(): FAM-1 FL2's weight / ref path (parameter-free; OFF: no attribute); the anchor itself is train()-only
            if tr._mbf.is_on(a):                  # train() (refc_v3_train.py:10001-10002): the attribute the LOSS reads; absent when off
                setattr(m, tr._mbf.MODEL_ATTR, True)
            m._map_hires_class_weight, m._map_hires_class_weight_stamp = _hcw.to(dev), _hcws
            _hpe, _htable = tr._read_rig_extrinsics(str(getattr(a, "agent_rig_extrinsics", "")))
            if _htable is None:
                raise SystemExit("[gbo] --map-hires on needs a PER-CLIP extrinsics table (as train() refuses)")
            m._lift_bank_hires = _mhr.HiresLiftGeometryBank(
                _htable, frame=_perc.frame_for_model(m), cfg=_hcfg,
                equalize_bottom_rows=int(getattr(a, "equalize_bottom_rows", 0) or 0))
        _bev_src = str(getattr(a, "bev_source", None) or _perc.BEV_SOURCES[0]) \
            if hasattr(_perc, "BEV_SOURCES") else None
        if _bev_src is None:
            _pcfg = _perc.PerceptionBranchConfig(w_map=m._w_map, w_box3d=m._w_box3d)
        else:
            _pcfg = _perc.PerceptionBranchConfig(
                w_map=m._w_map, w_box3d=m._w_box3d, bev_source=_bev_src,
                planner_crop_m=tuple(float(v) for v in (getattr(a, "bev_planner_crop_m", None)
                                                        or tr._mhr.PLANNER_CROP_DEFAULT)))
        _kw = dict(tr._slot_refine_kwargs(a))
        _fields = {f.name for f in dataclasses.fields(_pcfg)}
        if "dn_groups" in _fields:                          # +R6 (A10.1), when that patch is in
            _kw["dn_groups"] = int(getattr(a, "slot_dn_groups", 0) or 0)
        if "query_select" in _fields:                       # A14 (HQS), when that patch is in
            _kw["query_select"] = str(getattr(a, "slot_query_select", "learned") or "learned")
        _pcfg = dataclasses.replace(_pcfg, **_kw)
        m._dn_gen = torch.Generator().manual_seed(int(getattr(a, "seed", 0)) + 7919)
        m._perception = _perc.build_perception_branch(m, _pcfg).to(dev)
        # refcv9 B3 (BRIEF_BOX_B3; MEASURED on Thor 2026-11-03 18:09Z, r9e1_bind.sh box-b3 B3): train() builds the B3 decoder state with the
        # trainer's OWN `_bbf.attach(model, args)` at this very point (refc_v3_train.py:10092, right after the perception branch is built and
        # before the lift bank). The replay never called it, so a B3 argv built the plain decoder: no `model._r9_box_b3`, no DN parameters, no sqrt
        # class weight -- G-DVB refused the replay (5 mismatches) and `_bbf.prepare` / `_bbf.box3d_row` would have run B3 as OFF. OFF (no
        # `--r9-box-*` own-head flag): `attach` touches nothing, so every other argv builds exactly what it built before.
        tr._bbf.attach(m, a)
        # ⭐ refcv9 C8 / E2 (MM 4a3d05; MEASURED on Thor 2026-11-07 ~19:00Z, `r9e1_bind.sh --argv-prefix r9e2 box K2`, 165 s in): train() builds the planner wires
        # with the trainer's OWN `_pwf.attach(model, args)` (refc_v3_train.py:10145, right after `_bbf.attach` and before `_bda` / `_p3f` / `_bc5`): W-BOX
        # (`--r9-plan-box-tokens`) -> `model.core.box_tok_r9` + a zero-init `box_gate` per consuming layer, W-MAP-2 (`--r9-plan-map-channels`) -> `pool.map_chan_proj`.
        # The E1 replay never called it (its old comment said "no C8 flags in the rig": true for E1, false for the E2 full model), so a K2 argv built NO box tokens
        # and G-DVB refused its own replay: `r9_plan_box_tokens: declared True but BUILT False (read from model.core.box_tok_r9) -- argv and the build disagree`.
        # OFF (neither C8 flag named): `attach` returns before it draws or touches anything -- no parameter, no RNG draw, no `.to()` -- so C0 / K0 build exactly
        # what they built before (pinned: tests/test_g_box_overfit_plan_wires_build.py).
        tr._pwf.attach(m, a)
        # ⭐ C5-S8 (BRIEF_C5_S8): `--r9-box-layers N` (B4's decoder depth) is attached by the trainer's OWN `_bc5.attach(model, args)` (refc_v3_train.py:10150, right
        # after `_bbf.attach` / `_pwf.attach` / `_bda.attach` / `_p3f.attach` and before the optimizer and any warm start). The replay builds the SAME depth the trainer
        # does, or G-DVB refuses it (`r9_box_layers: declared 6 but BUILT 3`, the B3 defect again). `_bda` / `_p3f` are NOT replayed on purpose (they are the training-only
        # aux heads, which `strip_aux` removes from the build argv); `_pwf` IS (above). OFF (`--r9-box-layers` unnamed): `attach` touches nothing.
        # ⭐ C5-S8B (lever 3, `--r9-box-s8-horizon`): the s8 band's row is read off the rig camera bank, so the replay builds `m._rig_camera` BEFORE `_bc5.attach`
        # exactly as train() does (refc_v3_train.py, the `_bc5.s8_named(args)` line right before `_bc5.attach(model, args)`); without it `attach` refuses loudly
        # ("needs the rig camera") instead of silently building a memory without the band. OFF: nothing. (`_build_rig_camera` is called again at the end of this build, as before.)
        if tr._bc5.s8_named(a):
            m._rig_camera, _ = tr._build_rig_camera(cfg, a)
        m._pfq_seed_standin = True                # C5-PFQ: --r9-box-persp-aux is stripped from the replay argv, so `_bc5.attach` builds the per-frame seeds' RANDOM FROZEN stand-in head (OFF: nothing)
        tr._bc5.attach(m, a)
        if m._w_map > 0.0:
            _pe, _ptable = tr._read_rig_extrinsics(str(getattr(a, "agent_rig_extrinsics", "")))
            m._lift_bank = _perc.LiftGeometryBank(_ptable, frame=_perc.frame_for_model(m), stride=int(_pcfg.stride),
                                                  equalize_bottom_rows=int(getattr(a, "equalize_bottom_rows", 0) or 0))
        m._w_tac_goal = float(getattr(a, "w_tac_goal", 0.0) or 0.0)
        m._tac_goal_pos_weight = m._tac_goal_class_mask = None
        m._w_tac_v6 = float(getattr(a, "w_tac_v6", 0.0) or 0.0)
        m._w_r7_wta = float(getattr(a, "w_r7_wta", 0.0) or 0.0)
        m._w_r7_scorer = float(getattr(a, "w_r7_scorer", 0.0) or 0.0)
        m._r7_n_perturb = int(getattr(a, "r7_n_perturb", 0) or 0)
        m._r7_nav_tau_rad = float(getattr(a, "r7_nav_tau_rad", 0.0) or 0.0)
        m._r7_calls = 0
        m._w_u0 = float(getattr(a, "w_u0", tr.U0_WEIGHT_DEFAULT))
        m._w_goal_point = float(getattr(a, "goal_point_w", tr.GOAL_POINT_WEIGHT_DEFAULT))
        m._rig_camera, _cam = tr._build_rig_camera(cfg, a)
        if a.anchors:
            m.core.decoder.load_anchors(art.anchors.to(dev), None if art.controls is None else art.controls.to(dev))
        tr._apply_withheld_bank(m, a, [], dev)
        # ⭐ K2DC (PREREG_K2DC; MEASURED on Thor 2026-11-13 03:50Z, queue 21 `box_K2DC` at fd225446310b, 157 s in): train() builds the map-dose share
        # controller with the trainer's OWN `_mdc.controller_for(args)` BEFORE its G-DVB (refc_v3_train.py:11198, `model._map_dose_ctl`); the replay never did,
        # so G-DVB refused the K2DC argv: `--map-hires-share-target: declared 0.1 but BUILT None (read from model._map_dose_ctl)`. The controller is a plain
        # object (no parameter, no buffer, no RNG draw); the harness never calls its three hops, so the replay trains at the argv's INITIAL --w-map-hires,
        # as train()'s steps before the first firing do. OFF (--map-hires-share-target unset): `controller_for` returns None and nothing is attached.
        _dose = tr._mdc.controller_for(a)
        if _dose is not None:
            m._map_dose_ctl = _dose
        # ⭐ R10-SCR (MM decision; MEASURED on Thor 2026-12-07 22:10Z, bind of nt-r10scr-s0 at 4e09d62d): train() attaches the per-term PDM heads with the
        # trainer's OWN `_r10s.attach(model, args)` BEFORE its G-DVB (refc_v3_train.py:11419); the replay never did, so G-DVB refused the argv: `--online-pdm-scorer:
        # declared True but BUILT False (read from core.decoder.r10_scr is not None)`, `--r10-scorer-hidden ... AttributeError: 'AnchoredDiffusionDecoder' object
        # has no attribute 'r10_scr'`, `--w-r10-scorer: declared 1.0 but BUILT 0.0 (model._w_r10)`, `--r10-label-backend` / `--r10-label-workers` BUILT None. The
        # heads are an INFERENCE lever (never stripped) and are built here exactly as the eval loader builds them (refcv7_loader.py:543-548): `attach` draws from a
        # DEDICATED RNG stream and restores the global state (refcv10_scorer.py:146-151), so no other init moves. The LABELLER (`_r10_setup`, a trainer object) is NOT
        # built: frozen frames carry no token / metric cache, and the scorer loss runs only when `model._r10_labeller` exists (refc_v3_train.py:7324). The build is
        # flagged `_r10_eval_build` so G-DVB's labeller-side rows (weight / backend / workers) are skipped; the heads' own rows are still read off the built module.
        # OFF (--online-pdm-scorer unset): `attach` returns the disabled cfg and nothing is built or flagged.
        self.r10_scorer_stamp = None
        _r10_cfg = tr._r10s.attach(m, a)
        if _r10_cfg.enabled:
            m._r10_eval_build = True
            self.r10_scorer_stamp = dict(tr._r10s.declared_stamp(m, a), labeller_built=False, labeller_not_built_why=R10_SCR_WHY)
        # ⭐ refcv10 S3 L8 (MM 4a3d05; MEASURED on Thor 2026-12-15 01:15Z, bind of nt-r10s3h-s0 at d766263e): train() calls `model.r10_attach(args)` right after the R10-SCR attach
        # (refc_v3_train.py:10787) and the eval loader replays it (refcv7_loader.py:556); this replay never did, so G-DVB refused the S3 argv: `r10_tgp: declared True but BUILT False`,
        # `r10_hier_feed: declared 'live' but BUILT None`, `r10_strategic_tac: declared True but BUILT False`, and the six re-opened strategic modules still declared grad-unreachable.
        # The TGP head and the hierarchy feed are INFERENCE parts of the plan, so they are BUILT (never stripped); the strategic labels are joined in `_build_items`, as train() joins them.
        # OFF (no L8 flag): `r10_attach` returns {} and touches nothing.
        self.r10_l8_stamp = None
        if m.r10_attach(a):
            tr._r10l8_check_slot(m)
            m._r10_step, m._r10_steps = 0, int(a.steps)       # as train(): a pre-loop training-mode call is step 0
            self.r10_l8_stamp = {"tgp": tr._r10tgp.stamp(m, a), "hier": tr._r10hier.stamp(m, a), "str": tr._r10str.stamp(m, a)}
        # ⭐ the replay is CHECKED against the launch argv (the harness trains the declared model or refuses)
        from tanitad.train import declared_vs_built as dvb
        bad = list(dvb.check(m, a))
        self.dvb_mismatches = [str(x) for x in bad]
        self.rig_record = tr._r9rig_mod.assert_rig_built(m) if rig_on and not bad else None
        if bad:
            raise SystemExit("[gbo] the replayed build is NOT the declared launch model:\n  - "
                             + "\n  - ".join(self.dvb_mismatches))
        self.b3_stamp = tr._bbf.stamp(m, a)        # refcv9 B3: `config.json["r9_box_b3"]`'s stamp, read OFF the built model; None when no flag
        self.c5_stamp = tr._bc5.stamp(m, a)        # refcv9 C5-S8: `config.json["r9_box_c5"]`'s stamp, read OFF the built decoder; None when unnamed
        return m

    # -- the adapter protocol --------------------------------------------------------------------------- #
    def setup(self, arm: str, seed: int) -> None:
        torch.manual_seed(int(seed))
        self.model = self._build_model()
        self.model.train()
        self.arm = arm
        br = self.model._perception
        if arm == "memory_zeros":
            self._hooks.append(br.box_mem.register_forward_hook(lambda _m, _i, o: torch.zeros_like(o)))
            if getattr(br, "box_heat", None) is not None:
                # A14: under HQS the image also reaches the box head through the heatmap's anchors -- the must-fail
                # arm blinds that input too, or it would not mean "the box head cannot see the image"
                self._hooks.append(br.box_heat.register_forward_pre_hook(
                    lambda _m, args: (torch.zeros_like(args[0]),) + tuple(args[1:])))
        if arm == "anchors_removed":
            # A14's red arm: the heatmap's anchors replaced by LEARNED reference points (one trainable (x, y) per
            # query, uniform over the planner grid at seed 0), everything else the same
            from tanitad.models import slot_query_select as _sqs
            if getattr(br, "box_heat", None) is None:
                raise SystemExit("[gbo] anchors_removed is HQS's red arm: this build has no heatmap")
            grid = br.cfg.planner_grid
            k = int(br.box_dec.n_queries)
            g = torch.Generator().manual_seed(SEED)
            ref = torch.stack([torch.rand(k, generator=g) * float(grid.x_fwd_m),
                               (torch.rand(k, generator=g) * 2 - 1) * float(grid.y_half_m)], dim=-1)
            br.box_hqs_refpts = torch.nn.Parameter(ref.to(next(br.parameters()).device))
            self._patched.append((_sqs, "choose_anchors", _sqs.choose_anchors))
            _sqs.choose_anchors = lambda branch, heat: (
                branch.box_hqs_refpts[None].expand(int(heat.shape[0]), -1, -1),
                torch.zeros(int(heat.shape[0]), int(branch.box_dec.n_queries), device=heat.device))
        if arm == "presence_w0":
            from tanitad.models import slot_presence as SP
            from tanitad.models import agent_slots as AS
            self._patched.append((SP, "FOCAL_PRESENCE_W", SP.FOCAL_PRESENCE_W))
            SP.FOCAL_PRESENCE_W = 0.0
            self._patched.append((AS, "SLOT_LOSS_W", AS.SLOT_LOSS_W))
            AS.SLOT_LOSS_W = {**AS.SLOT_LOSS_W, "presence": 0.0}
        if arm == "targets_filter_only":
            self._vis1_cfg = br.cfg
            br.cfg = dataclasses.replace(br.cfg, vis1=False)
            self.model._vis1 = False

    def teardown(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []
        for mod, name, val in reversed(self._patched):
            setattr(mod, name, val)
        self._patched = []
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _loss_row(self, batch):
        return self.tr.compute_losses_v3(self.model, batch, self.device, mode=getattr(self.args, "mode", "diffusion"),
                                         ablate_frames=False)

    def params(self, arm: str) -> list:
        """Every tensor the box loss reaches (a probe backward), or box decoder + memory for ``frozen_trunk``."""
        br = self.model._perception
        if arm == "frozen_trunk":
            ps = list(br.box_dec.parameters()) + list(br.box_mem.parameters())
            keep = {id(p) for p in ps}
            for p in self.model.parameters():
                if id(p) not in keep:
                    p.requires_grad_(False)
            return [p for p in ps if p.requires_grad]
        self.model.zero_grad(set_to_none=True)
        L = self._loss_row(self._batch(list(range(BATCH))))["box3d"]
        L.backward()
        ps = [p for p in self.model.parameters() if p.requires_grad and p.grad is not None]
        self.model.zero_grad(set_to_none=True)
        return ps

    def optimizer(self, arm: str, params, lr=None):
        """A13: the LAUNCH optimiser AS BUILT over the whole model (tensors the box loss does not reach get no
        gradient and AdamW leaves them untouched). ``frozen_trunk`` freezes AFTER the groups are built, so the
        launch's partition is the one used. An lr override is REFUSED."""
        if lr is not None:
            raise SystemExit("[gbo] A13: the harness trains with the LAUNCH optimiser; an lr override is refused")
        frozen = [q for q in self.model.parameters() if not q.requires_grad]
        for q in frozen:
            q.requires_grad_(True)
        try:
            opt, spec = launch_optimizer(self.tr, self.model, self.args)
        finally:
            for q in frozen:
                q.requires_grad_(False)
        self.optimizer_spec = spec
        return opt, spec

    def clip(self) -> None:
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), CLIP_NORM)

    def loss(self, idx):
        return self._loss_row(self._batch(idx))["box3d"]

    def evaluate(self):
        """Eval mode, no grad, all 16 frames in their fixed order: the P0 packs and the mean presence term."""
        br = self.model._perception
        restore = None
        if self.arm == "targets_filter_only":          # the SCORING is VIS-1 for every arm
            restore = (br.cfg, self.model._vis1)
            br.cfg, self.model._vis1 = self._vis1_cfg, True
        self.model.eval()
        packs, pres = [], []
        try:
            with torch.no_grad():
                for k in range(0, len(self.items), BATCH):
                    row = self._loss_row(self._batch(list(range(k, min(k + BATCH, len(self.items))))))
                    packs += list(row.get("_det_pack_box3d") or [])
                    pres.append(float(row["box3d_presence"]))
        finally:
            self.model.train()
            if restore is not None:
                br.cfg, self.model._vis1 = restore
        if len(packs) != len(self.items):
            raise SystemExit(f"[gbo] the eval rule produced {len(packs)} packs for {len(self.items)} frames")
        return packs, float(np.mean(pres))


# --------------------------------------------------------------------------------------------------------- #
# main                                                                                                     #
# --------------------------------------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--launch-argv", required=True,
                    help="JSON: the canonical run file (an object with 'argv') or a plain list of strings")
    ap.add_argument("--audit-dir", required=True,
                    help="…/2026-09-26-box-head-audit (the prereg + the frame set; its loader is VENDORED in stack/)")
    ap.add_argument("--out", required=True, help="the harness record (JSON)")
    ap.add_argument("--arms", default="main,memory_zeros,presence_w0")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--binding", action="store_true", help="a PASS record the launch gate may consume")
    ap.add_argument("--candidate", required=True, help="what was run (tree / patch description)")
    ap.add_argument("--commit", default=None, help="--binding only: the commit the run's tree was archived "
                    "from (A11: the launch gate binds the record through closure_run.py's code closure)")
    ap.add_argument("--check-build", action="store_true",
                    help="build the data (C3) and the model ONCE (G-DVB self-check, parameter counts), train nothing")
    ap.add_argument("--frameset-profile", choices=tuple(FRAMESETS), default="refcv8",
                    help="OPTION B: which frozen frame set (file, md5, C3 literals) -- the launch gate's profile")
    ap.add_argument("--one-frame", action="store_true",
                    help="A14's ONE-FRAME test (arms main + anchors_removed unless --arms says otherwise)")
    ap.add_argument("--identity-only", default=None, metavar="OUT.json",
                    help="refcv9 E1-REUSE: write this invocation's GPU-free identity ({effective_build_argv, data_roots, other_args, audit_inputs, "
                         "identity_sha256, ...}) and exit BEFORE any model / data / GPU; every other argument is the real run's")
    a = ap.parse_args(argv)
    if a.binding and not a.commit:
        raise SystemExit("[gbo] --binding needs --commit (the launch commit)")
    if a.steps != STEPS and a.binding:
        raise SystemExit("[gbo] a binding run uses the prereg's N = 2,000 steps")
    t_all = time.time()
    audit = Path(a.audit_dir)
    prereg = (audit / "raw" / "PREREG_G_BOX_OVERFIT.md").read_bytes()
    fsl = FRAMESETS[a.frameset_profile]
    fs_bytes = (audit / "raw" / "visibility" / fsl["file"]).read_bytes()
    add_md5 = md5_bytes((audit / "raw" / fsl["addendum"]).read_bytes()) if fsl["addendum"] else None
    rec = {"tool": "g_box_overfit.py", "binding": bool(a.binding),
           "commit": (a.commit if a.binding else f"NON-BINDING candidate: {a.candidate}"),
           "candidate": a.candidate, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "prereg_md5": md5_bytes(prereg), "prereg_md5_ok": md5_bytes(prereg) == PREREG_MD5,
           "frameset_md5": md5_bytes(fs_bytes), "frameset_profile": a.frameset_profile, "frameset_file": fsl["file"],
           "addendum_md5": add_md5, "steps": a.steps, "device": a.device,
           "literals": {"optimizer": OPTIMIZER_RULE, "clip": CLIP_NORM, "lr_schedule": dict(LR_SCHEDULE),
                        "batch": BATCH, "seed": SEED, "bars": BARS, "n_pos": fsl["n_pos"], "n_ign": fsl["n_ign"]}}
    if not rec["prereg_md5_ok"]:
        log(f"⚠ prereg md5 {rec['prereg_md5']} != {PREREG_MD5} (line endings? recorded, not refused)")
    frameset = json.loads(fs_bytes.decode("utf-8"))
    launch_argv, argv_rec = load_launch_argv(a.launch_argv)
    rec.update(argv_rec)
    rec.update(b3_record_fields(launch_argv))              # refcv9 B3: the schema string + flags; {} for any other launch argv
    build_argv, tc_rec = harness_build_argv(launch_argv)
    rec.update(tc_rec)
    if a.identity_only:
        blk = identity_block(launch_argv, identity_harness_part(
            a, {"prereg_md5": rec["prereg_md5"], "frameset_md5": rec["frameset_md5"], "addendum_md5": rec["addendum_md5"]}))
        toks = list(argv if argv is not None else sys.argv[1:])
        if "--identity-only" in toks:
            i = toks.index("--identity-only")
            del toks[i:i + 2]
        blk["harness_tokens"] = toks
        Path(a.identity_only).write_text(json.dumps(blk, indent=1, sort_keys=True), encoding="utf-8")
        log(f"identity-only: {blk['identity_sha256']} (launch argv {blk['launch_argv_sha256'][:12]}); nothing built")
        return 0
    tr = _load_by_path("refc_v3_train_for_gbo", SCRIPTS / "refc_v3_train.py")
    import tanitad
    if not os.path.normcase(os.path.abspath(tanitad.__file__)).startswith(os.path.normcase(str(STACK))):
        raise SystemExit(f"[gbo] tanitad imported from {tanitad.__file__}, not this tree")
    L, rec["loader"] = load_vendored_loader()
    ad = TrainerAdapter(tr, L, build_argv, frameset, a.device)
    rec["sidecar"] = ad.sidecar_stamp
    rec["C3"] = control_c3(ad.per_frame, frameset, rec["frameset_md5"], fsl)
    log(f"C3 {'PASS' if rec['C3']['pass'] else 'FAIL'}: totals {rec['C3']['totals']} vs {rec['C3']['want_totals']}")
    if not rec["C3"]["pass"]:
        Path(a.out).write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
        raise SystemExit("[gbo] C3 failed: the harness's VIS-1 recount is not the frame set's; nothing trains")
    if a.check_build:
        ad.setup("main", SEED)
        br = ad.model._perception
        _opt, _ospec = ad.optimizer("main", None)
        rec["check_build_optimizer"] = public_spec(_ospec)
        rec["check_build_optimizer_vs_trainer_clip"] = {
            "harness": CLIP_NORM, "trainer": trainer_clip_literal((SCRIPTS / "refc_v3_train.py").read_text(
                encoding="utf-8"))}
        if getattr(ad, "rig_record", None):
            rec["rig"] = ad.rig_record
        if getattr(ad, "r10_scorer_stamp", None):
            rec["r10_scorer"] = ad.r10_scorer_stamp
        if getattr(ad, "r10_l8_stamp", None):
            rec["r10_l8"] = ad.r10_l8_stamp
        if getattr(ad, "b3_stamp", None) or getattr(ad, "c5_stamp", None):          # C5-S8: a layers-only argv has no B3 stamp
            rec.setdefault("b3", {}).update(b3_build_fields(ad.b3_stamp, getattr(ad, "c5_stamp", None)))
        rec["check_build"] = {"dvb_mismatches": ad.dvb_mismatches,
                              "box_decoder_params": int(sum(p.numel() for p in br.box_dec.parameters())),
                              "box_memory_params": int(sum(p.numel() for p in br.box_mem.parameters())),
                              "box_n_queries": int(br.box_dec.n_queries),
                              "box_deep_supervision": bool(br.box_dec.deep_supervision),
                              "box_presence_prior": float(br.box_dec.presence_prior),
                              "box_presence_loss": str(br.cfg.presence_loss), "box_vis1": bool(br.cfg.vis1),
                              "agent_n_queries": int(ad.model.core.agent_head.n_queries)}
        ad.teardown()
        Path(a.out).write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
        log(f"check-build: {rec['check_build']}")
        return 0
    if a.one_frame:
        arms = [x for x in (a.arms if a.arms != "main,memory_zeros,presence_w0" else "main").split(",") if x]
        rec["one_frame"] = {"literals": {"steps": ONE_FRAME_STEPS, "every": ONE_FRAME_EVERY, "bars": ONE_FRAME_BARS},
                            "arms": {}}
        for arm in arms:
            if arm not in ONE_FRAME_ARMS:
                raise SystemExit(f"[gbo] unknown one-frame arm {arm!r}")
            rec["one_frame"]["arms"][arm] = run_one_frame(ad, arm)
            Path(a.out).write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
            log(f"one-frame {arm}: {rec['one_frame']['arms'][arm]['verdict']}")
        v = {k: x["verdict"] for k, x in rec["one_frame"]["arms"].items()}
        main_ok = bool(v.get("main", {}).get("PASS"))
        red = v.get("anchors_removed")
        # A14.1: the red arm is its own invocation (`unanchored` = the MAIN decoder); this record's RESULT is the
        # verdict of the configuration it ran (``anchors_removed``, when run, stays informative)
        rec["one_frame"]["RESULT"] = ("INCOMPLETE" if "main" not in v else "PASS" if main_ok else "FAIL")
        if getattr(ad, "b3_stamp", None) or getattr(ad, "c5_stamp", None):          # C5-S8: a layers-only argv has no B3 stamp
            rec.setdefault("b3", {}).update(b3_build_fields(ad.b3_stamp, getattr(ad, "c5_stamp", None)))
        rec["one_frame"]["query_select"] = str(getattr(ad.args, "slot_query_select", "learned") or "learned")
        if red is not None:
            rec["one_frame"]["anchors_removed_informative"] = red
        rec["wall_s"] = round(time.time() - t_all, 1)
        Path(a.out).write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
        log(f"ONE-FRAME RESULT {rec['one_frame']['RESULT']}")
        return 0
    rec["arms"] = {}
    for arm in [x for x in a.arms.split(",") if x]:
        if arm not in ARMS:
            raise SystemExit(f"[gbo] unknown arm {arm!r}")
        res = run_arm(ad, arm, steps=a.steps, n_frames=fsl["n_frames"], n_pos=fsl["n_pos"])
        packs0 = res.pop("controls_step0_packs")
        if arm == "main":
            rec["C1_C2"] = control_c1_c2(packs0, fsl["n_pos"])
            rec["C4_step0"] = res["rows"][0]
        rec["arms"][arm] = res
        rec["dvb_mismatches"] = getattr(ad, "dvb_mismatches", [])
        if getattr(ad, "rig_record", None):
            rec["rig"] = ad.rig_record
        if getattr(ad, "r10_scorer_stamp", None):
            rec["r10_scorer"] = ad.r10_scorer_stamp
        if getattr(ad, "r10_l8_stamp", None):
            rec["r10_l8"] = ad.r10_l8_stamp
        if getattr(ad, "b3_stamp", None) or getattr(ad, "c5_stamp", None):          # C5-S8: a layers-only argv has no B3 stamp
            rec.setdefault("b3", {}).update(b3_build_fields(ad.b3_stamp, getattr(ad, "c5_stamp", None)))
        Path(a.out).write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
        log(f"arm {arm}: {res['verdict']} ({res['wall_s']} s, {res['s_per_step']} s/step)")
    main_ok = rec["arms"].get("main", {}).get("verdict") == "PASS"
    void = any(str(v.get("verdict", "")).startswith("VOID") for v in rec["arms"].values())
    ctl_ok = rec["C3"]["pass"] and all(v["pass"] for v in (rec.get("C1_C2") or {}).values())
    rec["RESULT"] = ("VOID" if void else ("PASS" if (main_ok and ctl_ok and all(
        m in rec["arms"] for m in MUST_FAIL)) else "FAIL" if "main" in rec["arms"] else "INCOMPLETE"))
    rec["wall_s"] = round(time.time() - t_all, 1)
    Path(a.out).write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    log(f"RESULT {rec['RESULT']} (binding={rec['binding']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
