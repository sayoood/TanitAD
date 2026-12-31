#!/usr/bin/env python3
"""LEVEL 3 navtest read stage (PREREG_LEVEL3.md sec 4.2, 5, 6; AMENDMENT_1 sec 3 / 4): shared pieces.  Adapted from level2/navtest/l2_nav_common.py (copied, level2/ untouched).

IMPORTS the build at commit 4645be34 (l2_common, l2_train, l3_train: Bank / Member / trunk_ctx) and the parent's safehead_data (agg32 / select), never copies
or edits them.  Where the build lives: env L3_BUILD (default level3/navtest/tip/.../refe, exported from 4645be34); it is also exported as L2_BUILD.  CPU only here; nothing in this module touches CUDA unless the caller moves tensors there.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True            # the build dir is read-only for this stage: no __pycache__ written into it

HERE = Path(__file__).resolve().parent
BUILD = Path(os.environ.get("L3_BUILD") or os.environ.get("L2_BUILD") or str(HERE / "tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/refe")).resolve()
os.environ["L2_BUILD"] = str(BUILD)
for _p in (BUILD, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import l2_common as C  # noqa: E402  (ScorerCopy, clear_model_caches, apply_tf32 ... ; it puts safehead_data on the path)

D = C.D                                    # safehead_data: agg32 / select (float32 numpy) = the function l2_cv.py picks with
N_PROP, N_OUT = C.N_PROP, C.N_OUT
SELECT = D.select
EXPECTED_TOKENS = 12146
TOL_STEP0 = 1e-5                           # AMENDMENT 1 sec 2.4: CTRL-STEP0 tolerance, reused for the identity scorer's logits (informational beside the binding pick equality)


def sha256_file(p, chunk: int = 1 << 22) -> str:
    return C.sha256_file(p, chunk)


def ctrl(passed, **kw) -> dict:
    """passed: True / False / None (PENDING).  PENDING is never a pass."""
    return {"pass": passed, "status": "PENDING" if passed is None else ("PASS" if passed else "FAIL"), **kw}


# ------------------------------------------------------------------------------------------------ which step is used (the arm's cv_select)
def chosen_step(cv: dict) -> dict:
    """-> {step, eligible, eligible_steps, not_trained}.  eligible = the card's 4.1 outcome: a step > 0 chosen AND listed among the eligible steps.  Anything else is NULL-CV (the arm IS C1).
    A cv_select_l3_s1.json written as "NOT TRAINED (Amendment 1 sec 3)" (no chosen_step, or status/text saying so) -> not_trained=True, eligible False: s1 is ABSENT, never a pass."""
    txt = json.dumps(cv).upper()
    if "NOT TRAINED" in txt or ("chosen_step" not in cv and ("status" in cv or "note" in cv)):
        return {"step": None, "eligible": False, "eligible_steps": [], "not_trained": True}
    for k in ("chosen_step", "eligible_steps"):
        if k not in cv:
            raise ValueError(f"cv_select lacks {k!r}")
    s = int(cv["chosen_step"])
    el = [int(x) for x in cv["eligible_steps"]]
    return {"step": s, "eligible": bool(s > 0 and s in el), "eligible_steps": el, "not_trained": False}


def ckpt_file(run_dir, step: int) -> Path:
    return Path(run_dir) / "ckpt" / f"step{int(step):05d}.pt"


def l3_bank_and_member(model, ckpt, arm: str, step: int, device):
    """The FULL-pool model `<arm>/full` of a Level 3 checkpoint (format l3-v1; l3_train.save_blob) as a Member (private LoRA tensors + a ScorerCopy of `model`'s three scorer modules + optional scene_proj),
    built on `bank` = l3_train.Bank(model).  REFUSES a wrong format, a step mismatch, a missing model key, a LoRA name/count mismatch (Member.load_state).  -> (bank, member)."""
    import torch
    import l3_train as L3
    try:
        blob = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    except (TypeError, RuntimeError):
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    if blob.get("format") != L3.FORMAT:
        raise SystemExit(f"REFUSED: {ckpt} is format {blob.get('format')!r}, not {L3.FORMAT!r} (a Level 3 checkpoint)")
    if int(blob["step"]) != int(step):
        raise SystemExit(f"REFUSED: {ckpt} holds step {blob['step']}, asked for {step}")
    key = f"{arm}/full"
    if key not in blob["models"]:
        raise SystemExit(f"REFUSED: {ckpt} has no model {key!r} (has {sorted(blob['models'])[:8]} ...)")
    st = blob["models"][key]
    bank = L3.Bank(model)
    mb = L3.Member(model, bank, st["scene_proj"] is not None, device)
    mb.load_state(st)
    return bank, mb


def scorer_logits(sc, traj, sctx, precision: str = "fp32"):
    """ScorerCopy on ONE token's complete set: traj [64, 20, 3], sctx [1, P, W] (the context the planner's own scoring decoder received) -> numpy float32 [64, 6].
    bf16 = autocast on the scorer ONLY (never the trunk); only on cuda (as l2_train.oof_arrays)."""
    import contextlib
    import torch
    with torch.no_grad():
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if (precision == "bf16" and traj.is_cuda) else contextlib.nullcontext()
        with amp:
            z = sc(traj.unsqueeze(0), sctx)
    return z[0].float().cpu().numpy().astype(np.float32)


# ------------------------------------------------------------------------------------------------ CTRL-DET
def ctrl_det(banked_seam, banked_props, new_seam, new_props, dump) -> dict:
    """CTRL-DET (card 4.2): the pass's own C1 forward must equal the banked seam BIT FOR BIT.  Inputs are the loaded npz mappings.  Compared: tokens, fingerprints, the seam's poses, the 64 proposals (8-pose,
    the seam's own dump), the planner's logits, the planner's pick, pick20; and the dump's 20-pose SET at the banked pick against the banked pick20.  Any difference = the stage FAILS."""
    out, ok = {}, True

    def eq(name, a, b):
        nonlocal ok
        a, b = np.asarray(a), np.asarray(b)
        same = bool(a.shape == b.shape and np.array_equal(a, b))
        ok &= same
        out[name] = {"equal": same, "shape": [list(a.shape), list(b.shape)],
                     "max_abs_diff": (float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if (a.shape == b.shape and a.dtype.kind in "fiu" and a.size) else None)}

    eq("tokens", banked_seam["token"], new_seam["token"])
    eq("fingerprint", banked_seam["fingerprint"], new_seam["fingerprint"])
    eq("seam_poses", banked_seam["poses"], new_seam["poses"])
    eq("proposals_8pose", banked_props["proposals"], new_props["proposals"])
    eq("planner_logits", banked_props["logits"], new_props["logits"])
    eq("planner_pick", banked_props["pick"], new_props["pick"])
    eq("pick20", banked_props["pick20"], new_props["pick20"])
    eq("dump_tokens", banked_seam["token"], dump["token"])
    eq("dump_k_ship_vs_banked_pick", banked_props["pick"], dump["k_ship"])
    eq("dump_planner_score_vs_banked_logits", banked_props["logits"], dump["score_planner"])
    n = len(banked_props["pick"])
    p20 = np.asarray(dump["props20"])[np.arange(n), np.asarray(banked_props["pick"])]
    eq("dump_props20_at_banked_pick_vs_banked_pick20", banked_props["pick20"], p20)
    return {"pass": bool(ok), "status": "PASS" if ok else "FAIL", "n": int(n), "per_check": out,
            "note": "bit-for-bit (np.array_equal), no tolerance; MEASURED across two independent banked runs (stage2_p5c_c1 vs stage2_ens_ens1.proposals): proposals and logits equal"}


# ------------------------------------------------------------------------------------------------ identity control
def identity_control(banked_pick, banked_logits, logits_id) -> dict:
    """The identity scorer (a copy of C1's OWN three modules, applied exactly as the L2 scorers are) must reproduce C1's banked pick on EVERY token.  Binding = pick equality; the logit difference is
    reported against the CTRL-STEP0 tolerance (1e-5) beside it."""
    L = np.asarray(logits_id, np.float32)
    k = SELECT(L)
    bp = np.asarray(banked_pick)
    mism = np.where(k != bp)[0]
    mx = float(np.abs(L - np.asarray(banked_logits, np.float32)).max())
    return ctrl(bool(len(mism) == 0), n=int(len(bp)), n_pick_mismatch=int(len(mism)), first_mismatch_rows=[int(i) for i in mism[:5]], max_abs_dlogit_vs_banked=mx, logit_tol=TOL_STEP0,
                logits_within_tol=bool(mx <= TOL_STEP0), binding="pick equality on every token (card 4.2 / task: identity must reproduce C1's banked pick on every token)")


def picks_from_logits(logits) -> np.ndarray:
    """THE pick: float32 argmax of agg32 (safehead_data.select, the function l2_cv.py uses)."""
    return SELECT(np.asarray(logits, np.float32)).astype(np.int64)


# ------------------------------------------------------------------------------------------------ the pinned-table lookup
def load_tables(paths) -> dict:
    T = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            j = json.loads(line)
            T[j["token"]] = {"log": j["log"], "pick": j.get("pick"), "tr": {m: np.asarray(v, float) for m, v in j["tr"].items()},
                             "tp": {m: np.asarray(v, float) for m, v in j.get("tp", {}).items()}}
    return T


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------------ CTRL-ID-X (the pod alternative, card 4.2)
CTRL_IDX_RATE, CTRL_IDX_MARGIN = 0.995, 1e-3


def top2_margin(logits) -> np.ndarray:
    """Per token: the gap between the best and second-best agg32 (float32 safehead_data.agg32) of the 64 proposals.  logits [N, 64, 6]."""
    a = np.sort(D.agg32(np.asarray(logits, np.float32)), axis=-1)
    return (a[..., -1].astype(np.float64) - a[..., -2].astype(np.float64))


def ctrl_id_x(banked_pick, banked_logits, logits_id) -> dict:
    """CTRL-ID-X (PREREG_LEVEL3 4.2, pod alternative).  ALL must hold: (1) C1's own pass reproduces >= 99.5 % of the banked picks; (2) every token it does not reproduce has a BANKED top-2 agg32 margin <= 1e-3
    (a numerical tie); (3) the banked pick's table PDMS is used for C1 on every token (a property of the read: the reader's `ks['c1']` is the banked pick; recorded here, enforced there)."""
    bp = np.asarray(banked_pick)
    k = picks_from_logits(logits_id)
    miss = np.where(k != bp)[0]
    marg = top2_margin(banked_logits)
    rate = 1.0 - len(miss) / max(len(bp), 1)
    bad = [int(i) for i in miss if not (marg[i] <= CTRL_IDX_MARGIN)]
    ok = bool(rate >= CTRL_IDX_RATE and not bad)
    return ctrl(ok, n=int(len(bp)), n_miss=int(len(miss)), reproduced_rate=float(rate), rate_bar=CTRL_IDX_RATE, margin_bar=CTRL_IDX_MARGIN, n_miss_over_margin=len(bad), first_bad_rows=bad[:5],
                miss_margins_max=(float(marg[miss].max()) if len(miss) else 0.0), c1_pick_used_for_pdms="banked pick on every token (reader: ks['c1'] = k_c1_banked)",
                binding="PREREG_LEVEL3 4.2 pod alternative: >= 99.5 % reproduced AND every miss a banked top-2 agg32 margin <= 1e-3")
