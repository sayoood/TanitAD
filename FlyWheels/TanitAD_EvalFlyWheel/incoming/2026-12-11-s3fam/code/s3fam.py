#!/usr/bin/env python3
"""s3fam -- the STRATEGIC family and the TACTICAL goal-setting cell on the refc NAVSIM bridge, in the shape of ``paired_families_navsim.py``.  CPU only.

Spec: SPEC_REFCV10_S3.md sec. 2.3 (STRATEGIC family paragraph), sec. 4 row WP6.  CLAUDE.md: every eval reports LONGITUDINAL / LATERAL / TACTICAL / STRATEGIC;
a family that cannot be computed is reported per family with its reason and n, never dropped.

WHAT IS REUSED (nothing re-derived; this module sits BESIDE the banked kits and edits none of them)
  * S_DEC / S_GOAL definitions : REFe ``eval/instruments/strategic_family.py`` + ``eval/command_adherence.py`` (imported from REFE_EVAL_DIR, unchanged).
  * per-token S_DEC / S_GOAL columns : ``famext.strategic_token_columns`` (2026-12-04-famext/code/famext.py), imported by path (FAMEXT_DIR), unchanged.
  * estimator : ``taniteval.ci.paired_episode_cluster_bootstrap`` / ``episode_cluster_bootstrap`` -- the one ``paired_families_navsim.py`` reaches through
    ``refav1_arm._paired_families``; cluster unit = OpenScene LOG; direction B - A.  Loaded by path from TANITEVAL_ROOT (``<root>/taniteval/ci.py``).
  * seam / inputs conventions : ``paired_families_navsim.load_seam`` (cv_standin rows dropped), stage-1 tokens with a logged future, 8 poses at 0.5 s, ego frame.
WHAT IS NEW
  * the paired STRATEGIC rows on that estimator (famext's STRATEGIC block uses the navsim_ci PDMS estimator; this one uses the families' estimator);
  * the TACTICAL goal-setting cell (TGP 4 s error vs the human log, and the SAME error for a constant-velocity baseline);
  * UNAVAILABLE paths with reason and n, and four controls (P1 self-pair 0, P2 human analytic, P3 same tokens, P4 shuffled pairing must read nonzero).

THE TGP CELL.  The TGP output (SPEC sec. 2.1: goal (x, y) at t_g = 4.0 s, t0 ego frame, metres) does not exist in today's checkpoints.  The cell reads it from a seam
field ``tgp_xy`` [N, >=2] (alias ``r10_tgp_mu``; optional bool ``tgp_valid`` [N]) when present and reports UNAVAILABLE with reason and n otherwise.
  error          |tgp_xy - human_future_poses[7, :2]|           (pose 7 = 4.0 s at 0.5 s)
  CV baseline    |ego_velocity(t0) * 4.0 s - human_future_poses[7, :2]|   (constant velocity: the ego velocity vector of ``ego_statuses[-1]``, ego frame)
  the cell means something ONLY if tgp - cv is separated below 0 (paired CI hi < 0): a goal point no better than extrapolating the ego is an echo (SPEC E-4).
Tier: T1-family, NAVSIM v1.1 open loop (the plan / TGP is the model's own; the human log is the reference).  Evidence class of every number: MEASURED on the named seams.
No pooled score exists: every metric is its own row.
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np

HERE = Path(__file__).resolve().parent
DT_S = 0.5                       # plan / human spacing (NAVSIM agent-output contract)
K = 8                            # poses per plan
T_G_S = 4.0                      # TGP horizon (SPEC sec. 2.1, MM Q7)
END = int(round(T_G_S / DT_S)) - 1   # pose index of the 4 s endpoint = 7
MIN_CLUSTERS = 8                 # fewer logs than this: CANNOT-RULE (the bridge's navsim_ci rule), the point is still reported
TGP_FIELDS = ("tgp_xy", "r10_tgp_mu")
STRAT_METRICS = ("s_dec_adherent", "s_goal_endpoint_error_m", "s_goal_heading_err_rad", "s_goal_lateral_offset_m", "s_goal_route_progress_token_ratio")
TIER = "T1-family, NAVSIM v1.1 open loop: the plan / TGP is the model's own, the human log is the reference (not a closed loop)"
ESTIMATOR = ("taniteval.ci.paired_episode_cluster_bootstrap, B - A on identical tokens and identical resampled LOGS (cluster = log_name), the estimator "
             "paired_families_navsim.py uses. It answers 'another draw of LOGS' only; training variance (H-ESTIM-SEED-1) and inference variance are not measured: "
             "a separated interval is necessary, not sufficient, for a lever claim.")

_MODS: dict = {}


# ------------------------------------------------------------------------------------------------------------------------------ loaders
def _by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_famext(famext_dir: str = ""):
    """famext.py by path: FAMEXT_DIR, else the sibling kit 2026-12-04-famext/code."""
    if "famext" not in _MODS:
        d = Path(famext_dir or os.environ.get("FAMEXT_DIR", "") or HERE.parent.parent / "2026-12-04-famext" / "code")
        _MODS["famext"] = _by_path("famext_s3fam", d / "famext.py")
    return _MODS["famext"]


def load_ci(root: str = ""):
    """taniteval.ci by path: <TANITEVAL_ROOT>/taniteval/ci.py (the repo's taniteval/ folder, or the famext kit's tests/_ref/taniteval)."""
    if "ci" not in _MODS:
        r = Path(root or os.environ.get("TANITEVAL_ROOT", "") or HERE.parent.parent / "2026-12-04-famext" / "tests" / "_ref" / "taniteval")
        _MODS["ci"] = _by_path("taniteval_ci_s3fam", r / "taniteval" / "ci.py")
    return _MODS["ci"]


def load_refe():
    """REFe's strategic_family (REFE_EVAL_DIR holds command_adherence.py and instruments/strategic_family.py; TANITAD_REPO holds stack/ and taniteval/)."""
    if "sf" not in _MODS:
        _MODS["sf"] = load_famext().load_strategic()
    return _MODS["sf"]


# ------------------------------------------------------------------------------------------------------------------------------ inputs
def read_seam(path) -> dict:
    """seam npz -> arm, tokens, poses [N,8,3], optional tgp [N,2] (NaN where invalid) and the field name.  cv_standin rows are not model rows and are dropped (counted)."""
    z = np.load(path, allow_pickle=False)
    tok = [str(t) for t in z["token"]]
    src = [str(s) for s in z["source"]] if "source" in z.files else ["precomputed"] * len(tok)
    keep = np.array([s != "cv_standin" for s in src], bool)
    out = {"path": str(path), "arm": str(z["arm"]) if "arm" in z.files else Path(path).stem, "n_cv_standin_dropped": int((~keep).sum()),
           "tokens": [t for t, k in zip(tok, keep) if k], "poses": np.asarray(z["poses"])[keep].astype(np.float64), "tgp": None, "tgp_field": None}
    for f in TGP_FIELDS:
        if f in z.files:
            g = np.asarray(z[f], np.float64)[keep]
            if g.ndim != 2 or g.shape[1] < 2 or g.shape[0] != len(out["tokens"]):
                raise ValueError(f"{path}: field {f} has shape {g.shape}, need [N, >=2] with N = {len(out['tokens'])}")
            g = g[:, :2].copy()
            if "tgp_valid" in z.files:
                g[~np.asarray(z["tgp_valid"], bool)[keep]] = np.nan
            out["tgp"], out["tgp_field"] = g, f
            break
    return out


def build_inputs(doc: dict, tokens, require_cmd: bool = True) -> dict:
    """navtest_inputs tokens (stage 1 with a logged future) -> aligned arrays.  doc = json 'tokens' dict.  Strict one-hot command via REFe's commands_and_logs."""
    toks = sorted(t for t in tokens if t in doc and int(doc[t].get("stage", 1)) == 1 and doc[t].get("human_future_poses") is not None)
    human = np.asarray([doc[t]["human_future_poses"] for t in toks], np.float64)
    vel = np.asarray([doc[t]["ego_statuses"][-1]["ego_velocity"][:2] for t in toks], np.float64)
    logs = np.array([str(doc[t]["log_name"]) for t in toks])
    cmd = None
    if require_cmd:
        cmd, _ = load_refe().CA.commands_and_logs(toks, doc)
    return {"tokens": toks, "human": human, "ego_vel": vel, "logs": logs, "cmd": cmd}


def align(seam: dict, tokens) -> np.ndarray:
    """rows of the seam in `tokens` order, JOINED BY TOKEN; a missing token is an error, never a silent shift"""
    idx = {t: i for i, t in enumerate(seam["tokens"])}
    miss = [t for t in tokens if t not in idx]
    if miss:
        raise ValueError(f"{seam['path']}: {len(miss)} of {len(tokens)} tokens absent (e.g. {miss[:3]})")
    return np.array([idx[t] for t in tokens], dtype=np.int64)


# ------------------------------------------------------------------------------------------------------------------------------ per-token columns
def tgp_columns(tgp, human, ego_vel) -> dict:
    """per-token TGP 4 s error and the constant-velocity baseline's error ON THE SAME TOKENS (NaN where the TGP is invalid/non-finite).
    tgp [N,2] metres t0 ego frame; human [N,8,>=2]; ego_vel [N,2] m/s ego frame."""
    tgp, human, ego_vel = np.asarray(tgp, np.float64), np.asarray(human, np.float64), np.asarray(ego_vel, np.float64)
    g = human[:, END, :2]
    ok = np.isfinite(tgp).all(1)
    err = np.where(ok, np.linalg.norm(tgp - g, axis=1), np.nan)                                          # EMIT tgp_err_m
    cv = np.where(ok, np.linalg.norm(ego_vel * T_G_S - g, axis=1), np.nan)                               # EMIT cv_err_m
    return {"tgp_err_m": err, "cv_err_m": cv, "tgp_minus_cv_m": err - cv}


def strategic_columns(plan, human, cmd) -> dict:
    """per-token S_DEC / S_GOAL columns = famext.strategic_token_columns on REFe's instrument (plan [N,8,3], human [N,8,3])"""
    c = load_famext().strategic_token_columns(load_refe(), np.asarray(cmd), np.asarray(plan, np.float64), np.asarray(human, np.float64))
    return {k: np.asarray(c[k], np.float64) for k in STRAT_METRICS}


# ------------------------------------------------------------------------------------------------------------------------------ estimator rows
def unavailable(reason: str, n: int, **kw) -> dict:
    return {"status": "UNAVAILABLE", "n": int(n), "reason": reason, **kw}


def paired_row(a, b, eid, n_boot: int, seed: int) -> dict:
    """B - A per-token on tokens finite in both: the families' paired episode-cluster bootstrap.  Refuses (reports the point) below MIN_CLUSTERS logs."""
    ci = load_ci()
    a, b, eid = np.asarray(a, np.float64), np.asarray(b, np.float64), np.asarray(eid)
    keep = np.isfinite(a) & np.isfinite(b)
    n = int(keep.sum())
    drop = int((~keep).sum())
    if n == 0:
        return unavailable("no token has the metric defined on both arms", 0, n_dropped_nonfinite=drop)
    n_logs = len(set(eid[keep].tolist()))
    if n_logs < MIN_CLUSTERS:
        return {"status": "CANNOT-RULE", "n": n, "n_logs": n_logs, "n_dropped_nonfinite": drop, "delta": float((b[keep] - a[keep]).mean()),
                "reason": f"{n_logs} logs < {MIN_CLUSTERS}: the cluster bootstrap is not ruled below that"}
    r = ci.paired_episode_cluster_bootstrap(b[keep], a[keep], list(eid[keep]), n_boot=n_boot, seed=seed)
    return {"status": "OK", **r, "n_dropped_nonfinite": drop}


def single_row(v, eid, n_boot: int, seed: int) -> dict:
    ci = load_ci()
    v, eid = np.asarray(v, np.float64), np.asarray(eid)
    keep = np.isfinite(v)
    if not keep.any():
        return unavailable("metric undefined on every token", 0)
    n_logs = len(set(eid[keep].tolist()))
    if n_logs < MIN_CLUSTERS:
        return {"status": "CANNOT-RULE", "n": int(keep.sum()), "n_logs": n_logs, "mean": float(v[keep].mean()), "reason": f"{n_logs} logs < {MIN_CLUSTERS}"}
    return {"status": "OK", **ci.episode_cluster_bootstrap(v[keep], list(eid[keep]), n_boot=n_boot, seed=seed)}


# ------------------------------------------------------------------------------------------------------------------------------ TACTICAL goal-setting cell
def tgp_cell(cols: dict, eid, n_boot: int = 2000, seed: int = 0) -> dict:
    """one arm: TGP 4 s error, the constant-velocity baseline's error on the same tokens, and tgp - cv (paired).  meaningful iff tgp - cv is separated below 0."""
    n_total = int(len(cols["tgp_err_m"]))
    nv = int(np.isfinite(cols["tgp_err_m"]).sum())
    if nv == 0:
        return unavailable("the TGP is invalid / non-finite on every token", n_total)
    d = paired_row(cols["cv_err_m"], cols["tgp_err_m"], eid, n_boot, seed)           # B - A with B = tgp, A = cv  ->  tgp - cv
    beats = bool(d.get("status") == "OK" and d["separated"] and d["delta"] < 0)
    return {"status": "OK", "n_total": n_total, "n_valid": nv, "tgp_err_m": single_row(cols["tgp_err_m"], eid, n_boot, seed),
            "cv_err_m": single_row(cols["cv_err_m"], eid, n_boot, seed), "tgp_minus_cv_m": d, "beats_constant_velocity": beats,
            "reading": ("the TGP is separated BELOW the constant-velocity baseline: the cell carries goal-setting information" if beats else
                        "the TGP is NOT separated below the constant-velocity baseline: the cell carries NO goal-setting claim (SPEC E-4: an ego echo reads like this)")}


# ------------------------------------------------------------------------------------------------------------------------------ the families, one arm
def arm_block(plan, tgp, inp: dict, n_boot: int, seed: int, refe_native: bool = True, n_boot_refe: int = 10000) -> dict:
    """everything one arm contributes: strategic columns / blocks and the TGP columns / cell.  `inp` = build_inputs output (aligned to the same tokens)."""
    out = {"strategic": None, "tgp": None, "_cols": {}}
    n = len(inp["tokens"])
    if inp["cmd"] is None:
        out["strategic"] = unavailable("the inputs carry no driving_command", n)
    else:
        sc = strategic_columns(plan, inp["human"], inp["cmd"])
        out["_cols"]["strategic"] = sc
        blk = {"n_tokens": n, "turn_active_n": int(((inp["cmd"] == 0) | (inp["cmd"] == 2)).sum()),
               "arm": {m: single_row(sc[m], inp["logs"], n_boot, seed) for m in STRAT_METRICS}}
        if refe_native:
            sf = load_refe()
            fa = sf.family_arm(inp["cmd"], inp["logs"], np.asarray(plan, np.float64), inp["human"], n_boot_refe, sf.SEED, "arm")
            blk["refe_native"] = {"S_DEC": fa["S_DEC"], "S_GOAL": fa["S_GOAL"], "estimator": sf.ESTIMATOR, "authority": sf.AUTHORITY, "_fa": fa}
        out["strategic"] = {"status": "OK", **blk}
    if tgp is None:
        out["tgp"] = unavailable("the seam carries no TGP field (looked for: " + ", ".join(TGP_FIELDS) + "); the TGP head is WP2 (module) and WP7 (wiring), "
                                 "so no checkpoint emits it yet", n)
    else:
        tc = tgp_columns(tgp, inp["human"], inp["ego_vel"])
        out["_cols"]["tgp"] = tc
        out["tgp"] = tgp_cell(tc, inp["logs"], n_boot, seed)
    return out


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not k.startswith("_")}
    return o


# ------------------------------------------------------------------------------------------------------------------------------ the paired read
def paired_read(seam_a: dict, seam_b: dict, doc, name_a=None, name_b=None, n_boot: int = 2000, seed: int = 0, refe_native: bool = True,
                n_boot_refe: int = 10000, controls: bool = True) -> dict:
    """B - A, per family, on the SAME tokens.  doc = navtest_inputs 'tokens' dict, or None (then both families are UNAVAILABLE with reason and the seam's n)."""
    na, nb = name_a or seam_a["arm"], name_b or seam_b["arm"]
    if na == nb:
        nb += "_B"
    common = sorted(set(seam_a["tokens"]) & set(seam_b["tokens"]))
    res = {"direction": f"{nb} - {na}", "tier": TIER, "estimator": ESTIMATOR, "seam_a": seam_a["path"], "seam_b": seam_b["path"],
           "n_seam_tokens_common": len(common), "families": {}, "unavailable": {}, "controls": {}}
    if doc is None:
        why = "no navtest_inputs (logged future, driving_command, log_name, ego velocity) was given: the human reference does not exist for this read"
        res["unavailable"]["strategic"] = unavailable(why, len(common))
        res["unavailable"]["tactical_goal_setting"] = unavailable(why, len(common),
                                                                 tgp_field_in_seam_a=seam_a["tgp_field"], tgp_field_in_seam_b=seam_b["tgp_field"])
        res["status"] = "UNAVAILABLE-INPUTS"
        return res
    try:
        inp = build_inputs(doc, common, require_cmd=True)
        cmd_err = ""
    except ValueError as e:                                             # a malformed / absent one-hot is refused, never defaulted
        inp = build_inputs(doc, common, require_cmd=False)
        cmd_err = str(e)
    toks, eid = inp["tokens"], inp["logs"]
    res.update(n_tokens=len(toks), n_logs=len(set(eid.tolist())))
    ia, ib = align(seam_a, toks), align(seam_b, toks)
    Pa, Pb = seam_a["poses"][ia], seam_b["poses"][ib]
    tga = None if seam_a["tgp"] is None else seam_a["tgp"][ia]
    tgb = None if seam_b["tgp"] is None else seam_b["tgp"][ib]
    A = arm_block(Pa, tga, inp, n_boot, seed, refe_native, n_boot_refe)
    B = arm_block(Pb, tgb, inp, n_boot, seed, refe_native, n_boot_refe)
    res["arms"] = {na: strip(A), nb: strip(B)}
    # STRATEGIC family
    if A["strategic"]["status"] != "OK":
        res["unavailable"]["strategic"] = unavailable(f"{A['strategic']['reason']}" + (f" ({cmd_err})" if cmd_err else ""), len(toks))
    else:
        sa, sb = A["_cols"]["strategic"], B["_cols"]["strategic"]
        fam = {m: paired_row(sa[m], sb[m], eid, n_boot, seed) for m in STRAT_METRICS}
        if refe_native:
            sf = load_refe()
            fam["_refe_native_paired"] = strip(sf.family_paired(inp["cmd"], eid, B["strategic"]["refe_native"]["_fa"], A["strategic"]["refe_native"]["_fa"], None, None,
                                                               n_boot_refe, sf.SEED))
            fam["_refe_native_paired"]["_direction"] = f"{nb} - {na}, REFe's own estimator (B 10,000 / seed 20260927 by default)"
        # the human log is the reference, not an arm: its adherence to the command is the ceiling for S_DEC
        sfm = load_refe()
        hc, _ = sfm.CA.plan_classes(inp["human"])
        turn = (inp["cmd"] == sfm.CA.LEFT) | (inp["cmd"] == sfm.CA.RIGHT)
        res["strategic_human_ceiling"] = {"s_dec_turn_active_adherence": float((hc[turn] == inp["cmd"][turn]).mean()) if turn.any() else None, "n": int(turn.sum()),
                                          "note": "the logged human future labelled by the same labeller; not 1.0 in general (the command is a route intent, not the executed manoeuvre)"}
        res["families"]["strategic"] = fam
    # TACTICAL goal-setting family
    if A["tgp"]["status"] != "OK" or B["tgp"]["status"] != "OK":
        res["unavailable"]["tactical_goal_setting"] = unavailable(
            f"TGP missing: {na}: {A['tgp'].get('reason', 'ok')}; {nb}: {B['tgp'].get('reason', 'ok')}", len(toks),
            arm_cells={na: strip(A["tgp"]), nb: strip(B["tgp"])})
    else:
        ta, tb = A["_cols"]["tgp"], B["_cols"]["tgp"]
        # one paired row: the CV baseline is the same array in both arms, so a paired (tgp - cv) row would repeat this one; each arm's own tgp - cv cell is in `arms`
        res["families"]["tactical_goal_setting"] = {"tgp_err_m": paired_row(ta["tgp_err_m"], tb["tgp_err_m"], eid, n_boot, seed)}
    res["families_reported"] = sorted(res["families"])
    if controls:
        res["controls"] = run_controls(Pa, tga, inp, n_boot=min(n_boot, 200), seed=seed)
        res["status"] = "OK" if res["controls"]["all_pass"] else "INCOMPLETE (a control failed)"
    else:
        res["status"] = "OK-NO-CONTROLS"
    return res


# ------------------------------------------------------------------------------------------------------------------------------ controls
def _flat_rows(fams: dict):
    for fam, blk in fams.items():
        for m, r in blk.items():
            if not m.startswith("_") and isinstance(r, dict) and r.get("status") == "OK":
                yield fam, m, r


def _self_pair_zero(plan, tgp, inp, n_boot, seed, permute=None) -> dict:
    """arm vs ITSELF through the SAME pairing code; permute = a token permutation applied to the 'B' side (the mutated pairing).  Every delta must be exactly 0 with [0, 0]."""
    fams, eid = {}, inp["logs"]
    pl_b = plan if permute is None else plan[permute]
    if inp["cmd"] is not None:
        sa, sb = strategic_columns(plan, inp["human"], inp["cmd"]), strategic_columns(pl_b, inp["human"], inp["cmd"])
        fams["strategic"] = {m: paired_row(sa[m], sb[m], eid, n_boot, seed) for m in STRAT_METRICS}
    if tgp is not None:
        ta = tgp_columns(tgp, inp["human"], inp["ego_vel"])
        tb = tgp_columns(tgp if permute is None else tgp[permute], inp["human"], inp["ego_vel"])
        fams["tactical_goal_setting"] = {"tgp_err_m": paired_row(ta["tgp_err_m"], tb["tgp_err_m"], eid, n_boot, seed)}
    rows = list(_flat_rows(fams))
    worst = max((max(abs(r["delta"]), abs(r["lo"]), abs(r["hi"])) for _, _, r in rows), default=None)
    return {"n_rows": len(rows), "max_abs": worst, "all_zero": bool(rows) and worst == 0.0}


def run_controls(plan, tgp, inp, n_boot: int = 200, seed: int = 0) -> dict:
    c = {}
    c["P1_self_pair_zero"] = _self_pair_zero(plan, tgp, inp, n_boot, seed)
    # P2: the HUMAN log as the arm: every S_GOAL error is literally 0 and the route-progress ratio literally 1; a TGP equal to the human 4 s pose reads error 0
    human = inp["human"]
    p2 = {"errors": {}, "pass": True}
    if inp["cmd"] is not None:
        hc = strategic_columns(human, human, inp["cmd"])
        for m in ("s_goal_endpoint_error_m", "s_goal_heading_err_rad", "s_goal_lateral_offset_m"):
            v = float(np.nanmax(np.abs(hc[m]))) if np.isfinite(hc[m]).any() else 0.0
            p2["errors"][m] = v
            p2["pass"] &= (v == 0.0)
        r = hc["s_goal_route_progress_token_ratio"]
        r = r[np.isfinite(r)]
        p2["route_progress_ratio_min_max"] = [float(r.min()), float(r.max())] if r.size else None
        p2["pass"] &= bool(r.size == 0 or (r.min() == 1.0 and r.max() == 1.0))
    ht = tgp_columns(human[:, END, :2], human, inp["ego_vel"])
    p2["tgp_err_of_human_pose_max"] = float(np.nanmax(ht["tgp_err_m"]))
    p2["pass"] &= (p2["tgp_err_of_human_pose_max"] == 0.0)
    c["P2_human_analytic"] = p2
    c["P3_same_tokens"] = {"n": len(inp["tokens"]), "pass": len(inp["tokens"]) == len(set(inp["tokens"])) == len(inp["logs"]) == len(human)}
    # P4 mutated pairing: B joined to the wrong tokens must NOT read zero (otherwise P1 cannot detect a broken join)
    n = len(inp["tokens"])
    perm = np.roll(np.arange(n), 1) if n > 1 else None
    m4 = _self_pair_zero(plan, tgp, inp, n_boot, seed, permute=perm) if perm is not None else {"all_zero": True}
    c["P4_shuffled_pairing_reads_nonzero"] = {**m4, "pass": not m4["all_zero"]}
    c["all_pass"] = bool(c["P1_self_pair_zero"]["all_zero"] and c["P2_human_analytic"]["pass"] and c["P3_same_tokens"]["pass"] and c["P4_shuffled_pairing_reads_nonzero"]["pass"])
    return c


# ------------------------------------------------------------------------------------------------------------------------------ CLI
def _j(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inputs", help="navtest_inputs.json.gz (omit: both families read UNAVAILABLE with reason and n)")
    ap.add_argument("--seam-a", required=True); ap.add_argument("--seam-b", required=True)
    ap.add_argument("--name-a"); ap.add_argument("--name-b")
    ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot-refe", type=int, default=10000)
    a = ap.parse_args(argv)
    sa, sb = read_seam(a.seam_a), read_seam(a.seam_b)
    doc = json.load(gzip.open(a.inputs, "rt", encoding="utf-8"))["tokens"] if a.inputs else None
    res = {"_label": a.label, **paired_read(sa, sb, doc, a.name_a, a.name_b, a.n_boot, a.seed, n_boot_refe=a.n_boot_refe)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=_j), encoding="utf-8")
    print("QQS3FAM " + json.dumps({"status": res["status"], "families": res.get("families_reported", []), "unavailable": sorted(res["unavailable"])}) + " QQ")
    return 0 if res["status"].startswith(("OK", "UNAVAILABLE")) else 3


if __name__ == "__main__":
    sys.exit(main())
