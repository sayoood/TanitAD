#!/usr/bin/env python3
"""SSPOOL R8 paired OOF table (PREREG_SSPOOL.md 4.1 / R8; AMENDMENT_1: the JUDGE is the DB-route `tr_*` of index_l2.csv on the 7,760 real tokens).

    SS_s0 minus L2p_s0 (and SS_red minus L2p_red; SS_s1 minus L2p_s1 when both trained), each arm at ITS OWN chosen step (cv_select_*.json; step 0 = C1's cached pick),
    on the same real tokens, per-token paired, log-cluster bootstrap (p5c_read.Boot: 10,000 draws, seed 20260927, 95 % percentile, over the pool's 107 logs).

⛔ DESCRIPTIVE, NEVER DECIDING (R8).  The CV gate stays against C1.  This file writes NO outcome and no pass / fail on a bar; it prints the table BEFORE the navtest seam runs.
Printed beside the pooled delta (all descriptive): the six sub-score deltas, the switch counts vs C1, the section 2.5 strata (n and CI each; a stratum with < 500 tokens or < 12 logs is tagged
TOO-SMALL-TO-CARRY-A-CLAIM: a display rule of this tool, not a card bar), REGRET-L2's first-worse-term shares on both OOF picks (feeds section 9), and, with --d-dev-pool, D_dev's POOL form
(|pooled OOF tr_pdms(L2p_s0 at its step) - pooled OOF tr_pdms(L2_s0 at its step)| x 100, card 5).

REFUSES (rc 2) and writes nothing when:  the judge index holds a SimScale row (train-only rule) | an OOF's oof_meta.json `n` or `tokens_sha256` is not THIS pool's (a row-misaligned or SimScale-contaminated OOF) |
the two OOFs of a pair have different token shas (CTRL-OOFREAL) | an OOF file is not [n,64,6] finite float | a cv_select is for another pool, or names a chosen step > 0 that is not eligible, or its step file is absent.

    python ssp_oof_paired.py --index index_l2.csv --pair s0 SS_DIR s0 SS_CV L2P_DIR s0 L2P_CV [--pair red ...] [--union-index index_ss.csv]
           [--d-dev-pool L2P_DIR s0 L2P_CV L2_DIR s0 L2_CV] [--expect-index-sha-prefix 55b07a8e] --out-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import ssp_read_common as RC
import ssp_regret as RG

C, S, D = RC.C, RC.S, RC.D
MIN_STRATUM_TOKENS, MIN_STRATUM_LOGS = 500, 12


class Refused(Exception):
    pass


def load_arm(pool, oof_dir, arm: str, cv_path, label: str) -> dict:
    """One arm's picks at its chosen step, with every refusal of the module doc.  -> dict(label, step, picks, ...)."""
    meta_p = Path(oof_dir) / "oof_meta.json"
    if not meta_p.is_file():
        raise Refused(f"{label}: {meta_p} absent")
    meta = json.load(open(meta_p, encoding="utf-8"))
    want = RC.pool_token_sha(pool)
    if int(meta.get("n", -1)) != pool.n:
        raise Refused(f"{label}: oof_meta n={meta.get('n')} but the judge pool has {pool.n} tokens (a SimScale-contaminated or truncated OOF)")
    if meta.get("tokens_sha256") != want:
        raise Refused(f"{label}: oof_meta tokens_sha256 {str(meta.get('tokens_sha256'))[:12]} != the judge pool's {want[:12]} (a row-misaligned OOF or another pool)")
    if arm not in meta.get("arms", [arm]):
        raise Refused(f"{label}: arm {arm!r} not in oof_meta arms {meta.get('arms')}")
    cv = json.load(open(cv_path, encoding="utf-8"))
    if int(cv.get("n_tokens", -1)) != pool.n:
        raise Refused(f"{label}: cv_select n_tokens={cv.get('n_tokens')} != {pool.n} (cv_select of another pool)")
    ulogs = sorted(set(pool.log.tolist()))
    if "per_log" in cv and sorted(cv["per_log"]) != ulogs:
        raise Refused(f"{label}: cv_select per_log keys are not this pool's {len(ulogs)} logs")
    step = int(cv["chosen_step"])
    if step > 0 and step not in [int(s) for s in cv.get("eligible_steps", [])]:
        raise Refused(f"{label}: cv_select chose step {step} but it is not in eligible_steps {cv.get('eligible_steps')} (a NULL-CV arm is step 0)")
    if step == 0:
        picks, f_sha = pool.pick.astype(np.int64).copy(), None            # step 0 = C1's own cached pick (l2_cv.cv_select_from_oof)
    else:
        f = Path(oof_dir) / f"oof_{arm}_step{step:05d}.npy"
        if not f.is_file():
            raise Refused(f"{label}: chosen step {step} has no file {f}")
        z = np.load(f, mmap_mode="r")
        if z.shape != (pool.n, C.N_PROP, C.N_OUT) or z.dtype != np.float32:
            raise Refused(f"{label}: {f.name} is {z.dtype}{tuple(z.shape)}, want float32{(pool.n, C.N_PROP, C.N_OUT)}")
        z = np.asarray(z)
        if not np.isfinite(z).all():
            raise Refused(f"{label}: {f.name} holds non-finite logits")
        picks, f_sha = RC.pick_of(z), RC.sha256_file(f)
    return {"label": label, "oof_dir": str(oof_dir), "arm": arm, "cv_select": str(cv_path), "cv_select_sha256": RC.sha256_file(cv_path), "step": step, "eligible_steps": cv.get("eligible_steps", []),
            "picks": picks, "oof_file_sha256": f_sha, "tokens_sha256": meta["tokens_sha256"], "oof_meta_n": int(meta["n"])}


def vals(pool) -> dict:
    return {"pdms": pool.lab["tr_pdms"].astype(np.float64), **{m: pool.lab["tr_" + m].astype(np.float64) for m in RC.SUBS}}


def at_pick(V: dict, picks) -> dict:
    ar = np.arange(len(picks))
    return {m: V[m][ar, picks] * 100.0 for m in V}


def stratum_masks(pool, union_logs) -> dict:
    m = {"in_sample_for_C1 (oos==0)": pool.oos == 0, "oos_for_C1 (oos==1, P7 reserve)": pool.oos == 1}
    if union_logs is not None:
        has = np.array([lg in union_logs for lg in pool.log])
        m["base_log_also_has_SimScale_rows"] = has
        m["base_log_has_no_SimScale_rows"] = ~has
    return m


def paired_block(pool, bt, V, a: dict, b: dict, union_logs=None) -> dict:
    """arm a minus arm b: pooled PDMS and the six sub-scores x 100, switch counts, strata, REGRET-L2 shares of both picks.  Descriptive."""
    La, Lb = at_pick(V, a["picks"]), at_pick(V, b["picks"])
    out = {"a": a["label"], "b": b["label"], "a_step": a["step"], "b_step": b["step"], "n_tokens": int(pool.n), "n_logs": int(bt.L),
           "level_a": {m: bt.ci(La[m]) for m in V}, "level_b": {m: bt.ci(Lb[m]) for m in V},
           "delta_a_minus_b": {m: bt.ci(La[m] - Lb[m]) for m in V},
           "n_picks_differ": int((a["picks"] != b["picks"]).sum()), "n_a_switched_vs_c1": int((a["picks"] != pool.pick).sum()), "n_b_switched_vs_c1": int((b["picks"] != pool.pick).sum())}
    out["delta_separated"] = bool(RC.sep(out["delta_a_minus_b"]["pdms"]))
    strata = {}
    for nm, msk in stratum_masks(pool, union_logs).items():
        n_, nl = int(msk.sum()), len(set(pool.log[msk].tolist()))
        row = {"tokens": n_, "logs": nl}
        if n_ == 0 or nl < 2:
            row["note"] = "too few logs for a log-cluster interval"
        else:
            sb = RC.R.Boot(pool.log[msk].tolist())
            row["delta_pdms_a_minus_b"] = sb.ci(La["pdms"][msk] - Lb["pdms"][msk])
        if n_ < MIN_STRATUM_TOKENS or nl < MIN_STRATUM_LOGS:
            row["tag"] = "TOO-SMALL-TO-CARRY-A-CLAIM (display rule of this tool, never deciding)"
        strata[nm] = row
    out["strata"] = strata
    lab = {"pdms": pool.lab["tr_pdms"], **{k: pool.lab["tr_" + k] for k in RG.ORDER}}
    out["regret_l2"] = {"a": RG.pool_regret(lab, a["picks"], pool.log), "b": RG.pool_regret(lab, b["picks"], pool.log), "reference_C1": RG.pool_regret(lab, pool.pick, pool.log)}
    out["t_pool_form"] = {**RG.t_clause(lab, b["picks"], a["picks"], pool.log, boot=bt),
                          "note": "POOL form of clause T (comparator = b, arm = a, judge labels, 107-log bootstrap): printed beside the navtest T and feeds PREREG_SSPOOL 9 rule 2 (D_ttc CI-hi < 0); it does NOT decide T (R6)"}
    return out


def d_dev_pool(pool, V, l2p: dict, l2: dict) -> dict:
    """card 5: D_dev's POOL form, |OOF pdms(L2p_s0) - OOF pdms(L2_s0)| x 100, each at its own chosen step (step 0 = C1's pick)."""
    ar = np.arange(pool.n)
    pa = float(V["pdms"][ar, l2p["picks"]].mean() * 100)
    pb = float(V["pdms"][ar, l2["picks"]].mean() * 100)
    return {"form": "pool (OOF tr_pdms x 100)", "L2p_s0_step": l2p["step"], "L2_s0_step": l2["step"], "oof_pdms_L2p_s0": pa, "oof_pdms_L2_s0": pb, "D_dev_pool": abs(pa - pb),
            "note": "device plus nondeterminism, NOT seeds: same recipe, same seed, different device (card 5). If L2_s0 chose step 0 its value is C1's cached pick."}


def run(index, pairs, out_dir, union_index=None, d_dev=None, expect_prefix=None) -> dict:
    rows = S.read_index(index)
    if sum(S.is_ss(r_) for r_ in rows):
        raise Refused("judge index holds SimScale row(s): SimScale rows only ever train (card 2.3); the judge reads real tokens only")
    if expect_prefix and not RC.sha256_file(index).startswith(expect_prefix):
        raise Refused(f"judge index sha256 {RC.sha256_file(index)[:12]} does not start with the card's {expect_prefix}")
    pool = C.Pool(index, verify_sha=True)
    union_logs = None
    if union_index:
        union_logs = {r_["log"] for r_ in S.read_index(union_index) if S.is_ss(r_)}
    bt = RC.R.Boot(pool.log.tolist())
    V = vals(pool)
    res = {"tool": "ssp_oof_paired.py", "status": "DESCRIPTIVE, NEVER DECIDING (R8): the CV gate stays against C1", "card": "PREREG_SSPOOL 4.1 / R8 + AMENDMENT_1 (judge = DB-route tr_* of index_l2.csv)",
           "judge_index": str(index), "judge_index_sha256": RC.sha256_file(index), "n_tokens": int(pool.n), "n_logs": int(bt.L), "tokens_sha256": RC.pool_token_sha(pool),
           "estimator": f"paired log-cluster bootstrap, {RC.N_BOOT} draws, seed {RC.SEED}, 95 % percentile (p5c_read.Boot); answers 'another draw of LOGS' only, blind to training and device variance",
           "units": "PDMS and sub-scores x 100", "pairs": {}}
    arms_loaded = {}
    for name, ssd, ssa, sscv, l2d, l2a, l2cv in pairs:
        a = load_arm(pool, ssd, ssa, sscv, f"SS_{name}")
        b = load_arm(pool, l2d, l2a, l2cv, f"L2p_{name}")
        if a["tokens_sha256"] != b["tokens_sha256"]:
            raise Refused(f"CTRL-OOFREAL: the SS and L2p OOFs of pair {name!r} do not score the same tokens in the same order")
        blk = paired_block(pool, bt, V, a, b, union_logs)
        blk["provenance"] = {x["label"]: {k: x[k] for k in ("oof_dir", "arm", "cv_select", "cv_select_sha256", "step", "eligible_steps", "oof_file_sha256", "tokens_sha256")} for x in (a, b)}
        blk["CTRL-OOFREAL"] = RC.ctrl(True, tokens_sha256=a["tokens_sha256"])
        res["pairs"][name] = blk
        arms_loaded[f"SS_{name}"], arms_loaded[f"L2p_{name}"] = a, b
    if d_dev:
        l2pd, l2pa, l2pcv, l2d, l2a, l2cv = d_dev
        res["d_dev_pool"] = d_dev_pool(pool, V, load_arm(pool, l2pd, l2pa, l2pcv, "L2p_s0 (D_dev)"), load_arm(pool, l2d, l2a, l2cv, "L2_s0 (D_dev)"))
    od = Path(out_dir)
    RC.jdump(res, od / "oof_paired.json")
    L = [f"SSPOOL R8 PAIRED OOF TABLE  [{res['status']}]", f"judge: {index} (sha {res['judge_index_sha256'][:12]}), {pool.n} real tokens, {bt.L} logs; {res['estimator']}"]
    for name, blk in res["pairs"].items():
        L.append(f"\n== SS_{name} (step {blk['a_step']}) minus L2p_{name} (step {blk['b_step']}) ==")
        L.append(f"  PDMS level  SS {RC.fmtl(blk['level_a']['pdms'])}   L2p {RC.fmtl(blk['level_b']['pdms'])}")
        L.append(f"  PDMS delta  {RC.fmt(blk['delta_a_minus_b']['pdms'])}   {'SEPARATED' if blk['delta_separated'] else 'not separated'} (descriptive only)   picks differ on {blk['n_picks_differ']} tokens")
        L.append("  sub-score deltas  " + "  ".join(f"{m.upper()} {RC.fmt(blk['delta_a_minus_b'][m])}" for m in RC.SUBS))
        for nm, row in blk["strata"].items():
            L.append(f"  stratum {nm}: n={row['tokens']} logs={row['logs']} " + (RC.fmt(row["delta_pdms_a_minus_b"]) if "delta_pdms_a_minus_b" in row else row.get("note", "")) + (f"  [{row['tag']}]" if "tag" in row else ""))
        ra, rb = blk["regret_l2"]["a"], blk["regret_l2"]["b"]
        L.append(f"  REGRET-L2 (pool OOF picks): SS regret {ra['mean_regret_x100']:.3f} (EP share {ra['ep_share']:.3f})  L2p {rb['mean_regret_x100']:.3f} (EP share {rb['ep_share']:.3f})")
    if "d_dev_pool" in res:
        d = res["d_dev_pool"]
        L.append(f"\nD_dev (POOL form) = {d['D_dev_pool']:.4f}  (L2p_s0@{d['L2p_s0_step']} {d['oof_pdms_L2p_s0']:.4f} vs L2_s0@{d['L2_s0_step']} {d['oof_pdms_L2_s0']:.4f})")
    L.append("\nDESCRIPTIVE, NEVER DECIDING (R8). No outcome, no bar.")
    (od / "oof_paired.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True, help="the JUDGE index: index_l2.csv (DB-route labels)")
    ap.add_argument("--pair", nargs=7, action="append", required=True, metavar=("NAME", "SS_OOF_DIR", "SS_ARM", "SS_CV", "L2P_OOF_DIR", "L2P_ARM", "L2P_CV"))
    ap.add_argument("--union-index", default=None, help="index_ss.csv, only to know which real logs also have SimScale rows (section 2.5 strata)")
    ap.add_argument("--d-dev-pool", nargs=6, default=None, metavar=("L2P_OOF_DIR", "L2P_ARM", "L2P_CV", "L2_OOF_DIR", "L2_ARM", "L2_CV"))
    ap.add_argument("--expect-index-sha-prefix", default=None)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    try:
        res = run(a.index, a.pair, a.out_dir, a.union_index, a.d_dev_pool, a.expect_index_sha_prefix)
    except (Refused, S.D.ContractError, ValueError, AssertionError) as e:
        print("ZZSSP_OOFPAIRED REFUSED:", e)
        return 2
    print("ZZSSP_OOFPAIRED", json.dumps({n: {"delta_pdms": round(b["delta_a_minus_b"]["pdms"]["point"], 4), "lo": round(b["delta_a_minus_b"]["pdms"]["lo"], 4), "hi": round(b["delta_a_minus_b"]["pdms"]["hi"], 4)}
                                         for n, b in res["pairs"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
