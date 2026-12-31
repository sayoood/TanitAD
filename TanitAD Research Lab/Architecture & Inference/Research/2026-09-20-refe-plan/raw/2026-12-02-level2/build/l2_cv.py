#!/usr/bin/env python3
"""LEVEL 2 selection (PREREG_LEVEL2.md section 4.1): `cv5m`, DATA-SCALE section 4.3 UNCHANGED, on the out-of-fold logits `l2_train.py oof` writes.  CPU, numpy.

  * step 0 = C1's OWN cached pick (the reference column; OOF gain(0) = 0 exactly by construction).  Steps > 0: the token's pick = float32 argmax of agg32 on the OWN-FOLD model's logits.
  * the per-log table, the paired log-cluster bootstrap (p5c_read.Boot, 10,000 draws, seed 20260927), the guard on NC/DAC/TTC/EP/C and the eligibility / choice: `safehead_cvm.build_table` /
    `safehead_cvm.decide`, IMPORTED, never re-implemented.  A step is eligible iff CI-lo(gain) > 0 and no guarded sub-score is separated worse; none eligible = NULL-CV (the arm IS C1).
  * the output `cv_select.json` has the DATA-SCALE schema (so `safehead_cvm.recheck` and ds_read's CTRL-CV(e) read it), plus: `strata` (the out-of-sample stratum, DESCRIPTIVE ONLY, never deciding)
    and `step0_recomputed` (CTRL-STEP0: the on-the-fly step-0 logits vs C1's cached logits).
  * CTRL-CV  : folds == sorted-name mod 5 over the pool's logs; counts == the sealed index; chosen == cv5m RECOMPUTED from the table; recorded rule == the REGISTERED rule.
  * CTRL-RED : for the red arm the chosen step must be 0; its no-margin argmax is reported.
  * It writes cv_select.json BEFORE navtest is touched; it never reads a navtest token.

    python l2_cv.py --index <index_l2.csv> --oof-dir <dir with oof_<arm>_step*.npy> --arm s0 --out <new dir>/cv_select_s0.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l2_common as C  # noqa: E402
import numpy as np  # noqa: E402
import safehead_cvm as CVM  # noqa: E402

D = C.D
STEP0_TOL_MEDIAN, STEP0_TOL_AGREE = 0.01, 0.99                   # CTRL-STEP0 / CTRL-REPRO tolerance (PREREG 6: "same tolerance")


def _vals(pool) -> dict:
    return {"pdms": pool.lab["tr_pdms"].astype(np.float64), "nc": pool.lab["tr_nc"], "dac": pool.lab["tr_dac"], "ttc": pool.lab["tr_ttc"], "ep": pool.lab["tr_ep"].astype(np.float64), "c": pool.lab["tr_c"]}


def per_step_block(pool, picks: dict, tok_fold) -> dict:
    """The parent's per-step descriptive block (safehead_train.cv_select), on the pool's TRACKED labels (rebuilt-cache PDMS / EP: they only RANK steps)."""
    n = pool.n
    ar = np.arange(n)
    pdms = pool.lab["tr_pdms"].astype(np.float64)
    safe = (pool.lab["tr_nc"] == 1) & (pool.lab["tr_dac"] == 1) & (pool.lab["tr_ttc"] == 1)
    per = {}
    for s, k in picks.items():
        p = pdms[ar, k]
        per[str(s)] = {"oof_pdms": float(p.mean() * 100), "per_fold_oof_pdms": [float(p[tok_fold == f].mean() * 100) for f in range(C.N_FOLDS)],
                       "oof_safety_miss_rate": float(((~safe[ar, k]) & safe.any(1)).mean()), "oof_ep": float(pool.lab["tr_ep"][ar, k].mean() * 100),
                       "oof_nc": float(pool.lab["tr_nc"][ar, k].mean() * 100), "oof_dac": float(pool.lab["tr_dac"][ar, k].mean() * 100),
                       "oof_ttc": float(pool.lab["tr_ttc"][ar, k].mean() * 100), "oof_c": float(pool.lab["tr_c"][ar, k].mean() * 100),
                       "switch_rate_vs_c1": float((k != pool.pick).mean())}
    return per


def cv_select_from_oof(pool, oof: dict, *, step0_logits=None, rule_arm=None) -> dict:
    """`oof` {step: logits [N,64,6]} for the steps > 0 (and optionally 0).  Step 0 is C1's cached pick.  `step0_logits` [N,64,6] = the ON-THE-FLY step-0 model's OOF logits (CTRL-STEP0 evidence)."""
    n = pool.n
    picks = {0: pool.pick.copy()}
    for s, L in oof.items():
        if int(s) != 0:
            picks[int(s)] = D.select(np.asarray(L, np.float32))
    steps = sorted(picks)
    logs = pool.log
    ulogs = sorted(set(logs.tolist()))
    per = per_step_block(pool, picks, pool.fold)
    ar = np.arange(n)
    pdms = pool.lab["tr_pdms"].astype(np.float64)
    p0 = pdms[ar, picks[0]]
    for s in steps:
        d = pdms[ar, picks[s]] - p0
        per[str(s)]["oof_delta_vs_step0"] = float(d.mean() * 100)
        pl = np.array([d[logs == lg].mean() for lg in ulogs])
        per[str(s)]["descriptive_logs_improved_worsened_of"] = [int((pl > 0).sum()), int((pl < 0).sum()), int(len(ulogs))]
    best = max(per[str(s)]["oof_pdms"] for s in steps)
    nm_argmax = min(s for s in steps if per[str(s)]["oof_pdms"] == best)
    tab = CVM.build_table(logs, picks, _vals(pool))
    rule = CVM.rule_for_arm(rule_arm)
    dec = CVM.decide(tab, steps, rule)
    fold_of = D.cv_folds(ulogs, C.N_FOLDS)
    sel = {"rule": "cv5m (PREREG_DATASCALE 4.3, PREREG_LEVEL2 4.1): step s > 0 is eligible iff CI-lo(OOF gain) > 0 (paired log-cluster bootstrap, p5c_read.Boot, 10,000 draws, seed 20260927, "
                   "95 % percentile) AND no OOF sub-score delta (NC, DAC, TTC, EP, C) has CI-hi < 0; chosen = the eligible step with the largest OOF gain, ties earliest; "
                   "none eligible = step 0 (NULL-CV).  Folds = sorted log name, index mod 5.  The decision is computed from `per_log`.",
           "select": "cv5m", "n_tokens": int(n), "n_logs": len(ulogs), "folds": {str(f): sorted(lg for lg in ulogs if fold_of[lg] == f) for f in range(C.N_FOLDS)},
           "per_step": per, "per_log": tab, "margin_rule": rule, "margin": dec["per_step"], "eligible_steps": dec["eligible_steps"], "chosen_step": int(dec["chosen_step"]),
           "chosen_is_untrained": dec["chosen_step"] == 0, "no_margin_argmax_step": int(nm_argmax), "no_margin_argmax_step_from_table": dec["no_margin_argmax_step_from_table"],
           "evidence": "MEASURED (out-of-fold, tracked labels from the rebuilt metric cache; NOT navtest)"}
    # strata: DESCRIPTIVE ONLY (never deciding).  The out-of-sample stratum (P7 reserve logs, INHERITED) and the in-sample rest, each through the same table/boot.
    strata = {}
    for nm, msk in (("out_of_sample_p7_reserve", pool.oos == 1), ("in_sample", pool.oos == 0)):
        if msk.sum() == 0 or len(set(logs[msk].tolist())) < 2:
            strata[nm] = {"tokens": int(msk.sum()), "note": "too few logs for a log-cluster interval"}
            continue
        sub = {s: k[msk] for s, k in picks.items()}
        sv = {k_: v[msk] for k_, v in _vals(pool).items()}
        st = CVM.build_table(logs[msk], sub, sv)
        sd = CVM.decide(st, steps, rule)
        strata[nm] = {"tokens": int(msk.sum()), "logs": len(set(logs[msk].tolist())), "descriptive_only": True,
                      "per_step": {s: {"gain": v["gain"], "delta": v["delta"], "guard_ok": v["guard_ok"], "eligible_if_it_were_the_pool": v["eligible"]} for s, v in sd["per_step"].items()}}
    sel["strata"] = strata
    if step0_logits is not None:
        L0 = np.asarray(step0_logits, np.float32)
        mx = np.abs(L0 - pool.logits).max(axis=(1, 2))
        agree = float((D.select(L0) == pool.pick).mean())
        sel["step0_recomputed"] = {"argmax_agg32_agreement": agree, "median_max_abs_dlogit": float(np.median(mx)), "p95_max_abs_dlogit": float(np.percentile(mx, 95)),
                                   "pass": bool(agree >= STEP0_TOL_AGREE and float(np.median(mx)) <= STEP0_TOL_MEDIAN)}
    sel["ctrl_step0_gain_zero_exactly"] = bool(per["0"]["oof_delta_vs_step0"] == 0.0 and all(dec["per_step"]["0"]["gain"][k] == 0.0 for k in ("point", "lo", "hi")))
    return sel


def ctrl_cv(sel: dict, pool) -> dict:
    """PREREG 6 CTRL-CV (DATA-SCALE 6, on index_l2): (a) folds == sorted-name mod 5; (b) counts and per-log n == the sealed pool; (e) chosen == cv5m RECOMPUTED, CIs bit-equal, rule == REGISTERED, recorded no-margin
    argmax == the argmax of the per-step OOF PDMS."""
    ulogs = sorted(set(pool.log.tolist()))
    want = D.cv_folds(ulogs, C.N_FOLDS)
    wf = {str(f): sorted(lg for lg in ulogs if want[lg] == f) for f in range(C.N_FOLDS)}
    a_ok = {k: sorted(v) for k, v in sel["folds"].items()} == wf and all(int(pool.fold[pool.log == lg][0]) == want[lg] for lg in ulogs)
    b_ok = (int(sel["n_tokens"]) == pool.n and int(sel["n_logs"]) == len(ulogs) and sorted(sel["per_log"]) == ulogs
            and all(int(sel["per_log"][lg]["n"]) == int((pool.log == lg).sum()) for lg in ulogs))
    rc = CVM.recheck(sel)
    ps = sel["per_step"]
    best = max(v["oof_pdms"] for v in ps.values())
    argmax = min(int(s) for s, v in ps.items() if v["oof_pdms"] == best)
    reg = json.loads(json.dumps(CVM.REGISTERED_RULE))
    e_ok = bool(rc["match"] and rc["ci_bit_equal"] and json.loads(json.dumps(sel["margin_rule"])) == reg and int(sel["no_margin_argmax_step"]) == argmax and sel.get("select") == "cv5m")
    return {"pass": bool(a_ok and b_ok and e_ok), "a_folds_ok": bool(a_ok), "b_counts_ok": bool(b_ok), "e_chosen_equals_cv5m_recomputed": e_ok, "recheck": rc, "chosen_step": int(sel["chosen_step"])}


def ctrl_margin(table: dict, steps) -> dict:
    """CTRL-MARGIN reuse: the REGISTERED rule vs the no-margin regression arm on the SAME table.  Informative on a noise table: registered -> NULL-CV, no-margin -> a step > 0 chosen."""
    reg = CVM.decide(table, steps, CVM.rule_for_arm(None))
    nom = CVM.decide(table, steps, CVM.rule_for_arm("ds_no_margin"))
    return {"registered_chosen": reg["chosen_step"], "no_margin_chosen": nom["chosen_step"], "margin_bites": bool(reg["chosen_step"] == 0 and nom["chosen_step"] != 0)}


def ctrl_red(sel_red: dict) -> dict:
    """PREREG 6 CTRL-RED: L2_red must choose step 0 under cv5m.  The no-margin argmax is reported (a step > 0 there would be the noise the margin exists to stop)."""
    return {"pass": bool(int(sel_red["chosen_step"]) == 0), "chosen_step": int(sel_red["chosen_step"]), "no_margin_argmax_step": int(sel_red["no_margin_argmax_step"])}


def load_oof(oof_dir, arm: str, pool):
    meta = json.load(open(Path(oof_dir) / "oof_meta.json", encoding="utf-8"))
    tok_sha = C.sha256_bytes("\n".join(pool.token.tolist()).encode())
    if meta["tokens_sha256"] != tok_sha or int(meta["n"]) != pool.n:
        raise SystemExit("REFUSED: the OOF tables were written for a different pool (token order sha256 differs from this index_l2)")
    out = {}
    for f in sorted(Path(oof_dir).glob(f"oof_{arm}_step*.npy")):
        out[int(f.stem.split("step")[1])] = np.load(f, mmap_mode="r")
    if not out:
        raise SystemExit(f"REFUSED: no oof_{arm}_step*.npy in {oof_dir}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True)
    ap.add_argument("--oof-dir", required=True)
    ap.add_argument("--arm", required=True, choices=sorted(C.ARMS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    pool = C.Pool(a.index, verify_sha=True)
    oof = load_oof(a.oof_dir, a.arm, pool)
    sel = cv_select_from_oof(pool, {s: np.asarray(v) for s, v in oof.items() if s != 0}, step0_logits=np.asarray(oof[0]) if 0 in oof else None)
    sel["ctrl_cv"] = ctrl_cv(sel, pool)
    if a.arm == "red":
        sel["ctrl_red"] = ctrl_red(sel)
    Path(a.out).write_text(json.dumps(sel, indent=1), encoding="utf-8")
    print("ZZL2_CV", json.dumps({"arm": a.arm, "chosen_step": sel["chosen_step"], "eligible": sel["eligible_steps"], "no_margin_argmax": sel["no_margin_argmax_step"], "ctrl_cv": sel["ctrl_cv"]["pass"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
