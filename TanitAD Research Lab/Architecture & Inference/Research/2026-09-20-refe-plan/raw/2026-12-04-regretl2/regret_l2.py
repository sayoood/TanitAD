"""REGRET-L2 (PREREG_L3SH_L2.md sec 5 item 1; PLAN_REFE_9455 sec 1.2 definition): the oracle-of-64 decomposition of a pick's remaining
regret on the Level 2 navtrain pool into first-worse-term shares NC / DAC / DDC / TTC / EP / C.

Definition (identical to raw/2026-11-26-refe-next/oracle_decomp.py, the script behind the sec 1.2 table):
  per token, oracle j = first argmax of the tracked PDMS over the 64 proposals; regret = pdms[j] - pdms[pick];
  a token with regret > 1e-9 is charged to the FIRST sub-score, in the order nc, dac, ddc, ttc, ep, c, in which the pick is
  worse than proposal j by more than 1e-9.  Safety = nc + dac + ddc + ttc; progress = ep; comfort = c.
Decision read by the card: EP share = regret charged to ep / total regret.  >= 0.25 -> EP-HEAD-L2 is eligible (own card, GPU
decision); below -> the progress lever is closed at this rig and the terms named here hold the remaining gap.

Picks (one of):
  * reference        : C1's own cached pick (pool.pick; Level 2's step-0 column), always reported;
  * --oof-dir/--arm/--step/--cv-select : float32 argmax of agg32 on that OOF table (the Level 2 pick); REFUSES unless the step is
                       Level 2's chosen + eligible step for the arm;
  * --picks-npy      : an [n] int array in canonical pool order (e.g. the L3-SH OOF picks), sha256 recorded.
CPU, numpy, labels are the pool's tracked T1 labels (navtrain).  No navtest file is opened.  DESCRIPTIVE + a log-cluster bootstrap
CI on each share (B = 2000, seed 0) as information; the 25 % decision is on the point, as frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

ORDER = ("nc", "dac", "ddc", "ttc", "ep", "c")
SAFETY = ("nc", "dac", "ddc", "ttc")
TOL = 1e-9
EP_BAR = 0.25
L2_BUILD = os.environ.get("L2_BUILD", "E:/Projects/TanitAD-artifacts/level2/build")


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def decompose(lab: dict, pick: np.ndarray) -> dict:
    """lab: pdms + ORDER keys, each [n,64]; pick: [n] int.  Returns per-token regret [n] and cause [n] (index into ORDER, -1 = no regret,
    len(ORDER) = regret with no worse sub-score, which the PDMS formula makes impossible beyond float rounding)."""
    pd = np.asarray(lab["pdms"], np.float64)
    n = pd.shape[0]
    ar = np.arange(n)
    pick = np.asarray(pick, np.int64)
    j = pd.argmax(1)                                   # first index of the max, as pd.index(m)
    reg = pd[ar, j] - pd[ar, pick]
    cause = np.full(n, -1, np.int64)
    has = reg > TOL
    open_ = has.copy()
    for c, k in enumerate(ORDER):
        v = np.asarray(lab[k], np.float64)
        worse = open_ & (v[ar, pick] < v[ar, j] - TOL)
        cause[worse] = c
        open_ &= ~worse
    cause[open_] = len(ORDER)
    return {"regret": reg, "cause": cause, "oracle": j}


def summarize(d: dict, log: np.ndarray, boot: int = 2000, seed: int = 0) -> dict:
    reg, cause = d["regret"], d["cause"]
    n = len(reg)
    tot = float(reg.sum())
    names = list(ORDER) + ["none"]
    per = {}
    for c, k in enumerate(names):
        m = cause == c
        per[k] = {"tokens": int(m.sum()), "regret_x100": float(100 * reg[m].sum() / n), "share": float(reg[m].sum() / tot) if tot > 0 else 0.0}
    grp = {"safety": SAFETY, "progress": ("ep",), "comfort": ("c",)}
    groups = {g: {"tokens": sum(per[k]["tokens"] for k in ks), "regret_x100": sum(per[k]["regret_x100"] for k in ks),
                  "share": sum(per[k]["share"] for k in ks)} for g, ks in grp.items()}
    # log-cluster bootstrap of the EP share and the safety share (information only)
    ulog, inv = np.unique(log, return_inverse=True)
    L = len(ulog)
    reg_l = np.bincount(inv, weights=reg, minlength=L)
    ep_l = np.bincount(inv, weights=np.where(cause == ORDER.index("ep"), reg, 0.0), minlength=L)
    sf_l = np.bincount(inv, weights=np.where(np.isin(cause, [ORDER.index(k) for k in SAFETY]), reg, 0.0), minlength=L)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, L, size=(boot, L))
    R = reg_l[idx].sum(1)
    ok = R > 0
    ci = lambda num: [float(np.percentile(num[ok] / R[ok], 2.5)), float(np.percentile(num[ok] / R[ok], 97.5))] if ok.any() else [None, None]
    return {"n": n, "logs": int(L), "mean_regret_x100": float(100 * tot / n), "tokens_with_regret": int((reg > TOL).sum()),
            "by_first_worse_term": per, "groups": groups,
            "ep_share": per["ep"]["share"], "ep_share_ci95_logboot": ci(ep_l[idx].sum(1)), "safety_share_ci95_logboot": ci(sf_l[idx].sum(1)),
            "ep_decision": ("EP-HEAD-L2 ELIGIBLE (EP share >= 25 %)" if per["ep"]["share"] >= EP_BAR else "EP LEVER CLOSED at this rig (EP share < 25 %)"),
            "bootstrap": {"B": boot, "seed": seed, "cluster": "log", "note": "information only; the frozen decision is on the point"}}


def pick_pdms_x100(lab, pick):
    pd = np.asarray(lab["pdms"], np.float64)
    return float(100 * pd[np.arange(len(pick)), pick].mean())


def l2_modules():
    for p in (L2_BUILD, os.path.join(L2_BUILD, "_parent", "refe"), os.path.join(L2_BUILD, "_parent", "eval", "p5c")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import l2_common as C
    import l2_cv
    return C, l2_cv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True)
    ap.add_argument("--oof-dir")
    ap.add_argument("--arm", default="s0")
    ap.add_argument("--step", type=int)
    ap.add_argument("--cv-select")
    ap.add_argument("--picks-npy")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    C, l2_cv = l2_modules()
    pool = C.Pool(a.index, verify_sha=True)
    lab = {"pdms": pool.lab["tr_pdms"], **{k: pool.lab["tr_" + k] for k in ORDER}}
    ref = pool.pick.astype(np.int64)
    rep = {"tool": "regret_l2.py", "index_csv": a.index, "index_sha256": sha256_file(a.index), "label": a.label,
           "definition": "PLAN_REFE_9455 sec 1.2 / oracle_decomp.py: first worse term in order nc, dac, ddc, ttc, ep, c; tol 1e-9; oracle = first argmax tracked PDMS",
           "oracle_pdms_x100": float(100 * np.asarray(lab["pdms"], np.float64).max(1).mean()),
           "reference_C1": {"pick_pdms_x100": pick_pdms_x100(lab, ref), **summarize(decompose(lab, ref), pool.log)}}
    picks, src = None, None
    if a.oof_dir:
        if a.step is None or not a.cv_select:
            raise SystemExit("REFUSED: --oof-dir needs --step and --cv-select")
        sel = json.load(open(a.cv_select, encoding="utf-8"))
        if int(sel["chosen_step"]) != a.step or a.step == 0 or a.step not in [int(s) for s in sel["eligible_steps"]]:
            raise SystemExit(f"REFUSED: step {a.step} is not Level 2's chosen+eligible step (chosen {sel['chosen_step']}, eligible {sel['eligible_steps']})")
        oof = l2_cv.load_oof(a.oof_dir, a.arm, pool)
        picks = C.D.select(np.asarray(oof[a.step], np.float32)).astype(np.int64)
        src = {"kind": "level2_oof", "arm": a.arm, "step": a.step, "cv_select_sha256": sha256_file(a.cv_select),
               "oof_file_sha256": sha256_file(os.path.join(a.oof_dir, f"oof_{a.arm}_step{a.step:05d}.npy"))}
    elif a.picks_npy:
        picks = np.load(a.picks_npy, allow_pickle=False).astype(np.int64)
        if picks.shape != (pool.n,) or picks.min() < 0 or picks.max() > 63:
            raise SystemExit(f"REFUSED: picks shape {picks.shape} / range is not [n={pool.n}] in 0..63")
        src = {"kind": "picks_npy", "path": a.picks_npy, "sha256": sha256_file(a.picks_npy)}
    if picks is not None:
        s = summarize(decompose(lab, picks), pool.log)
        rep["arm"] = {"source": src, "pick_pdms_x100": pick_pdms_x100(lab, picks), **s}
        r0 = rep["reference_C1"]
        rep["arm_minus_C1"] = {"pick_pdms_x100": rep["arm"]["pick_pdms_x100"] - r0["pick_pdms_x100"],
                               **{k: s["by_first_worse_term"][k]["regret_x100"] - r0["by_first_worse_term"][k]["regret_x100"] for k in list(ORDER) + ["none"]}}
        rep["card_decision"] = s["ep_decision"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=1)
    w = rep.get("arm", rep["reference_C1"])
    print("ZZREGRET_L2 " + json.dumps({"n": w["n"], "pick_pdms_x100": round(w["pick_pdms_x100"], 3), "mean_regret_x100": round(w["mean_regret_x100"], 3),
                                       "ep_share": round(w["ep_share"], 4), "decision": w["ep_decision"],
                                       "terms_x100": {k: round(v["regret_x100"], 3) for k, v in w["by_first_worse_term"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
