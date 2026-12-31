"""L7-NS-3: 5-fold log-level cross-validation of L7-NS-2's train-bank re-ranker inside A1's pool (PREREG_L7NS3_BANKCV.md, sealed 653adb11).

CPU only. Reuses L7-NS-2's loader (`_load_side`), features (`build_X32`), fit (`fit_predict_multi`, HGB_PARAMS) and L7-NS-0's pick rule unchanged.
usage: python l7ns3_bankcv.py --bank-fan F --bank-q Q --bank-scores DIR --bank-tokens TRAINBANK_TOKENS.json --navsim-ci navsim_ci.py --prereg P --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
X2POD = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(X2POD, "l7ns2_build", "code"))
import l7ns2_rerank as R2  # noqa: E402  (L7-NS-2 kit, unedited)

R0, FH = R2.R0, R2.FH
N_CAND = R2.N_CAND
K_FOLDS = 5
TRAIN_SEEDS = (0, 1)
PREREG_SHA256 = "653adb1133330ab84dde15879243ad42855f4d3af01cc191ff13216ced82ba81"
BAR_G = 1.0
NONE_G = 0.5


def md5_file(p: str) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fold_of_tokens(log_names: list, token_logs: list) -> np.ndarray:
    rank = {str(l): i for i, l in enumerate(log_names)}
    return np.asarray([rank[str(l)] % K_FOLDS for l in token_logs], np.int64)


def cv_picks(X, pdms, ss, fold, seed: int, permute: bool = False, log=print) -> np.ndarray:
    n = pdms.shape[0]
    pick = np.full(n, -1, np.int64)
    for k in range(K_FOLDS):
        te = np.flatnonzero(fold == k)
        tr = np.flatnonzero(fold != k)
        assert te.size and tr.size and np.intersect1d(te, tr).size == 0
        Xtr, ytr = R2.train_rows(X, pdms, tr)
        if permute:
            ytr = np.random.default_rng(0).permutation(ytr)
        Xte, _ = R2.train_rows(X, pdms, te)
        t0 = time.time()
        pred = R2.fit_predict_multi(Xtr, ytr, [Xte], seed)[0].reshape(-1, N_CAND)
        pick[te] = R0.pick_from_pred(pred, ss[te])
        del Xtr, ytr, Xte, pred
        log(f"seed {seed}{' MUT' if permute else ''} fold {k}: fit {tr.size} tokens, predict {te.size}, {time.time() - t0:.0f} s")
    assert (pick >= 0).all()
    return pick


def g_stats(pdms, pick, sel, logs, ci) -> dict:
    gp = R0.gap100(pdms, pick, sel)
    bs = FH.bootstrap_H(gp, logs, ci)
    return {"G": float(gp.mean()), "lo": bs.get("lo"), "hi": bs.get("hi"), "interval_status": bs.get("status"),
            "n_clusters": bs.get("n_clusters"), "frac_pick_ne_own": float((pick != sel).mean())}


def draw(g: dict) -> dict:
    G = [g[s]["G"] for s in TRAIN_SEEDS]
    lo = [g[s]["lo"] for s in TRAIN_SEEDS]
    F = abs(G[0] - G[1])
    if all(x >= BAR_G for x in G) and all(v is not None and v > 0 for v in lo) and min(G) > 2 * F:
        o = "IN-POOL TRANSFER"
    elif all(x < NONE_G for x in G) or any(x <= 0 for x in G):
        o = "NO TRANSFER"
    else:
        o = "PARTIAL"
    return {"outcome": o, "F_train": F, "G": G, "lo": lo}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--bank-fan", "--bank-q", "--bank-scores", "--bank-tokens", "--navsim-ci", "--prereg", "--out"):
        ap.add_argument(a, required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    def log(s):
        print(f"[{time.time() - t_start:7.1f}s] {s}", flush=True)

    psha = hashlib.sha256(open(args.prereg, "rb").read()).hexdigest()
    if psha != PREREG_SHA256:
        raise SystemExit(f"REFUSED: prereg sha256 {psha} != sealed {PREREG_SHA256}")
    bank_doc = json.load(open(args.bank_tokens, encoding="utf-8"))
    token_log = {str(k): v for k, v in bank_doc["token_log"].items()}
    log_names = [str(x) for x in bank_doc["log_names"]]
    R0._ensure_taniteval_importable(args.navsim_ci)
    ci = FH.load_navsim_ci(args.navsim_ci)
    bank = R2._load_side(args.bank_fan, args.bank_q, args.bank_scores, token_log, False, "bank")
    assert bank["qtok"] == bank["tokens"], "q tokens != fan tokens"
    pdms, sel, ss, logs = bank["pdms"], bank["sel"], bank["ss"], bank["logs"]
    n = len(bank["tokens"])
    log(f"loaded bank: {n} tokens, {len(set(logs))} logs")
    X, names = R2.build_X32(bank["fan"], bank["q"])
    assert len(names) == R2.N_FEATURES, (len(names), R2.N_FEATURES)
    log(f"features {X.shape}")
    fold = fold_of_tokens(log_names, logs)

    res = {"prereg": "PREREG_L7NS3_BANKCV.md", "prereg_sha256": psha, "k_folds": K_FOLDS, "fold_rule": "rank in TRAINBANK_TOKENS.json log_names mod 5",
           "hgb_params": dict(R0.HGB_PARAMS, random_state="<training seed>"), "n_features": len(names),
           "tier": "T1-family NAVSIM v1.1 PDMS, non-reactive open loop, on navtrain TRAIN tokens (A1's pool); a diagnostic of the scorer, not a driving number",
           "estimator": "navsim log-cluster bootstrap over the 200 bank logs (B 2000, seed 0, single stage): 'would another draw of bank LOGS say this'; "
                        "blind to training, inference and bank-draw variance (H-ESTIM-SEED-1)",
           "families": {f: {"status": "UNAVAILABLE", "n": n, "reason": "out-of-fold picks on A1's training tokens decide only the next lever (prereg sec. 5); "
                            "L7-NS-3B, if reached, reports all four on navtest"} for f in ("LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC")}}
    # ---- controls before any fit
    ctl = {}
    fold_logs = {k: sorted(set(l for l, f in zip(logs, fold) if f == k)) for k in range(K_FOLDS)}
    all_l = [l for k in range(K_FOLDS) for l in fold_logs[k]]
    ctl["F1_fold_disjoint"] = {"pass": bool(len(all_l) == len(set(all_l)) == len(set(logs)) == 200 and set(all_l) == set(log_names)),
                               "logs_per_fold": [len(fold_logs[k]) for k in range(K_FOLDS)],
                               "tokens_per_fold": [int((fold == k).sum()) for k in range(K_FOLDS)]}
    c1 = R0.gap100(pdms, sel, sel)
    ctl["C1_identity"] = {"pass": bool(float(c1.mean()) == 0.0 and float(np.abs(c1).max()) == 0.0), "G": float(c1.mean())}
    sc = sorted(os.listdir(args.bank_scores))
    ctl["INPUT_identity"] = {"pass": bool(n == 5000 and len(set(logs)) == 200), "n_tokens": n, "n_logs": len(set(logs)),
                             "md5_bank_fan": md5_file(args.bank_fan), "md5_bank_q": md5_file(args.bank_q),
                             "sha256_scores_listing": hashlib.sha256("\n".join(sc).encode()).hexdigest(), "n_score_files": len(sc)}
    ar = np.arange(n)
    _, orc, _ = FH.own_and_oracle(pdms, sel)
    res["beside"] = {"H_bank": float(100.0 * (orc - pdms[ar, sel]).mean()), "own_pdms_x100": float(100.0 * pdms[ar, sel].mean())}
    log(f"controls F1 {ctl['F1_fold_disjoint']['pass']} C1 {ctl['C1_identity']['pass']} INPUT {ctl['INPUT_identity']['pass']}; H_bank {res['beside']['H_bank']:.3f}")
    # ---- deliberate regression first (a broken pipeline must show before the real numbers)
    pick_m = cv_picks(X, pdms, ss, fold, 0, permute=True, log=log)
    gm = g_stats(pdms, pick_m, sel, logs, ci)
    ctl["MUT_permuted_target"] = {"pass": bool(gm["G"] < 0 and gm["hi"] is not None and gm["hi"] < 0), **gm}
    log(f"MUT G {gm['G']:+.3f} [{gm['lo']}, {gm['hi']}]")
    # ---- the two training seeds
    g = {}
    picks = {}
    for s in TRAIN_SEEDS:
        picks[s] = cv_picks(X, pdms, ss, fold, s, log=log)
        g[s] = g_stats(pdms, picks[s], sel, logs, ci)
        g[s]["captured_share_G_over_H"] = g[s]["G"] / res["beside"]["H_bank"]
        log(f"seed {s}: G_cv {g[s]['G']:+.3f} [{g[s]['lo']}, {g[s]['hi']}] picks changed {g[s]['frac_pick_ne_own']:.3f}")
    res["cells"] = {f"train{s}": g[s] for s in TRAIN_SEEDS}
    res["controls"] = ctl
    failing = [k for k, v in ctl.items() if not v.get("pass")]
    res["failing_controls"] = failing
    d = draw(g)
    res["outcome_if_controls_pass"] = d["outcome"]
    res["outcome"] = d["outcome"] if not failing else "NOT DRAWN (control failed)"
    res["F_train"] = d["F_train"]
    res["wall_s"] = time.time() - t_start
    np.savez(os.path.join(args.out, "cv_picks.npz"), token=np.asarray(bank["tokens"]), sel=sel, fold=fold,
             pick_train0=picks[0], pick_train1=picks[1], pick_mut=pick_m)
    with open(os.path.join(args.out, "L7NS3_VERDICT.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(f"ZZL7NS3 outcome={res['outcome']} G0={g[0]['G']:+.3f} [{g[0]['lo']:+.3f},{g[0]['hi']:+.3f}] G1={g[1]['G']:+.3f} "
          f"[{g[1]['lo']:+.3f},{g[1]['hi']:+.3f}] F_train={d['F_train']:.3f} MUT={gm['G']:+.3f} failing={failing}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
