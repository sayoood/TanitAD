#!/usr/bin/env python3
"""l7ns4_train_a -- L7-NS-4 Stage A trainer (PREREG_L7NS4_TRAINHEAD.md sec. 6.1, 7).  CPU.  NOT to be run before the card is sealed and the gate token exists.

    python l7ns4_train_a.py --arm a-sub --seed 0 --k-pick 16 --k-train 32 --m-grid 0,0.02,0.05 --w-nc 1 --w-dac 1 --w-ttc 1 --w-c 1 --w-ep 1 --w-ddc 1 --gamma 2 \
        --lr 1e-3 --wd 0.01 --batch-tokens 32 --epochs 40 --saved-epochs 0,5,10,20,40 --hidden1 512 --hidden2 256 --dropout 0.1 --rank-key sel_score_v3 \
        --bank-fan F --bank-q Q --bank-scores DIR --bank-tokens TRAINBANK_TOKENS.json --navsim-ci navsim_ci.py --out DIR [--token PASS_TOKEN.json]

Every lever flag is REQUIRED (no enabling default exists, so a lever missing from the argv is an argparse error, not a silent 0).  Nested CV: outer 5 folds (L7-NS-3's
fold rule) x inner 4 log folds choose the (epoch, m) cell by the sec. 7 rule; the outer fold is predicted by the model refit on its 4 folds at that cell.  The full-bank
model for the held-out sample takes the cell the same rule picks over the 5 outer folds' OOF table.  Writes models/, oof_nested.npz, cv_select.json, run_record.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import l7ns4_data as D  # noqa: E402
import l7ns4_head as H  # noqa: E402
import l7ns4_stats as ST  # noqa: E402

RED_SEED = 20261204
LEVERS = ("arm", "seed", "k-pick", "k-train", "m-grid", "w-nc", "w-dac", "w-ttc", "w-c", "w-ep", "w-ddc", "gamma", "lr", "wd", "batch-tokens", "epochs", "saved-epochs",
          "hidden1", "hidden2", "dropout", "rank-key")
PATHS = ("bank-fan", "bank-q", "bank-scores", "bank-tokens", "navsim-ci", "out")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in LEVERS + PATHS:
        ap.add_argument("--" + a, required=True)
    ap.add_argument("--token", default="", help="launch-gate PASS token (the runner l7ns4_gate refuses a trainer start without a matching one)")
    ap.add_argument("--max-tokens", default="0", help="smoke only: first N tokens of the bank (0 = all)")
    return ap


def cfg_from_args(a) -> H.HeadCfg:
    f = lambda s: [float(x) for x in str(s).split(",")]  # noqa: E731
    return H.HeadCfg.from_dict(dict(
        arm=a.arm, seed=int(a.seed), k_pick=int(a.k_pick), k_train=int(a.k_train), m_grid=[float(x) if x != "inf" else float("inf") for x in str(a.m_grid).split(",")],
        w_nc=float(a.w_nc), w_dac=float(a.w_dac), w_ttc=float(a.w_ttc), w_c=float(a.w_c), w_ep=float(a.w_ep), w_ddc=float(a.w_ddc), gamma=float(a.gamma),
        lr=float(a.lr), wd=float(a.wd), batch_tokens=int(a.batch_tokens), epochs=int(a.epochs), saved_epochs=[int(x) for x in str(a.saved_epochs).split(",")],
        hidden1=int(a.hidden1), hidden2=int(a.hidden2), dropout=float(a.dropout), rank_key=a.rank_key))


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fit_predict(cfg, X, Ytr, valid, fit_ix, pred_ix, seed) -> dict:
    """Fit on tokens ``fit_ix``; return {epoch: S [len(pred_ix), K_train]} at every saved epoch > 0 (and 0 if saved)."""
    saved = H.fit_head(cfg, X[fit_ix], Ytr[fit_ix], valid[fit_ix], seed)
    out = {}
    for e, st in saved.items():
        out[e] = H.scores_from_probs(cfg, H.predict_probs(H.build_model(cfg, st), X[pred_ix]))
    return out, saved


def run_cv(cfg: H.HeadCfg, X, Ytr, Ytrue, valid, own_pos, fold, logs, ci, log=print) -> dict:
    """The nested CV.  X [T,Kt,F]; Ytr = training labels (permuted for a-red); Ytrue = TRUE labels of the same top-Kt candidates (selection / reads).
    Returns nested picks (positions), the outer OOF score tables, the per-fold chosen cells, the full-bank cell and its table."""
    T, Kt = valid.shape
    kp = cfg.k_pick
    epochs_sel = [e for e in cfg.saved_epochs if e > 0]
    S_outer = {e: np.zeros((T, Kt), np.float64) for e in cfg.saved_epochs}
    pos_nested = own_pos.copy()
    cells = {}
    ar = np.arange(T)
    for k in range(D.K_FOLDS):
        te = np.flatnonzero(fold == k)
        tr = np.flatnonzero(fold != k)
        assert te.size and tr.size and np.intersect1d(te, tr).size == 0
        inner = D.inner_folds([logs[i] for i in tr], 4)
        S_in = {e: np.zeros((len(tr), Kt), np.float64) for e in cfg.saved_epochs}
        for j in range(4):
            fit_ix, pr_ix = tr[inner != j], tr[inner == j]
            Sj, _ = fit_predict(cfg, X, Ytr, valid, fit_ix, pr_ix, cfg.seed * 1000 + 10 * k + j)
            for e in Sj:
                S_in[e][inner == j] = Sj[e]
        sub = {e: S_in[e][:, :kp] for e in epochs_sel}
        cell, table = ST.select_cell(sub, valid[tr][:, :kp], Ytrue[tr][:, :kp], own_pos[tr], [logs[i] for i in tr], ci, cfg.m_grid, epochs_sel)
        So, _ = fit_predict(cfg, X, Ytr, valid, tr, te, cfg.seed * 1000 + 10 * k + 9)
        for e in So:
            S_outer[e][te] = So[e]
        if cell is not None:
            pos_nested[te] = H.pick_positions(So[cell[0]][:, :kp], valid[te][:, :kp], cell[1], own_pos[te])
        cells[k] = {"cell": cell, "n_eligible": int(sum(c["eligible"] for c in table)), "inner_table": table}
        log(f"outer fold {k}: inner-selected cell {cell}, eligible {cells[k]['n_eligible']}/{len(table)}")
    sub = {e: S_outer[e][:, :kp] for e in epochs_sel}
    full_cell, full_table = ST.select_cell(sub, valid[:, :kp], Ytrue[:, :kp], own_pos, logs, ci, cfg.m_grid, epochs_sel)
    return {"pos_nested": pos_nested, "S_outer": S_outer, "cells": cells, "full_cell": full_cell, "full_table": full_table}


def load_bank(a, cfg: H.HeadCfg) -> dict:
    R2, FH = D.kit()
    bank_doc = json.load(open(a.bank_tokens, encoding="utf-8"))
    token_log = {str(k): v for k, v in bank_doc["token_log"].items()}
    side = R2._load_side(a.bank_fan, a.bank_q, a.bank_scores, token_log, False, "bank")
    assert side["qtok"] == side["tokens"], "q tokens != fan tokens"
    fan = side["fan"]
    keep = D.e9_survivors(fan)
    rank = np.asarray(fan[cfg.rank_key], np.float64)
    idx, valid = D.topk_indices(rank, keep, cfg.k_train)
    sel = np.asarray(fan["sel_idx"], np.int64)
    hit = idx == sel[:, None]
    if not hit[:, :cfg.k_pick].any(1).all():
        raise SystemExit(f"REFUSED: A1's own pick is outside the top-{cfg.k_pick} by {cfg.rank_key} on {int((~hit[:, :cfg.k_pick].any(1)).sum())} tokens")
    own_pos = hit.argmax(1)
    L = D.labels_array(side["sub"])
    return {"side": side, "fan": fan, "q": side["q"], "idx": idx, "valid": valid, "sel": sel, "own_pos": own_pos, "L": L, "logs": side["logs"], "tokens": side["tokens"],
            "log_names": [str(x) for x in bank_doc["log_names"]], "FH": FH, "R2": R2}


def prepare(a, cfg: H.HeadCfg, nmax: int = 0) -> dict:
    """Load + build everything a fit needs (shared with the launch gate's G-LIVE / G-CLOCK smoke on the first ``nmax`` tokens)."""
    B = load_bank(a, cfg)
    B["R2"].R0._ensure_taniteval_importable(a.navsim_ci)
    ci = B["FH"].load_navsim_ci(a.navsim_ci)
    sl = slice(0, nmax) if nmax else slice(None)
    T = len(B["tokens"][sl])
    idx, valid, own_pos, L = B["idx"][sl], B["valid"][sl], B["own_pos"][sl], B["L"][sl]
    logs = list(B["logs"][sl])
    fold = D.fold_of_logs(B["log_names"], logs)
    D.assert_fold_disjoint(fold, logs)
    fan_sl = {k: np.asarray(v)[sl] for k, v in B["fan"].items() if k not in ("arm", "n_candidates")}
    X = D.build_features_topk(fan_sl, B["q"][sl], idx)
    Ytrue = D.gather(L, idx)
    if cfg.arm == "a-red":
        perm = D.sattolo(T, RED_SEED)
        assert (perm != np.arange(T)).all()
        Ytr = D.gather(L[perm], idx)
    else:
        Ytr = Ytrue
    return dict(B=B, ci=ci, T=T, idx=idx, valid=valid, own_pos=own_pos, L=L, logs=logs, fold=fold, X=X, Ytrue=Ytrue, Ytr=Ytr, sl=sl, fan_sl=fan_sl)


def enforce_token(argv: list, a) -> None:
    """A trainer started without a matching gate token refuses (BUILD_PLAN sec. 4).  The smoke bypass needs BOTH the env var AND --max-tokens > 0, and a run record
    without a token is refused by the reader, so a bypassed run can never be read."""
    if os.environ.get("L7NS4_GATE_SMOKE") == "1" and int(a.max_tokens) > 0:
        return
    if not a.token:
        raise SystemExit("REFUSED: no launch-gate token (--token): the Stage A trainer starts only from l7ns4_gate.py exec")
    import l7ns4_gate as G
    av = list(argv)
    i = av.index("--token")
    ok, reasons, _ = G.verify(a.token, av[:i] + av[i + 2:])
    if not ok:
        raise SystemExit("REFUSED: gate token does not match this launch: " + "; ".join(reasons[:4]))


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parser().parse_args(argv)
    enforce_token(argv, a)
    cfg = cfg_from_args(a)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, "models"), exist_ok=True)
    t0 = time.time()

    def log(s):
        print(f"[{time.time() - t0:7.1f}s] {s}", flush=True)

    torch.set_num_threads(max(1, min(8, (os.cpu_count() or 4) - 2)))
    P = prepare(a, cfg, int(a.max_tokens))
    B, ci, T, idx, valid, own_pos, L = P["B"], P["ci"], P["T"], P["idx"], P["valid"], P["own_pos"], P["L"]
    logs, fold, X, Ytrue, Ytr, sl = P["logs"], P["fold"], P["X"], P["Ytrue"], P["Ytr"], P["sl"]
    log(f"loaded {T} tokens, X {X.shape}, folds {[int((fold == k).sum()) for k in range(D.K_FOLDS)]}")
    cv = run_cv(cfg, X, Ytr, Ytrue, valid, own_pos, fold, logs, ci, log)
    ar = np.arange(T)
    pick = idx[ar, cv["pos_nested"]]
    gain = ST.eval_cell(Ytrue[:, :cfg.k_pick], cv["pos_nested"], own_pos, logs, ci)
    log(f"nested G_cv {gain['gain']:+.3f} [{gain['lo']}, {gain['hi']}] guard_ok {gain.get('guard_ok')} picks changed {gain['picks_changed']:.3f}")
    # full-bank model(s) for the held-out read: saved at every saved epoch (the cell is applied by the reader)
    saved = H.fit_head(cfg, X, Ytr, valid, cfg.seed * 1000 + 999)
    for e, st in saved.items():
        torch.save(st, os.path.join(a.out, "models", f"full_{cfg.arm}_s{cfg.seed}_e{e}.pt"))
    np.savez(os.path.join(a.out, f"oof_nested_{cfg.arm}_s{cfg.seed}.npz"), token=np.asarray(B["tokens"][sl]), sel=B["sel"][sl], pick=pick, fold=fold,
             idx=idx, own_pos=own_pos, pos_nested=cv["pos_nested"], **{f"S_outer_e{e}": cv["S_outer"][e] for e in cv["S_outer"]})
    sel_rec = {"arm": cfg.arm, "seed": cfg.seed, "G_cv": gain, "full_bank_cell": cv["full_cell"], "full_table": cv["full_table"],
               "fold_cells": {k: {"cell": v["cell"], "n_eligible": v["n_eligible"]} for k, v in cv["cells"].items()},
               "rule": "PREREG sec. 7: eligible iff CI-lo(gain) > 0 and no guard term separated worse; largest gain, ties larger m then earlier epoch; none -> identity",
               "written_before_any_heldout_token": True}
    json.dump(sel_rec, open(os.path.join(a.out, f"cv_select_{cfg.arm}_s{cfg.seed}.json"), "w"), indent=1, default=str)
    rec = {"argv": argv, "argv_sha256": hashlib.sha256(json.dumps(argv).encode()).hexdigest(),
           "cfg": {k: getattr(cfg, k) for k in cfg.__slots__}, "token": a.token or None, "n_tokens": T, "wall_s": round(time.time() - t0, 1),
           "inputs_sha256": {p: sha256_file(getattr(a, p.replace("-", "_"))) for p in ("bank-fan", "bank-q", "bank-tokens", "navsim-ci")},
           "scores_listing_sha256": hashlib.sha256("\n".join(sorted(os.listdir(a.bank_scores))).encode()).hexdigest(), "torch": torch.__version__}
    json.dump(rec, open(os.path.join(a.out, f"run_record_{cfg.arm}_s{cfg.seed}.json"), "w"), indent=1, default=str)
    print("ZZL7NS4A " + json.dumps({"arm": cfg.arm, "seed": cfg.seed, "G_cv": gain["gain"], "lo": gain["lo"], "cell": cv["full_cell"]}, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
