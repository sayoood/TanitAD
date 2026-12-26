#!/usr/bin/env python3
"""R10-RL stage 0 READER (WP2): P0, R1, R2, L1 and the stage-0 outcome row, exactly as `PREREG_R10RL_DRAFT.md` sec. 3 states them.

    python r10rl_probe_read.py --sample-s0 DIR --sample-s1 DIR --pool DIR [--pool DIR ...] --hold-file RL_HOLD_LOGS.txt \
        [--taniteval-dir <repo>/taniteval] --out stage0_read.json

Inputs are the probe's dumps (`r10rl_probe.py`): the sample at the two inference seeds (arms R8_LEGAL / R8_LEGAL_s1, chains on) and the pool
(features + move labels).  A MISSING INPUT GIVES NO VERDICT for the row that needs it (the row reads `NO_VERDICT`, never a pass or a fail by
default).  Runs on numpy + torch only (Thor has no scipy / pytest); the bootstrap is `taniteval/adapters/navsim_ci.py`
(paired log-cluster bootstrap, B 2000, seed 0).

DEFINITIONS (every one is a reading of the card; the open ones are named):
  P0   all rows with `parity_checked` are `parity_ok`, and at least `--parity-min` (64) were checked, at seed 0.
  R1   share of the 20 groups (token x candidate, G=4 chains) with ANY non-zero proposed advantage, pooled over both seeds' tokens;
       the primary variant applies the veto, the per-term rule and (only if the human plan was supplied for every row) the bar.
       Pass: >= 30 % at one dose.
  R2   mean over tokens (x100, points) of [PDMS of the best of the 16 chains of the PICKED candidate - PDMS of the deployed pick].
       An oracle, never a capability.  Pass: >= +2.0 at BOTH seeds at that dose.  The chosen dose is the smallest passing R1 and R2.
  L1   targets = PDMS of each of the 8 moves of the pick minus PDMS of the pick; features = [query at the pick, the plan, 4 rank-key gaps];
       fitted on POOL rows only (hold logs excluded; log overlap with the sample asserted 0); ridge (1,000), boosted trees (80 rounds),
       1-hidden-layer network (256).  Apply the best predicted move if its predicted gain is > 0, else stay; score the realised PDMS.
       Pass for a model: gain >= +1.0 point and the paired log-cluster lower bound > 0 at the Bonferroni level 0.05 / 3, on the sample
       (both seeds' rows pooled; units = token x seed, clusters = logs).  L1 passes if any model passes AND its shuffled-label control
       does not AND no leaked label is found.
  curve  gain of the best model at the largest fit size minus at the 10,000-token fit: 'still rising' if >= +0.2 point.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_STACK = os.path.dirname(_HERE)
if _STACK not in sys.path:
    sys.path.insert(0, _STACK)

N_BOOT = 2000
BOOT_SEED = 0
R1_BAR = 0.30
R2_BAR = 2.0
L1_BAR = 1.0
CURVE_RISE = 0.2
RIDGE_LAMBDA = 1000.0
GBM_ROUNDS = 80
MLP_WIDTH = 256
BONF = 3
SIZES = (5000, 10000, 20000)
NO = "NO_VERDICT"


class SplitLeak(RuntimeError):
    """The fit and the read share a log (or a token): the L1 number would be a leak, not a reading."""


# ------------------------------------------------------------------------------------------------ io
def load_dir(path: str) -> dict | None:
    parts = sorted(glob.glob(os.path.join(path, "part_*.npz"))) if path and os.path.isdir(path) else []
    if not parts:
        return None
    cols: dict = {}
    for p in parts:
        z = np.load(p, allow_pickle=False)
        for k in z.files:
            cols.setdefault(k, []).append(z[k])
        z.close()
    rows = {k: np.concatenate(v) for k, v in cols.items()}
    toks = [str(t) for t in rows["token"]]
    if len(set(toks)) != len(toks):
        raise ValueError(f"{path}: a token appears twice in the parts")
    return rows


def pdms(t):
    from tanitad.rl import ddv2_refcv10 as V
    return V.pdms_from_terms(np.asarray(t, np.float64))


def _ci(taniteval_dir: str | None):
    for d in (taniteval_dir, os.path.join(os.path.dirname(_STACK), "taniteval")):
        if d and os.path.isdir(os.path.join(d, "adapters")) and d not in sys.path:
            sys.path.insert(0, d)
    from adapters import navsim_ci
    return navsim_ci


def paired_gain(a, b, clusters, *, alpha=0.05, taniteval_dir=None) -> dict:
    """Paired log-cluster bootstrap of mean(a) - mean(b) in POINTS (x100).  Not a verdict: the card's rule is applied by the caller."""
    nc = _ci(taniteval_dir)
    r = nc.paired_log_cluster_bootstrap(np.asarray(a, np.float64) * 100.0, np.asarray(b, np.float64) * 100.0, [str(c) for c in clusters],
                                        aggregation=nc.AGG_SINGLE_STAGE, n_boot=N_BOOT, seed=BOOT_SEED, alpha=alpha)
    if r.get("status") != "OK":
        return {"status": r.get("status", "UNAVAILABLE"), "reason": r.get("reason") or r.get("why") or str(r)[:200]}
    return {"status": "OK", "delta": float(r["delta"]), "lo": float(r["lo"]), "hi": float(r["hi"]), "n_clusters": int(r["n_clusters"]),
            "n_units": int(r["n_units"]), "alpha": alpha, "n_boot": N_BOOT, "seed": BOOT_SEED}


# ------------------------------------------------------------------------------------------------ P0
def p0(s0: dict | None, parity_min: int = 64) -> dict:
    if s0 is None:
        return {"verdict": NO, "why": "no seed-0 sample dump"}
    chk = np.asarray(s0["parity_checked"], bool)
    ok = np.asarray(s0["parity_ok"], bool)[chk]
    n = int(chk.sum())
    if n < parity_min:
        return {"verdict": NO, "why": f"only {n} parity rows checked, need {parity_min}", "n_checked": n}
    return {"verdict": "PASS" if bool(ok.all()) else "FAIL", "n_checked": n, "n_bad": int((~ok).sum())}


# ------------------------------------------------------------------------------------------------ R1 / R2
def _group_arrays(rows: dict, d: int):
    lab = np.asarray(rows["lab_chain"][:, d, :80], np.float64).reshape(-1, 20, 4, 5)
    return lab, np.asarray(rows["lab_cand"], np.float64), pdms(rows["lab_human"])


def r1_for_dose(rows: dict, d: int) -> dict:
    import torch
    from tanitad.rl import ddv2_refcv10 as V
    lab, base, hum = _group_arrays(rows, d)
    reward = torch.as_tensor(pdms(lab), dtype=torch.float64)
    terms, tb, rh = torch.as_tensor(lab), torch.as_tensor(base), torch.as_tensor(hum)
    bar_ok = bool(np.asarray(rows["human_present"], bool).all())
    out = {"bar_applied": bar_ok}
    for name, kw in (("full", dict(use_bar=bar_ok, use_terms=True, veto=True)), ("veto_only", dict(use_bar=False, use_terms=False, veto=True)),
                     ("positives_only", dict(use_bar=bar_ok, use_terms=True, veto=False))):
        a = V.proposed_advantage(reward, terms, tb, rh, **kw)
        out[name] = {"share_groups_nonzero": float(V.group_signal(a["advantage"]).double().mean()), "frac_admitted": a["frac_admitted"],
                     "frac_veto": a["frac_veto"], "frac_positive": a["frac_positive"]}
    out["share"] = out["full"]["share_groups_nonzero"]
    return out


def r2_for_dose(rows: dict, d: int, taniteval_dir=None) -> dict:
    ch = pdms(rows["lab_chain"][:, d, 80:96])                       # [n, 16]
    pick = pdms(rows["lab_moves"][:, 0])
    best = ch.max(-1)
    out = {"mean_points": float((best - pick).mean() * 100.0), "n": int(len(pick))}
    out["ci"] = paired_gain(best, pick, rows["log_name"], taniteval_dir=taniteval_dir)
    return out


def r1r2(s0, s1, n_doses: int = 3, taniteval_dir=None) -> dict:
    res = {"R1": {}, "R2": {}, "chosen_dose": None}
    if s0 is None or s1 is None or "lab_chain" not in s0 or "lab_chain" not in s1:
        miss = [n for n, r in (("seed-0", s0), ("seed-1", s1)) if r is None or "lab_chain" not in r]
        return {"R1": NO, "R2": NO, "why": f"missing chain dumps: {miss}", "chosen_dose": None}
    pooled = {k: np.concatenate([s0[k], s1[k]]) for k in ("lab_chain", "lab_cand", "lab_human", "human_present")}
    r1p, r2p = [], []
    for d in range(n_doses):
        a = r1_for_dose(pooled, d)
        res["R1"][f"dose{d}"] = {**a, "pass": a["share"] >= R1_BAR}
        b0, b1 = r2_for_dose(s0, d, taniteval_dir), r2_for_dose(s1, d, taniteval_dir)
        res["R2"][f"dose{d}"] = {"seed0": b0, "seed1": b1, "pass": bool(min(b0["mean_points"], b1["mean_points"]) >= R2_BAR)}
        r1p.append(res["R1"][f"dose{d}"]["pass"])
        r2p.append(res["R2"][f"dose{d}"]["pass"])
    res["bar_applied"] = all(res["R1"][f"dose{d}"]["bar_applied"] for d in range(n_doses))
    # without the human plan the bar rule cannot run; it can only REMOVE positives, so the share is an upper bound: a FAIL stands, a pass does not
    res["R1_verdict"] = ("PASS" if res["bar_applied"] else NO) if any(r1p) else "FAIL"
    res["R2_verdict"] = "PASS" if any(r2p) else "FAIL"
    both = [d for d in range(n_doses) if r1p[d] and r2p[d]]
    res["chosen_dose"] = both[0] if both else None
    res["both_pass_doses"] = both
    return res


# ------------------------------------------------------------------------------------------------ L1 models (numpy / torch only)
def feats(rows: dict) -> np.ndarray:
    return np.concatenate([np.asarray(rows["feat_q"], np.float64), np.asarray(rows["feat_plan"], np.float64),
                           np.asarray(rows["feat_gaps"], np.float64)], 1)


def targets(rows: dict) -> np.ndarray:
    p = pdms(rows["lab_moves"])                                    # [n, 9]
    return p[:, 1:] - p[:, :1]


def find_leaks(X: np.ndarray, Y: np.ndarray, extra: dict | None = None, thr: float = 0.999) -> list:
    """Feature columns that ARE a label: |corr| above `thr` with any target (or any `extra` named vector).  A leaked true label is found here."""
    out = []
    cands = {f"target{j}": Y[:, j] for j in range(Y.shape[1])}
    cands.update(extra or {})
    Xs = X - X.mean(0)
    sx = Xs.std(0)
    for name, y in cands.items():
        ys = np.asarray(y, np.float64) - np.mean(y)
        sy = ys.std()
        if sy < 1e-12:
            continue
        ok = sx > 1e-12
        r = np.zeros(X.shape[1])
        r[ok] = (Xs[:, ok] * ys[:, None]).mean(0) / (sx[ok] * sy)
        for c in np.nonzero(np.abs(r) > thr)[0]:
            out.append({"column": int(c), "against": name, "corr": float(r[c])})
    return out


class Ridge:
    def __init__(self, lam=RIDGE_LAMBDA):
        self.lam = lam

    def fit(self, X, Y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Z = (X - self.mu) / self.sd
        self.ym = Y.mean(0)
        A = Z.T @ Z + self.lam * np.eye(Z.shape[1])
        self.W = np.linalg.solve(A, Z.T @ (Y - self.ym))
        return self

    def predict(self, X):
        return ((X - self.mu) / self.sd) @ self.W + self.ym


class _Tree:
    """Depth-limited regression tree on pre-binned features (histogram splits, squared error)."""

    def __init__(self, depth=3, min_leaf=20):
        self.depth, self.min_leaf = depth, min_leaf

    def fit(self, B, g, n_bins):
        self.nodes = []

        def build(idx, lvl):
            node = len(self.nodes)
            self.nodes.append(None)
            if lvl == self.depth or idx.size < 2 * self.min_leaf:
                self.nodes[node] = ("leaf", float(g[idx].mean()) if idx.size else 0.0)
                return node
            Bi = B[idx].astype(np.int64)
            F = Bi.shape[1]
            flat = (Bi + np.arange(F)[None] * n_bins).ravel()
            gs = np.bincount(flat, weights=np.repeat(g[idx], F), minlength=F * n_bins).reshape(F, n_bins)
            cs = np.bincount(flat, minlength=F * n_bins).reshape(F, n_bins).astype(np.float64)
            gl, cl = np.cumsum(gs, 1)[:, :-1], np.cumsum(cs, 1)[:, :-1]
            gt, ct = gs.sum(1, keepdims=True), cs.sum(1, keepdims=True)
            gr, cr = gt - gl, ct - cl
            valid = (cl >= self.min_leaf) & (cr >= self.min_leaf)
            score = np.where(valid, gl ** 2 / np.maximum(cl, 1) + gr ** 2 / np.maximum(cr, 1), -np.inf)
            f, b = np.unravel_index(int(np.argmax(score)), score.shape)
            if not np.isfinite(score[f, b]):
                self.nodes[node] = ("leaf", float(g[idx].mean()))
                return node
            left = idx[B[idx, f] <= b]
            right = idx[B[idx, f] > b]
            l_ = build(left, lvl + 1)
            r_ = build(right, lvl + 1)
            self.nodes[node] = ("split", int(f), int(b), l_, r_)
            return node
        build(np.arange(B.shape[0]), 0)
        return self

    def predict(self, B):
        out = np.zeros(B.shape[0])
        for i in range(B.shape[0]):
            n = 0
            while True:
                nd = self.nodes[n]
                if nd[0] == "leaf":
                    out[i] = nd[1]
                    break
                n = nd[3] if B[i, nd[1]] <= nd[2] else nd[4]
        return out


class Boosted:
    """80 rounds of depth-3 trees on the residual (squared loss, shrinkage 0.1), one ensemble per target."""

    def __init__(self, rounds=GBM_ROUNDS, depth=3, lr=0.1, bins=32):
        self.rounds, self.depth, self.lr, self.bins = rounds, depth, lr, bins

    def _bin(self, X):
        return np.stack([np.searchsorted(self.edges[f], X[:, f], side="right") for f in range(X.shape[1])], 1).astype(np.int32)

    def fit(self, X, Y):
        qs = np.linspace(0, 1, self.bins + 1)[1:-1]
        self.edges = [np.unique(np.quantile(X[:, f], qs)) for f in range(X.shape[1])]
        B = self._bin(X)
        self.base = Y.mean(0)
        self.models = []
        for j in range(Y.shape[1]):
            pred = np.full(len(Y), self.base[j])
            trees = []
            for _ in range(self.rounds):
                t = _Tree(self.depth).fit(B, Y[:, j] - pred, self.bins + 1)
                pred = pred + self.lr * t.predict(B)
                trees.append(t)
            self.models.append(trees)
        return self

    def predict(self, X):
        B = self._bin(X)
        out = np.tile(self.base, (len(X), 1))
        for j, trees in enumerate(self.models):
            for t in trees:
                out[:, j] += self.lr * t.predict(B)
        return out


class Mlp:
    def __init__(self, width=MLP_WIDTH, steps=300, seed=0):
        self.width, self.steps, self.seed = width, steps, seed

    def fit(self, X, Y):
        import torch
        torch.manual_seed(self.seed)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-8
        Z = torch.as_tensor((X - self.mu) / self.sd, dtype=torch.float32)
        T = torch.as_tensor((Y - self.ym) / self.ys, dtype=torch.float32)
        self.net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], self.width), torch.nn.ReLU(), torch.nn.Linear(self.width, T.shape[1]))
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3, weight_decay=1e-3)
        for _ in range(self.steps):
            opt.zero_grad()
            torch.nn.functional.mse_loss(self.net(Z), T).backward()
            opt.step()
        return self

    def predict(self, X):
        import torch
        with torch.no_grad():
            p = self.net(torch.as_tensor((X - self.mu) / self.sd, dtype=torch.float32)).numpy().astype(np.float64)
        return p * self.ys + self.ym


MODELS = {"ridge": Ridge, "gbm": Boosted, "mlp": Mlp}


def apply_best(pred: np.ndarray, rows: dict) -> tuple:
    """-> (chosen PDMS, pick PDMS, chosen move index or -1): the best predicted move if its predicted gain is > 0, else stay."""
    p = pdms(rows["lab_moves"])
    j = pred.argmax(1)
    go = pred[np.arange(len(pred)), j] > 0.0
    chosen = np.where(go, p[np.arange(len(p)), 1 + j], p[:, 0])
    return chosen, p[:, 0], np.where(go, j, -1)


def pool_order(rows: dict) -> np.ndarray:
    key = [hashlib.sha256(str(t).encode()).hexdigest() for t in rows["token"]]
    return np.argsort(key, kind="stable")


def select_rows(rows: dict, idx) -> dict:
    return {k: v[idx] for k, v in rows.items()}


def exclude_hold(pool: dict, hold: set) -> dict:
    keep = np.array([str(l) not in hold for l in pool["log_name"]])
    return select_rows(pool, np.nonzero(keep)[0])


def assert_disjoint(fit: dict, read_rows: dict) -> dict:
    fl, rl = set(map(str, fit["log_name"])), set(map(str, read_rows["log_name"]))
    ft, rt = set(map(str, fit["token"])), set(map(str, read_rows["token"]))
    ov = fl & rl
    if ov or (ft & rt):
        raise SplitLeak(f"fit and read share {len(ov)} logs and {len(ft & rt)} tokens")
    return {"overlap_logs": 0, "overlap_tokens": 0, "n_fit_logs": len(fl), "n_read_logs": len(rl)}


def l1(pool: dict | None, s0: dict | None, s1: dict | None, hold: set, sizes=SIZES, kinds=("ridge", "gbm", "mlp"), taniteval_dir=None,
       shuffle_seed: int = 0) -> dict:
    if pool is None or s0 is None or s1 is None:
        return {"verdict": NO, "why": "missing: " + ", ".join(n for n, r in (("pool", pool), ("seed-0 sample", s0), ("seed-1 sample", s1)) if r is None)}
    if not hold:
        return {"verdict": NO, "why": "no RL-HOLD list: the held-out logs would be in the fit"}
    pool = exclude_hold(pool, hold)
    sample = {k: np.concatenate([s0[k], s1[k]]) for k in ("token", "log_name", "feat_q", "feat_plan", "feat_gaps", "lab_moves")}
    try:
        split = assert_disjoint(pool, sample)
    except SplitLeak as e:
        return {"verdict": "REFUSED", "why": str(e)}
    order = pool_order(pool)
    Xs, Xp, Yp = feats(sample), feats(pool), targets(pool)
    leaks = find_leaks(Xp, Yp) + find_leaks(Xs, targets(sample))
    out = {"split": split, "n_pool_after_hold": int(len(pool["token"])), "leaks": leaks, "curve": {}, "alpha": 0.05 / BONF}
    if leaks:
        out.update({"verdict": "LEAK", "why": f"{len(leaks)} feature column(s) equal a label"})
        return out
    avail = [n for n in sizes if n <= len(order)]
    if not avail:
        return {**out, "verdict": NO, "why": f"pool has {len(order)} rows < the smallest fit size {min(sizes)}"}
    best = None
    for n in sizes:
        if n > len(order):
            out["curve"][str(n)] = NO
            continue
        sel = order[:n]
        out["curve"][str(n)] = {}
        for kind in kinds:
            m = MODELS[kind]().fit(Xp[sel], Yp[sel])
            chosen, base, mv = apply_best(m.predict(Xs), sample)
            g = paired_gain(chosen, base, sample["log_name"], alpha=0.05 / BONF, taniteval_dir=taniteval_dir)
            row = {"gain_points": float((chosen - base).mean() * 100.0), "frac_moved": float((mv >= 0).mean()), "ci": g,
                   "pass": bool(g.get("status") == "OK" and g["delta"] >= L1_BAR and g["lo"] > 0.0)}
            out["curve"][str(n)][kind] = row
            if n == avail[-1] and (best is None or row["gain_points"] > best[1]):
                best = (kind, row["gain_points"], row)
    top = str(avail[-1])
    passing = [k for k, r in out["curve"][top].items() if r["pass"]]
    out["largest_fit"] = int(avail[-1])
    out["models_passing"] = passing
    # the shuffled-label control for the best model at the largest size: permute the training targets across tokens
    rng = np.random.default_rng(shuffle_seed)
    sel = order[:avail[-1]]
    kind = best[0]
    m = MODELS[kind]().fit(Xp[sel], Yp[sel][rng.permutation(len(sel))])
    chosen, base, _ = apply_best(m.predict(Xs), sample)
    g = paired_gain(chosen, base, sample["log_name"], alpha=0.05 / BONF, taniteval_dir=taniteval_dir)
    ctrl_pass = bool(g.get("status") == "OK" and g["delta"] >= L1_BAR and g["lo"] > 0.0)
    out["shuffle_control"] = {"model": kind, "gain_points": float((chosen - base).mean() * 100.0), "ci": g, "pass": ctrl_pass}
    out["verdict"] = "PASS" if passing and not ctrl_pass else ("CONTROL_FAILED" if ctrl_pass else "FAIL")
    # curve: gain of the best model at the largest REQUESTED size minus at the one before it (the card: 20,000 vs 10,000)
    lo_n, hi_n = (sizes[-2], sizes[-1]) if len(sizes) >= 2 else (None, None)
    cv = out["curve"]
    if lo_n is not None and isinstance(cv.get(str(lo_n)), dict) and isinstance(cv.get(str(hi_n)), dict):
        out["curve_rise_points"] = float(cv[str(hi_n)][best[0]]["gain_points"] - cv[str(lo_n)][best[0]]["gain_points"])
        out["curve_rising"] = bool(out["curve_rise_points"] >= CURVE_RISE)
    else:
        out["curve_rise_points"] = None
        out["curve_rising"] = None
    return out


# ------------------------------------------------------------------------------------------------ the outcome row (card sec. 3)
def outcome(p0r: dict, rr: dict, l1r: dict) -> dict:
    """The stage-0 outcome row.  Order as the card: P0 first; R1/R2 next; L1 and the curve last.  A missing input gives no verdict."""
    if p0r["verdict"] == NO:
        return {"row": NO, "why": "P0: " + p0r.get("why", "")}
    if p0r["verdict"] == "FAIL":
        return {"row": "P0 fails", "next": "build defect. Fix; no reading"}
    if rr.get("R1") == NO or rr.get("R2") == NO:
        return {"row": NO, "why": rr.get("why", "R1/R2 inputs missing")}
    if rr.get("R1_verdict") == NO and rr["chosen_dose"] is not None:
        return {"row": NO, "why": "R1: the human plan is missing for at least one row, so the bar rule did not run; the share is an upper bound"}
    if rr["chosen_dose"] is None:
        return {"row": "R1 or R2 fails at all doses", "next": "no pilot. Next arm: regress each top-16 candidate towards its better fan "
                "neighbours (no sampler, no log-probability). The labels exist"}
    if l1r["verdict"] in (NO, "REFUSED"):
        return {"row": NO, "why": f"L1: {l1r.get('why', l1r['verdict'])}", "chosen_dose": rr["chosen_dose"]}
    if l1r["verdict"] in ("LEAK", "CONTROL_FAILED"):
        return {"row": NO, "why": f"L1 instrument fault: {l1r['verdict']} ({l1r.get('why', 'the shuffled-label control passed')})"}
    if l1r["verdict"] == "PASS":
        return {"row": "all pass", "next": "pilot, with the PI's go", "chosen_dose": rr["chosen_dose"]}
    if l1r.get("curve_rising") is None:
        return {"row": NO, "why": "L1 failed and the curve needs fits at 10,000 and 20,000 tokens", "chosen_dose": rr["chosen_dose"]}
    if l1r["curve_rising"]:
        return {"row": "R2 passes, L1 fails, curve still rising", "next": "pilot allowed, [MM] decides. A probe's negative is not a proof",
                "chosen_dose": rr["chosen_dose"]}
    return {"row": "R2 passes, L1 fails, curve flat", "next": "no pilot on A1X-C. Next: the same stage 0 on R10-BEV's checkpoint",
            "chosen_dose": rr["chosen_dose"]}


def read_all(s0, s1, pools: list, hold: set, sizes=SIZES, kinds=("ridge", "gbm", "mlp"), taniteval_dir=None, parity_min=64) -> dict:
    pool = None
    if pools:
        parts = [p for p in pools if p is not None]
        if parts:
            keys = set.intersection(*[set(p) for p in parts])
            pool = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    P = p0(s0, parity_min)
    rr = r1r2(s0, s1, taniteval_dir=taniteval_dir)
    L = l1(pool, s0, s1, hold, sizes, kinds, taniteval_dir)
    return {"P0": P, "R1R2": rr, "L1": L, "outcome": outcome(P, rr, L)}


def check_sample(s0, s1, expect: int) -> tuple:
    """-> (s0, s1, why): a dump that is incomplete, or whose token set differs from the other seed's, is a MISSING input, never a reading."""
    why = [f"{n}: {len(r['token'])} tokens, expected {expect}" for n, r in (("seed 0", s0), ("seed 1", s1)) if r is not None and len(r["token"]) != expect]
    if s0 is not None and s1 is not None and set(map(str, s0["token"])) != set(map(str, s1["token"])):
        why.append("the two seeds do not hold the same tokens")
    return (None, None, why) if why else (s0, s1, why)


def read_hold(path: str, expect: int) -> set:
    """The sealed RL-HOLD names; the count and (when the sidecar is there) the sha256 must match."""
    if not path:
        return set()
    raw = open(path, "rb").read()
    hold = {x.strip() for x in raw.decode("utf-8").splitlines() if x.strip()}
    if len(hold) != expect:
        raise SystemExit(f"ZZREFUSE_hold_count: {len(hold)} names in {path}, expected {expect}")
    side = os.path.join(os.path.dirname(os.path.abspath(path)), "RL_HOLD_LOGS.sha256.txt")
    if os.path.isfile(side) and open(side, encoding="utf-8").read().split()[0] != hashlib.sha256(raw).hexdigest():
        raise SystemExit(f"ZZREFUSE_hold_sha: {path} is not the sealed list")
    return hold


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-s0", required=True)
    ap.add_argument("--sample-s1", required=True)
    ap.add_argument("--pool", action="append", default=[])
    ap.add_argument("--hold-file", default="")
    ap.add_argument("--taniteval-dir", default="")
    ap.add_argument("--parity-min", type=int, default=64)
    ap.add_argument("--expect-sample", type=int, default=2089)
    ap.add_argument("--expect-hold", type=int, default=100)
    ap.add_argument("--sizes", default=",".join(map(str, SIZES)))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    hold = read_hold(a.hold_file, a.expect_hold)
    s0, s1, why = check_sample(load_dir(a.sample_s0), load_dir(a.sample_s1), a.expect_sample)
    res = read_all(s0, s1, [load_dir(p) for p in a.pool], hold,
                   tuple(int(x) for x in a.sizes.split(",")), taniteval_dir=a.taniteval_dir or None, parity_min=a.parity_min)
    res["inputs"] = {"sample_refused": why, "hold_file": a.hold_file or None, "n_hold_logs": len(hold), "estimator": "paired_navsim_log_cluster_bootstrap B=2000 seed=0",
                     "question_answered": "would another draw of LOGS say this? (not: another training run, not: another inference seed)"}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, default=float)
    print("ZZR10RL_STAGE0 " + json.dumps(res["outcome"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
