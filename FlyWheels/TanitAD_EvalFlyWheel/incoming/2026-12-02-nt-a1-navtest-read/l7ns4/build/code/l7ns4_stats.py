"""l7ns4_stats -- the cv5m selection rule (PREREG sec. 7), the paired log-cluster bootstrap wrapper and the per-term guard (sec. 8, 9.1).

``ci`` is the package's ``taniteval`` navsim adapter module (``navsim_ci.py``: ``log_cluster_bootstrap``, ``AGG_SINGLE_STAGE``); tests inject a stand-in with the
same two names.  Estimator: paired log-cluster bootstrap, B 2000, seed 0 (the reader ``fan_headroom.bootstrap_H`` form).  It answers "would another draw of LOGS say this".
"""
from __future__ import annotations

import numpy as np

import l7ns4_head as H

N_BOOT = 2000
SEED = 0
GUARD_TERMS = ("nc", "dac", "ttc", "ep", "c")
LABEL_IX = {t: i for i, t in enumerate(("nc", "dac", "ttc", "c", "ep", "ddc", "pdms"))}


def boot_mean(x: np.ndarray, logs, ci, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    x = np.asarray(x, np.float64)
    r = ci.log_cluster_bootstrap(x, [str(l) for l in logs], aggregation=ci.AGG_SINGLE_STAGE, n_boot=n_boot, seed=seed, official_value=float(x.mean()))
    if r.get("status") != "OK":
        return {"status": "UNAVAILABLE", "mean": float(x.mean()), "lo": None, "hi": None, "reason": r.get("reason")}
    return {"status": "OK", "mean": float(r["point"]), "lo": float(r["lo"]), "hi": float(r["hi"]), "n_clusters": r["n_clusters"]}


def term_deltas(Y16: np.ndarray, pos: np.ndarray, own_pos: np.ndarray) -> dict:
    """{term: (pick - own) x 100 per token} (and 'pdms') from the TRUE labels Y16 [N, K, 7] of the top-K candidates."""
    ar = np.arange(len(pos))
    return {t: 100.0 * (Y16[ar, pos, i] - Y16[ar, own_pos, i]) for t, i in LABEL_IX.items()}


def eval_cell(Y16, pos, own_pos, logs, ci, terms: bool = True) -> dict:
    d = term_deltas(Y16, pos, own_pos)
    g = boot_mean(d["pdms"], logs, ci)
    out = {"gain": g["mean"], "lo": g["lo"], "hi": g["hi"], "status": g["status"], "picks_changed": float((pos != own_pos).mean())}
    if terms:
        out["terms"] = {}
        for t in GUARD_TERMS + ("ddc",):
            b = boot_mean(d[t], logs, ci)
            out["terms"][t] = {"mean": b["mean"], "lo": b["lo"], "hi": b["hi"], "separated_worse": bool(b["hi"] is not None and b["hi"] < 0)}
        out["guard_ok"] = not any(out["terms"][t]["separated_worse"] for t in GUARD_TERMS)
    return out


def select_cell(S_by_epoch: dict, valid16: np.ndarray, Y16: np.ndarray, own_pos: np.ndarray, logs, ci, m_grid, epochs) -> tuple:
    """Sec. 7.  ``S_by_epoch[e]`` [N, K] OUT-OF-FOLD scores.  A cell (e, m) is eligible iff CI-lo(gain) > 0 AND no guard term is separated worse;
    choose the largest gain, ties to the larger m, then the earlier epoch.  -> (chosen (e, m) or None, table [list of cell dicts]).  None = the arm IS A1."""
    table = []
    for e in epochs:
        for m in m_grid:
            pos = H.pick_positions(S_by_epoch[e], valid16, m, own_pos)
            c = eval_cell(Y16, pos, own_pos, logs, ci)
            c.update(epoch=int(e), m=float(m))
            c["eligible"] = bool(c["lo"] is not None and c["lo"] > 0 and c["guard_ok"])
            table.append(c)
    el = [c for c in table if c["eligible"]]
    if not el:
        return None, table
    best = sorted(el, key=lambda c: (-round(c["gain"], 12), -c["m"], c["epoch"]))[0]
    return (best["epoch"], best["m"]), table
