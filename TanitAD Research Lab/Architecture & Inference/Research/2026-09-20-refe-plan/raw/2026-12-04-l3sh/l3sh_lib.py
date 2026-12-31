"""L3-SH on Level 2 (PREREG_L3SH_L2.md, DRAFT): the EP-GEOM rule with q from the ADOPTED Level 2 scorer's probabilities.

A THIN WRAPPER.  The frozen EP-GEOM files in ./epgeom_frozen are imported unchanged (sha256-checked, CTRL-CODE); this module adds
  (1) the adapter   : a Level 2 OOF npy + the pool npz -> the arrays `epgeom_lib` expects (`Inputs`);
  (2) the fit       : the 37 candidates (identity + 3 surrogates x 12 taus) through `safehead_cvm.build_table / decide` (cv5m, IMPORTED, never re-implemented),
                      then a leave-one-Level-2-fold-out NESTED check (the held-out step);
  (3) the controls  : identity (tau = +inf), known-value (identity row reads exactly 0), misaligned-surrogate (RED), label-derangement (SHUF).
CPU, numpy.  No navtest file is opened here.  Vision-only: q and the surrogates come from the Level 2 scorer's outputs and the proposal geometry only.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EPG = os.path.join(HERE, "epgeom_frozen")
L2_BUILD = os.environ.get("L2_BUILD", "E:/Projects/TanitAD-artifacts/level2/build")
if EPG not in sys.path:
    sys.path.insert(0, EPG)
import epgeom_lib as EL  # noqa: E402  (frozen, unchanged)

FROZEN_SHA = {"epgeom_lib.py": "b831f550c336e457b6508fc6fdd9af3dd0d3b9d4c96b3254d3418c4c8fd70c8f",
              "epgeom_fit.py": "75200d4aa79c19367bb1ed6843b4f474717b4802d119212a6c8a56b252eaf3f7",
              "epgeom_read.py": "d27c0c744f5aa9d4ad51c920d1d47430f33214a822c2019de3a6b502d468f096"}
SHUF_SEED = 20261127                       # Level 2's red-arm derangement seed, reused
N_FOLDS = 5
SUBS = ("nc", "dac", "ttc", "ep", "c")


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def ctrl_code() -> dict:
    """CTRL-CODE: the frozen EP-GEOM files equal their recorded sha256."""
    got = {n: sha256_file(os.path.join(EPG, n)) for n in FROZEN_SHA}
    return {"pass": got == FROZEN_SHA, "got": got}


def l2_modules():
    """Level 2's own modules (read-only import): l2_common (Pool, D), safehead_cvm (build_table, decide), l2_cv (load_oof)."""
    for p in (L2_BUILD, os.path.join(L2_BUILD, "_parent", "refe"), os.path.join(L2_BUILD, "_parent", "eval", "p5c")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import l2_common as C
    import safehead_cvm as CVM
    return C, CVM, C.D


# ----------------------------------------------------------------------------------------------------------------- (1) the adapter
@dataclass
class Inputs:
    token: np.ndarray            # [n] str
    log: np.ndarray              # [n] str
    fold: np.ndarray             # [n] int, sorted-log index mod 5
    logits: np.ndarray           # [n,64,6] float32, the Level 2 scorer's OWN-FOLD logits (order nc, dac, ep, ttc, c, ddc)
    props8: np.ndarray           # [n,64,8,3] float32
    vals: dict                   # pdms, nc, dac, ttc, ep, c : [n,64] float64 (tracked labels)
    pick: np.ndarray = field(default=None)   # [n] int64 = the Level 2 pick (float32 argmax of agg32 on `logits`)
    meta: dict = field(default_factory=dict)

    def subset(self, m):
        return Inputs(self.token[m], self.log[m], self.fold[m], self.logits[m], self.props8[m], {k: v[m] for k, v in self.vals.items()}, self.pick[m], dict(self.meta))


def make_inputs(token, log, fold, logits, props8, vals, meta=None) -> Inputs:
    """Validates shapes, the fold rule (sorted log name, index mod 5) and sets pick = float32 argmax of agg32 on the logits (the function l2_cv uses)."""
    _, _, D = l2_modules()
    token, log, fold = np.asarray(token), np.asarray(log), np.asarray(fold, np.int64)
    logits = np.asarray(logits, np.float32)
    props8 = np.asarray(props8, np.float32)
    n = len(token)
    if logits.shape != (n, 64, 6) or props8.shape != (n, 64, 8, 3):
        raise ValueError(f"shapes: logits {logits.shape}, props8 {props8.shape}, n {n}")
    for k in ("pdms",) + SUBS:
        if np.asarray(vals[k]).shape != (n, 64):
            raise ValueError(f"vals[{k}] shape {np.asarray(vals[k]).shape}")
    want = D.cv_folds(log, N_FOLDS)
    if not all(int(fold[i]) == want[str(log[i])] for i in range(n)):
        raise ValueError("fold column != sorted-log-name mod 5 (Level 2 folds)")
    return Inputs(token, log, fold, logits, props8, {k: np.asarray(vals[k], np.float64) for k in ("pdms",) + SUBS}, D.select(logits).astype(np.int64), meta or {})


def load_level2(index_csv, oof_dir, arm, step, cv_select_json=None) -> Inputs:
    """Real loader: the pool (canonical order, sha-verified, CTRL-S) + `oof_<arm>_step<S>.npy` + props8 from the pool npz.
    With `cv_select_json` it also REFUSES unless `step` is the step Level 2 chose for this arm, > 0 and listed eligible (the trigger's CV half)."""
    C, CVM, D = l2_modules()
    import l2_cv
    pool = C.Pool(index_csv, verify_sha=True)
    oof = l2_cv.load_oof(oof_dir, arm, pool)                 # refuses an OOF written for a different token order
    if int(step) not in oof:
        raise SystemExit(f"REFUSED: oof_{arm}_step{int(step):05d}.npy not in {oof_dir}")
    meta = {"index_csv": str(index_csv), "oof_arm": arm, "oof_step": int(step), "oof_file_sha256": None}
    sel_path = os.path.join(oof_dir, f"oof_{arm}_step{int(step):05d}.npy")
    if os.path.exists(sel_path):
        meta["oof_file_sha256"] = sha256_file(sel_path)
    if cv_select_json:
        sel = json.load(open(cv_select_json, encoding="utf-8"))
        if int(sel["chosen_step"]) != int(step) or int(step) == 0 or int(step) not in [int(s) for s in sel["eligible_steps"]]:
            raise SystemExit(f"REFUSED: step {step} is not Level 2's chosen+eligible step for arm {arm} (cv_select chosen {sel['chosen_step']}, eligible {sel['eligible_steps']})")
        meta["cv_select_sha256"] = sha256_file(cv_select_json)
    props8 = np.zeros((pool.n, 64, 8, 3), np.float32)
    by_file = {}
    for i, r in enumerate(pool.rows):
        by_file.setdefault(r["file"], []).append(i)
    for f, idxs in by_file.items():
        z = np.load(f, allow_pickle=False)
        tk = {str(t): j for j, t in enumerate(z["token"].astype(str))}
        props8[np.array(idxs)] = z["props8"][np.array([tk[pool.token[i]] for i in idxs])]
    vals = {"pdms": pool.lab["tr_pdms"], **{k: pool.lab["tr_" + k] for k in SUBS}}
    return make_inputs(pool.token, pool.log, pool.fold, np.asarray(oof[int(step)], np.float32), props8, vals, meta)


def q_from_logits(logits):
    """L3-SH q: the Level 2 scorer's probabilities for rows 0, 1, 3, 5 (NC, DAC, TTC, DDC) through the frozen hook `safe_q_from_probs`."""
    p = EL.sig(logits)[..., list(EL.SAFE_ROWS)]
    return EL.safe_q_from_probs(p)


# ----------------------------------------------------------------------------------------------------------------- (2) candidates + fit
def candidates(surrogates=EL.SURROGATES, taus=EL.TAU_GRID):
    """id 0 = identity (the Level 2 pick).  Then, per surrogate in EP-GEOM order, taus DESCENDING (more conservative first, so cv5m's 'ties -> earliest' = EP-GEOM's 'ties -> higher tau')."""
    out = [("identity", None)]
    for s in surrogates:
        for t in sorted(taus, reverse=True):
            out.append((s, float(t)))
    return out


def candidate_picks(inp: Inputs, cands, roll=0):
    q = q_from_logits(inp.logits)
    g = {s: EL.surrogate(s, inp.logits, inp.props8) for s in {c[0] for c in cands[1:]}}
    out = {0: inp.pick.copy()}
    for i, (s, t) in enumerate(cands):
        if i:
            out[i] = EL.select(inp.logits, inp.props8, inp.pick, s, t, q=q, g=g[s], roll=roll)
    return out


def _decide(CVM, inp, picks, steps, rule, mask=None):
    m = np.ones(len(inp.token), bool) if mask is None else mask
    vals = {k: v[m] for k, v in inp.vals.items()}
    tab = CVM.build_table(inp.log[m], {s: picks[s][m] for s in steps}, vals)
    return tab, CVM.decide(tab, steps, rule)


def nested_check(inp: Inputs, cands, picks, rule):
    """Leave-one-Level-2-fold-out: for each fold f the candidate is CHOSEN by cv5m on the other four folds' logs only, then APPLIED to fold f.  The five held-out pick vectors are pooled and
    judged as ONE step against the Level 2 pick (gain CI + guard, same estimator).  -> dict."""
    _, CVM, _ = l2_modules()
    steps = list(range(len(cands)))
    nested = np.zeros(len(inp.token), np.int64)
    chosen = {}
    for f in range(N_FOLDS):
        _, dec = _decide(CVM, inp, picks, steps, rule, mask=inp.fold != f)
        c = int(dec["chosen_step"])
        chosen[f] = {"candidate": c, "rule": cands[c][0], "tau": cands[c][1], "eligible_n": len(dec["eligible_steps"])}
        te = inp.fold == f
        nested[te] = picks[c][te]
    tab, dec = _decide(CVM, inp, {0: inp.pick, 1: nested}, [0, 1], rule)
    r = dec["per_step"]["1"]
    return {"per_fold_choice": chosen, "gain": r["gain"], "delta": r["delta"], "guard_ok": r["guard_ok"], "guard_violations": r["guard_violations"],
            "switch_rate": float((nested != inp.pick).mean()), "point_gt_0": bool(r["gain"]["point"] > 0),
            "pass": bool(r["gain"]["point"] > 0 and r["guard_ok"])}


def run_fit(inp: Inputs, rule=None, cands=None, with_controls=True) -> dict:
    """The fit of PREREG_L3SH_L2.md sec 3.  Outcome: NULL-CV | NULL-NESTED | PASS-CV."""
    _, CVM, _ = l2_modules()
    rule = rule or CVM.REGISTERED_RULE
    cands = cands or candidates()
    steps = list(range(len(cands)))
    picks = candidate_picks(inp, cands)
    tab, dec = _decide(CVM, inp, picks, steps, rule)
    c = int(dec["chosen_step"])
    table = [{"candidate": i, "surrogate": cands[i][0], "tau": cands[i][1], "pooled_oof_pdms_x100": dec["per_step"][str(i)]["pooled_oof_pdms"],
              "gain": dec["per_step"][str(i)]["gain"], "guard_ok": dec["per_step"][str(i)]["guard_ok"], "guard_violations": dec["per_step"][str(i)]["guard_violations"],
              "eligible": dec["per_step"][str(i)]["eligible"], "switch_rate": float((picks[i] != inp.pick).mean())} for i in steps]
    rep = {"n_tokens": int(len(inp.token)), "n_logs": int(len(set(inp.log.tolist()))), "candidates": len(cands), "rule": rule, "eligible": dec["eligible_steps"], "chosen_candidate": c,
           "fit_table": table, "meta": inp.meta, "evidence": "MEASURED (out-of-fold Level 2 scorer; tracked labels from the rebuilt metric cache; T0; NOT navtest)"}
    if c == 0:
        rep.update(outcome="NULL-CV", chosen=None, nested=None)
    else:
        rep["chosen"] = {"surrogate": cands[c][0], "tau": cands[c][1]}
        rep["nested"] = nested_check(inp, cands, picks, rule)
        rep["outcome"] = "PASS-CV" if rep["nested"]["pass"] else "NULL-NESTED"
    if with_controls:
        rep["controls"] = fit_controls(inp, cands, picks, dec, rule)
    return rep


def sattolo(n, seed):
    """A derangement (no fixed point), as Level 2's red arm."""
    g = np.random.default_rng(seed)
    p = np.arange(n)
    for i in range(n - 1, 0, -1):
        j = int(g.integers(0, i))
        p[i], p[j] = p[j], p[i]
    return p


def fit_controls(inp: Inputs, cands, picks, dec, rule) -> dict:
    ctrl = {}
    # CTRL-ID: tau = +inf and tau = 1.5 (above every q) reproduce the Level 2 pick bit for bit, for every surrogate, on every token
    ctrl["CTRL-ID"] = bool(all(np.array_equal(EL.select(inp.logits, inp.props8, inp.pick, s, t), inp.pick) for s in EL.SURROGATES for t in (np.inf, 1.5)))
    # CTRL-KNOWN: the identity row reads exactly 0 (gain point/lo/hi and every sub-score delta), as l2_cv ctrl_step0_gain_zero_exactly
    z = dec["per_step"]["0"]
    ctrl["CTRL-KNOWN"] = bool(all(z["gain"][k] == 0.0 for k in ("point", "lo", "hi")) and all(z["delta"][m][k] == 0.0 for m in z["delta"] for k in ("point", "lo", "hi")))
    # CTRL-SAFEQ: q through the L3-SH hook equals the EP-GEOM formula on the same logits, bit for bit
    ctrl["CTRL-SAFEQ"] = bool(np.array_equal(q_from_logits(inp.logits), EL.safe_q(inp.logits)))
    # CTRL-RED: the surrogate misaligned by one proposal index changes >= 1 % of picks for the chosen (or, if none, the most permissive) candidate
    probe = int(dec["chosen_step"]) or len(EL.TAU_GRID)          # none chosen -> (first surrogate, lowest tau) = the most permissive candidate
    s, t = cands[probe]
    red = EL.select(inp.logits, inp.props8, inp.pick, s, t, roll=1)
    ctrl["CTRL-RED_rate"] = float((red != picks[probe]).mean())
    ctrl["CTRL-RED_enforced"] = bool(dec["chosen_step"])         # enforced only on a CHOSEN candidate; on NULL-CV it is descriptive (no rule to reach the pick)
    ctrl["CTRL-RED"] = bool(ctrl["CTRL-RED_rate"] >= 0.01 or not ctrl["CTRL-RED_enforced"])
    ctrl["CTRL-RED_candidate"] = {"surrogate": s, "tau": t}
    # CTRL-AGG (descriptive): numpy aggregate_v1 argmax vs the agg32 pick (tie-break inside select uses aggregate_v1)
    ctrl["CTRL-AGG_v1_argmax_eq_agg32_pick"] = float((EL.aggregate_v1(inp.logits).argmax(1) == inp.pick).mean())
    # CTRL-COVER (descriptive): fraction of tokens with an EMPTY S_tau, per tau (q is L2's, differently calibrated from C1's)
    q = q_from_logits(inp.logits)
    ctrl["CTRL-COVER_empty_set_rate"] = {str(t): float((~(q >= np.float32(t)).any(1)).mean()) for t in EL.TAU_GRID}
    # CTRL-SHUF: every token's label set replaced by another token's (Sattolo derangement, seed 20261127); the whole fit must NOT read PASS-CV
    perm = sattolo(len(inp.token), SHUF_SEED)
    shuf = Inputs(inp.token, inp.log, inp.fold, inp.logits, inp.props8, {k: v[perm] for k, v in inp.vals.items()}, inp.pick, dict(inp.meta))
    r = run_fit(shuf, rule, cands, with_controls=False)
    ctrl["CTRL-SHUF_outcome"] = r["outcome"]
    ctrl["CTRL-SHUF"] = bool(r["outcome"] != "PASS-CV")
    ctrl["CTRL-CODE"] = ctrl_code()["pass"]
    return ctrl


def frozen_params(rep: dict, index_sha256, extra=None) -> dict:
    if rep["outcome"] != "PASS-CV":
        raise ValueError("no frozen params unless PASS-CV")
    return {"surrogate": rep["chosen"]["surrogate"], "tau": rep["chosen"]["tau"], "fit_outcome": rep["outcome"], "tie_rule": "exact float32 g equality; L2 pick if tied else argmax aggregate_v1 over tied",
            "empty_set": "Level 2 pick", "q": "Level 2 scorer sigmoid probabilities, rows NC, DAC, TTC, DDC", "index_sha256": index_sha256, "meta": rep["meta"],
            "code_sha256": {n: sha256_file(os.path.join(HERE, n)) for n in ("l3sh_lib.py", "l3sh_fit.py", "l3sh_read.py")}, "frozen_epgeom_sha256": FROZEN_SHA, **(extra or {})}
