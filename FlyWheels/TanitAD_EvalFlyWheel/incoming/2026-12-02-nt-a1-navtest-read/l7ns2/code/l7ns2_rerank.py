#!/usr/bin/env python3
"""l7ns2_rerank -- L7-NS-2 READ (PREREG_L7NS2_TRAINBANK.md, sections 3, 4, 5, 6-evaluation-side, 8).  CPU only.

A re-ranker over A1's fan, trained on the 5,000-token navtrain-TRAIN fan bank, scored on the 2,089-token held-out sample.  Everything that defines
the model is IMPORTED from L7-NS-1 (``l7ns1_rerank``: the 407-feature builder = 23 sealed + 384 q, HGB parameters through ``l7ns0_rerank.HGB_PARAMS``,
the pick rule, G, the log-cluster bootstrap through ``fan_headroom.bootstrap_H``, C1 / C1-MUT / C4 / C5, F_train / F_inf, the paired cell, the outcome
table), so the feature names are identical by construction (and asserted equal to L7-NS-1's sealed list).

  python l7ns2_rerank.py --bank-fan BF --bank-q BQ --bank-scores BD --bank-tokens TRAINBANK_TOKENS.json --bank-check-tokens TRAINBANK_CHECK_TOKENS.json \
      --fan-s0 F0 --fan-s1 F1 --q-s0 Q0 --q-s1 Q1 --scores-s0 D0 --scores-s1 D1 --tokens-json SAMPLE_TOKENS.json --navsim-ci navsim_ci.py \
      --controls-dir K --l7ns1-picks L7NS1_OUT --prereg PREREG_L7NS2_TRAINBANK.md --out OUT [--smoke]

Order of events: (1) load + refusals (sample statistics must reproduce the banked E-NS-HEAD ones); (2) no-fit controls (K1-K7 records, C1, C1-MUT, C4 names,
C5, bank counts, disjointness re-check) -- if any fails the read STOPS (outcome null, failing controls named) unless ``--compute-anyway``; (3) the section-3
in-sample check; (4) fits: C4 leak arm, then per training seed {0, 1} ONE fit on all bank tokens predicting both inference seeds; (5) cells, F_train, F_inf,
outcome; (6) beside items: paired G2 - G1, q-only ablation, per-subscore gaps, learning curve + section-8 rule.
Exit codes: 0 outcome drawn, 2 refused (incomplete / non-reproducing input), 3 stopped on a failing control (outcome null).
"""
from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
X2POD = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.environ.get("L7NS1_CODE", ""), os.path.join(X2POD, "l7ns1_build", "code")):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)
import l7ns1_rerank as R1  # noqa: E402  (the L7-NS-1 kit, unedited; imports l7ns0_rerank and fan_headroom)

R0 = R1.R0
FH = R0.FH
PREREG = "PREREG_L7NS2_TRAINBANK.md"
N_CAND = R0.N_CAND
INF_SEEDS = R0.INF_SEEDS
TRAIN_SEEDS = R0.TRAIN_SEEDS
Q_DIM = 384                                                  # A1's pre-graft refine query (measured d=384 on the dev-box smoke)
SEALED_NAMES = list(R1.SEALED_NAMES)
N_FEATURES = len(SEALED_NAMES) + Q_DIM                       # 407
LEAK_FRAC = R0.LEAK_FRAC
RETRY_SLEEP_S = 60.0
N_RETRY = 30

# Section 3 band constants (sealed): 1.0 = max(2 x F_H 0.226, 1.0)
BAND_OWN_PDMS = 1.0
BAND_H = 1.0
BAND_SPEARMAN = 0.05
# The sample s0 reference values of E-NS-HEAD, read from FANHEAD_VERDICT.json (beside/s0): mean_pdms_x100.own, H, spearman mean, frac_own_is_oracle_value.
# The prereg prints them as 89.67 / 9.97 / 0.499 / 0.410; the exact banked values are used so the 1e-3 tolerance is meaningful (INHERITED, banked JSON).
SAMPLE_REF = {"own_pdms_x100": 89.6729, "H": 9.9736, "spearman": 0.4986865306883603, "share_own_reaches_oracle": 0.409765}
_SAMPLE_REF_ORIG = dict(SAMPLE_REF)
SAMPLE_REF_PRINTED = {"own_pdms_x100": (89.67, 2), "H": (9.97, 2), "spearman": (0.499, 3), "share_own_reaches_oracle": (0.410, 3)}
SAMPLE_REF_TOL = 1e-3
STAT_KEYS = ("own_pdms_x100", "H", "spearman", "share_own_reaches_oracle")

CURVE_FRACS = (0.25, 0.5, 1.0)                               # 50 / 100 / 200 logs of the 200-log bank
CURVE_STEP_MIN = 0.5                                         # section 8: G(100 %) - G(50 %) > +0.5 PDMS -> 20k bank
draw_outcome = R0.draw_outcome                              # the L7-NS-0 / L7-NS-1 outcome table, unchanged (sec. 5)
K_NAMES = ("K1", "K2", "K3", "K4", "K5", "K6", "K7")


# =====================================================================================================================
# the 407-name identity with L7-NS-1
# =====================================================================================================================
def expected_names(d: int = Q_DIM) -> list:
    """L7-NS-1's sealed list: the 23 sealed fan names then q_000 .. q_<d-1> (typed from L7-NS-1's own constants, not from this module's builder)."""
    return list(R1.SEALED_NAMES) + R1.q_names(d)


def c4_names_407(names, d: int) -> dict:
    ref = R1.c4_features_q(names, d)
    eq = list(names) == expected_names(d)
    return {**ref, "names_equal_l7ns1_sealed_list": bool(eq), "n_expected": 23 + d, "pass": bool(ref["pass"] and eq and len(names) == 23 + d)}


# =====================================================================================================================
# features, FEAT_DTYPE (float64, as L7-NS-1), chunked (bounded memory); rows token-major like L7-NS-1
# =====================================================================================================================
#: MM 2026-12-04: float64, NOT float32. The sealed prereg says "exactly L7-NS-1's builder", and L7-NS-1's X is float64; sklearn's HGB
#: converts X to float64 internally anyway, so float32 storage saved no peak memory and only added a rounding step. The name
#: build_X32 is kept for the existing tests; it means "the chunked builder", not the dtype.
FEAT_DTYPE = np.float64


def build_X32(fan: dict, q, chunk: int = 250) -> tuple:
    """(X [n*149, 23 + d] FEAT_DTYPE, names) = L7-NS-1's ``build_all_features`` applied per token chunk.  Every feature is per-token (own pick, rank, fan
    context), so chunking changes nothing; the values equal L7-NS-1's builder output exactly (tested)."""
    n = len(fan["token"])
    q = np.asarray(q)
    assert q.ndim == 3 and q.shape[0] == n and q.shape[1] == N_CAND, (q.shape, n)
    out, names = None, None
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        sub = {k: np.asarray(fan[k])[a:b] for k in R0.FAN_KEYS_USED}
        Xc, nm = R1.build_all_features(sub, q[a:b])
        if out is None:
            out = np.empty((n * N_CAND, Xc.shape[1]), FEAT_DTYPE)
            names = nm
        assert nm == names
        out[a * N_CAND:b * N_CAND] = Xc.astype(FEAT_DTYPE)
    return out, names


# =====================================================================================================================
# model: fit once, predict many (the same estimator as R0.fit_predict, with L7-NS-1's MemoryError retry)
# =====================================================================================================================
def fit_predict_multi(X_train, y_train, X_tests, seed: int) -> list:
    """HistGradientBoostingRegressor(random_state=seed, **R0.HGB_PARAMS) -- exactly ``R0.fit_predict`` -- fitted ONCE, then ``predict`` on each of X_tests.
    A fixed-seed fit is deterministic, so refitting after a MemoryError (shared dev box) changes no number: retry up to N_RETRY x RETRY_SLEEP_S."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    for attempt in range(1, N_RETRY + 1):
        try:
            m = HistGradientBoostingRegressor(random_state=int(seed), **R0.HGB_PARAMS)
            m.fit(X_train, y_train)
            return [m.predict(X) for X in X_tests]
        except MemoryError as e:
            gc.collect()
            print(f"[mem] MemoryError in fit (attempt {attempt}/{N_RETRY}): {str(e)[:120]}; retry in {RETRY_SLEEP_S:g} s", flush=True)
            time.sleep(RETRY_SLEEP_S)
    raise MemoryError(f"fit_predict_multi: {N_RETRY} consecutive MemoryError retries")


def train_rows(X: np.ndarray, pdms: np.ndarray, tok_idx, cols=None) -> tuple:
    """(rows [m*149, k], y [m*149]) for the bank tokens ``tok_idx`` (None = all) and the feature columns ``cols`` (None = all)."""
    n = pdms.shape[0]
    if tok_idx is None or len(tok_idx) == n:
        Xr = X if cols is None else np.ascontiguousarray(X[:, cols])
        return Xr, pdms.reshape(-1)
    Xr = X.reshape(n, N_CAND, -1)[np.asarray(tok_idx)]
    if cols is not None:
        Xr = Xr[..., cols]
    return Xr.reshape(-1, Xr.shape[-1]), pdms[np.asarray(tok_idx)].reshape(-1)


# =====================================================================================================================
# section-8 learning curve: nested subsets of LOGS in the sampled order
# =====================================================================================================================
def curve_sizes(n_logs: int) -> dict:
    """{fraction: number of logs}: 25 / 50 / 100 % of the bank logs (50 / 100 / 200 of 200)."""
    return {f: int(round(f * n_logs)) for f in CURVE_FRACS}


def nested_log_subsets(log_names: list, n_logs_list) -> dict:
    """{k: set of the FIRST k logs in sampled order}; nested by construction (prefixes of one list)."""
    return {int(k): set(log_names[:int(k)]) for k in n_logs_list}


def curve_rule(G_half: dict, G_full: dict) -> dict:
    """Section 8: mean over inference seeds of G(100 %) - G(50 %) > +0.5 PDMS -> next lever = 20,000-token bank (800 logs); otherwise more bank is not the
    lever and the next lever is TRAINING the selection head with the PDMS target (an A1 fine-tune; architecture + compute = PI go)."""
    d = {sd: float(G_full[sd] - G_half[sd]) for sd in INF_SEEDS}
    m = float(np.mean(list(d.values())))
    big = m > CURVE_STEP_MIN
    return {"delta_G_100pct_minus_50pct_per_inference_seed": d, "mean_delta": m, "threshold": CURVE_STEP_MIN, "more_bank_is_the_lever": bool(big),
            "next_lever": ("20,000-token bank (same rule, 800 logs)" if big else "TRAIN the selection head with the PDMS target (A1 fine-tune; architecture + compute = PI go)")}


# =====================================================================================================================
# section-3 in-sample check
# =====================================================================================================================
def per_token_spearman(score: np.ndarray, pdms: np.ndarray) -> np.ndarray:
    """Within-token Spearman (FH.average_rank), NaN where either side is constant: the per-token values whose mean is ``FH.spearman_within_token``."""
    out = np.full(len(score), np.nan)
    for i, (s, p) in enumerate(zip(score, pdms)):
        if np.ptp(s) == 0 or np.ptp(p) == 0:
            continue
        a, b = FH.average_rank(s), FH.average_rank(p)
        a, b = a - a.mean(), b - b.mean()
        out[i] = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    return out


def token_stats(pdms: np.ndarray, sel: np.ndarray, sel_score: np.ndarray) -> dict:
    """Per-token vectors of the four instruments (NaN-bearing for Spearman); their means are the section-3 statistics."""
    own, orc, _ = FH.own_and_oracle(pdms, sel)
    return {"own_pdms_x100": 100.0 * own, "H": 100.0 * (orc - own), "spearman": per_token_spearman(np.asarray(sel_score, np.float64), pdms),
            "share_own_reaches_oracle": (own >= orc - 1e-12).astype(np.float64)}


def stat_means(ts: dict) -> dict:
    return {k: float(np.nanmean(v)) if np.isfinite(v).any() else None for k, v in ts.items()}


def _per_log_sums(vals: np.ndarray, logs) -> tuple:
    names = sorted(set(map(str, logs)))
    pos = {n: i for i, n in enumerate(names)}
    s, c = np.zeros(len(names)), np.zeros(len(names))
    for v, lg in zip(vals, logs):
        if np.isfinite(v):
            s[pos[str(lg)]] += v
            c[pos[str(lg)]] += 1
    return s, c


def unpaired_log_bootstrap(ts_a: dict, logs_a, ts_b: dict, logs_b, n_boot: int = 2000, seed: int = 0) -> dict:
    """Difference of each statistic (A minus B): the two groups are DIFFERENT tokens, so their logs are resampled INDEPENDENTLY (unpaired log-cluster bootstrap,
    B 2000, seed 0).  Single-stage aggregation = sum over the drawn logs / count over the drawn logs (the same ratio the single-stage log bootstrap uses).
    Group A's draw is made first from one RandomState(seed), then group B's."""
    rng = np.random.RandomState(seed)
    la, lb = len(set(map(str, logs_a))), len(set(map(str, logs_b)))
    ia = rng.randint(0, la, (n_boot, la))
    ib = rng.randint(0, lb, (n_boot, lb))
    res = {}
    for k in STAT_KEYS:
        sa, ca = _per_log_sums(ts_a[k], logs_a)
        sb, cb = _per_log_sums(ts_b[k], logs_b)
        with np.errstate(invalid="ignore", divide="ignore"):
            ma = sa[ia].sum(1) / ca[ia].sum(1)
            mb = sb[ib].sum(1) / cb[ib].sum(1)
        d = ma - mb
        point = float(sa.sum() / ca.sum() - sb.sum() / cb.sum())
        res[k] = {"delta_point": point, "lo": float(np.nanpercentile(d, 2.5)), "hi": float(np.nanpercentile(d, 97.5)), "n_boot": n_boot, "seed": seed,
                  "n_logs_a": la, "n_logs_b": lb}
    return res


def in_sample_verdict(delta: dict) -> dict:
    """SAME iff |d own PDMS| <= 1.0 and |d H| <= 1.0 and |d Spearman| <= 0.05 (point differences, bank check subset minus sample s0); else SHIFT."""
    bands = {"own_pdms_x100": BAND_OWN_PDMS, "H": BAND_H, "spearman": BAND_SPEARMAN}
    inside = {k: bool(abs(delta[k]) <= b + 1e-12) for k, b in bands.items()}
    return {"bands": bands, "delta": {k: float(delta[k]) for k in bands}, "inside_band": inside, "verdict": ("SAME" if all(inside.values()) else "SHIFT")}


def sample_reproduction(stats: dict, ref: dict = None, tol: float = SAMPLE_REF_TOL) -> dict:
    """The recomputed sample-s0 statistics must reproduce E-NS-HEAD's within ``tol`` (and round to the prereg's printed 89.67 / 9.97 / 0.499 / 0.410).  A mismatch
    is a refusal (the caller raises)."""
    ref = SAMPLE_REF if ref is None else ref
    rows, ok = {}, True
    for k in STAT_KEYS:
        have, want = stats[k], ref[k]
        within = have is not None and abs(have - want) <= tol
        pr = SAMPLE_REF_PRINTED.get(k)
        printed_ok = True if pr is None or ref != _SAMPLE_REF_ORIG else bool(have is not None and round(have, pr[1]) == pr[0])
        rows[k] = {"recomputed": have, "banked_reference": want, "abs_diff": (None if have is None else abs(have - want)), "within_tol": bool(within),
                   "rounds_to_prereg_printed_value": printed_ok}
        ok = ok and within and printed_ok
    return {"tol": tol, "rows": rows, "pass": bool(ok)}


# =====================================================================================================================
# the K1-K7 records
# =====================================================================================================================
def load_k_records(controls_dir: str) -> dict:
    """{K1..K7: control dict}: one ``K<n>*.json`` per control in ``controls_dir``, each with ``"pass"``.  Missing, ambiguous, unreadable or ``pass`` not exactly True
    is a FAIL (and the outcome is then null)."""
    out = {}
    files = sorted(glob.glob(os.path.join(controls_dir, "*.json"))) if controls_dir and os.path.isdir(controls_dir) else []
    for k in K_NAMES:
        rx = re.compile(rf"^{k}(?![0-9])[^/\\]*\.json$", re.I)
        hit = [f for f in files if rx.match(os.path.basename(f))]
        if len(hit) != 1:
            out[k] = {"pass": False, "status": "MISSING" if not hit else "AMBIGUOUS", "files": [os.path.basename(f) for f in hit],
                      "reason": f"{len(hit)} record(s) matching {k}*.json in {controls_dir!r}"}
            continue
        try:
            rec = json.load(open(hit[0], encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            out[k] = {"pass": False, "status": "UNREADABLE", "file": hit[0], "reason": repr(e)[:200]}
            continue
        ok = isinstance(rec, dict) and rec.get("pass") is True
        out[k] = {"pass": bool(ok), "status": "RECORD", "file": hit[0], "file_sha256": FH.sha256_file(hit[0]),
                  "record_keys": sorted(rec) if isinstance(rec, dict) else None,
                  "evaluation_set": (rec.get("evaluation_set") if isinstance(rec, dict) else None)}
    return out


#: MM 2026-12-04: the two evaluation sets of PREREG_L7NS2 K5. "pod" = the banked E-NS-HEAD sample fans + scores; "devbox" = the dev-box sample fans (both
#: seeds) re-scored with a dev-box sample metric cache. K5's record routes the DECISION; the prereg reports BOTH when K5 routes to the dev box.
EVAL_SETS = ("pod", "devbox")
REPORTED_NOT_DECIDING = "REPORTED_NOT_DECIDING_K5_DEVBOX"


def k5_routing(k5: dict, evaluation_set: str) -> dict:
    """K5 routes the decision (prereg sec. K5): a passing record => the POD set decides; a failing record that names ``evaluation_set: devbox`` => the DEV-BOX
    set decides and both are reported.  Here K5 passes iff THIS read is on the routed set.  A missing / unreadable / unrouted record routes nowhere (fails
    in both modes)."""
    k5 = dict(k5)
    routed = None
    if k5.get("status") == "RECORD":
        routed = "pod" if k5.get("pass") is True else k5.get("evaluation_set")
    k5["record_pass"] = k5.get("pass")
    k5["routed_to"] = routed
    k5["this_read"] = evaluation_set
    k5["pass"] = bool(routed in EVAL_SETS and routed == evaluation_set)
    if k5["pass"]:
        k5["role"] = "this read is the DECIDING evaluation"
    elif routed in EVAL_SETS:
        k5["role"] = f"REPORTED, NOT DECIDING: K5 routed the decision to the {routed} set"
    else:
        k5["role"] = "K5 record missing / unreadable / names no evaluation set: no read decides"
    return k5


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def devsample_identity(cov_path: str, fan_paths: dict) -> dict:
    """devbox read: the dev-box sample set's coverage record (chain/s7_devsample.py: every token x 149 candidates scored and finite, every token cached) must
    pass, per seed, and name exactly the fan files this read loads (md5)."""
    if not cov_path or not os.path.exists(cov_path):
        return {"pass": False, "reason": f"no dev-box sample coverage record at {cov_path!r}"}
    try:
        rec = load_json(cov_path)
    except Exception as e:  # noqa: BLE001
        return {"pass": False, "reason": f"unreadable coverage record: {e!r}"[:200]}
    ok = rec.get("pass") is True
    rows = {}
    for sd, p in fan_paths.items():
        r = (rec.get("per_seed") or {}).get(sd) or {}
        m = _md5(p) if os.path.exists(p) else None
        rows[sd] = {"fan": p, "md5": m, "record_md5": r.get("fan_md5"), "md5_equal": bool(m is not None and m == r.get("fan_md5")), "record_pass": r.get("pass")}
        ok = ok and rows[sd]["md5_equal"] and r.get("pass") is True
    return {"record": cov_path, "record_sha256": FH.sha256_file(cov_path), "record_pass": rec.get("pass"), "rows": rows, "pass": bool(ok)}


# =====================================================================================================================
# small controls computed here
# =====================================================================================================================
def bank_counts(tokens, sub, tok_doc: dict, sd_name="bank") -> dict:
    """The bank side of C5: every bank-file token is in the bank token file exactly once (and vice versa), scores 149 x finite, all 7 subscores present."""
    want = [str(t) for t in tok_doc["tokens"]]
    fin = {s: bool(np.isfinite(v).all()) for s, v in sub.items()}
    shp = {s: list(v.shape) for s, v in sub.items()}
    ok = (len(tokens) == len(set(tokens)) and set(tokens) == set(want) and len(tokens) == len(want)
          and all(v.shape == (len(tokens), N_CAND) for v in sub.values()) and all(fin.values()) and set(sub) >= set(FH.SUBS))
    return {"which": sd_name, "n_tokens": len(tokens), "n_in_token_file": len(want), "tokens_equal_token_file": bool(set(tokens) == set(want)),
            "scores_shapes": shp, "scores_finite": fin, "pass": bool(ok)}


def disjoint_recheck(bank_logs, sample_logs, bank_tokens, sample_tokens) -> dict:
    lo = sorted(set(bank_logs) & set(sample_logs))
    to = sorted(set(bank_tokens) & set(sample_tokens))
    return {"bank_logs_and_sample_logs": lo[:5], "n_log_overlap": len(lo), "n_token_overlap": len(to), "pass": bool(not lo and not to)}


def load_json(path):
    return json.load(open(path, encoding="utf-8"))


def write_picks(out_dir: str, name: str, tokens, pick, sel) -> str:
    """Same schema as L7-NS-1 (``token`` str array, ``pick_idx`` int64, ``sel_idx`` int64), so the pod families script can consume them."""
    p = os.path.join(out_dir, f"picks_{name}.npz")
    np.savez(p, token=np.asarray(tokens), pick_idx=np.asarray(pick, np.int64), sel_idx=np.asarray(sel, np.int64))
    return p


def cell_stats(pdms, sub, sel, pick, logs, ci) -> dict:
    gp = R0.gap100(pdms, pick, sel)
    bs = FH.bootstrap_H(gp, logs, ci)
    ar = np.arange(len(pick))
    per_sub = {s: round(float(100.0 * (sub[s][ar, pick] - sub[s][ar, sel]).mean()), 4) for s in FH.BESIDE_SUBS + ("pdms",)}
    _, orc, _ = FH.own_and_oracle(pdms, sel)
    own = pdms[ar, sel]
    H = float(100.0 * (orc - own).mean())
    G = float(gp.mean())
    return {"G": G, "gap": gp, "interval": bs, "H_same_tokens": H, "captured_share_G_over_H": (G / H if H else None),
            "frac_pick_ne_own": float((pick != sel).mean()), "per_subscore_gap_pick_minus_own_x100": per_sub}


# =====================================================================================================================
# the read
# =====================================================================================================================
def _load_side(fan_path, q_path, scores_dir, token_log, smoke, label):
    fan = FH.load_fan(fan_path)
    zq = np.load(q_path, allow_pickle=False)
    if "synthetic" in zq.files and not smoke:
        raise FH.ReadRefused(f"{q_path} ({label}) is SYNTHETIC test data: refused outside --smoke")
    toks = [str(t) for t in fan["token"]]
    miss = [t for t in toks if t not in token_log]
    if miss:
        raise FH.ReadRefused(f"{label}: {len(miss)} fan tokens have no log in the token file (e.g. {miss[:2]})")
    sub, missing = FH.load_scores(scores_dir, toks)
    if sub is None:
        raise FH.ReadRefused(f"{label}: {len(missing)} fan tokens without a score file (e.g. {missing[:2]})")
    return {"fan": fan, "q": zq["q"], "qtok": [str(t) for t in zq["token"]], "tokens": toks, "sub": sub, "sel": np.asarray(fan["sel_idx"], np.int64),
            "logs": [token_log[t] for t in toks], "pdms": sub["pdms"], "ss": np.asarray(fan["sel_score"], np.float64)}


def run(args) -> dict:
    t_start = time.time()
    out = args.out
    os.makedirs(out, exist_ok=True)

    def log(s):
        print(f"[{time.time() - t_start:7.1f}s] {s}", flush=True)

    smoke = bool(args.smoke)
    sample_doc = load_json(args.tokens_json)
    s_token_log = {str(k): v for k, v in sample_doc["token_log"].items()}
    bank_doc = load_json(args.bank_tokens)
    b_token_log = {str(k): v for k, v in bank_doc["token_log"].items()}
    check_doc = load_json(args.bank_check_tokens)
    bank_log_order = list(bank_doc["log_names"])              # the sampled order (rank 0 first): the learning curve's "first logs"
    R0._ensure_taniteval_importable(args.navsim_ci)
    ci = FH.load_navsim_ci(args.navsim_ci)
    res = {"prereg": PREREG, "prereg_sha256": FH.sha256_file(args.prereg) if args.prereg else None, "smoke": smoke, "evaluation_set": args.evaluation_set,
           "inherits": "PREREG_L7NS1_QRERANK.md + AMENDMENT-1 (features, HGB, controls), PREREG_L7NS0_RERANK.md + AMENDMENT-1 (outcome table)",
           "tier": "T1-family NAVSIM v1.1 PDMS, non-reactive open loop, Stage A: scorer trained on the navtrain-TRAIN fan bank, scored on the navtrain selection sample "
                   "on which A1 was chosen; not a navtest number",
           "estimator": "navsim_log_cluster_bootstrap over the sample's logs (B 2000, seed 0, single stage) via fan_headroom.bootstrap_H: answers 'would another draw of "
                        "sample LOGS say this'; blind to training and inference variance and to the bank draw (H-ESTIM-SEED-1; prereg sec. 9). In-sample differences: "
                        "UNPAIRED log-cluster bootstrap (B 2000, seed 0).",
           "hgb_params": dict(R0.HGB_PARAMS, random_state="<training seed>"), "n_features": N_FEATURES, "sealed_feature_names": SEALED_NAMES}
    # ---- (1) load
    bank = _load_side(args.bank_fan, args.bank_q, args.bank_scores, b_token_log, smoke, "bank")
    data = {sd: _load_side(getattr(args, f"fan_{sd}"), getattr(args, f"q_{sd}"), getattr(args, f"scores_{sd}"), s_token_log, smoke, sd) for sd in INF_SEEDS}
    nd = int(bank["q"].shape[-1])
    log(f"loaded bank {len(bank['tokens'])} tokens, sample {[len(d['tokens']) for d in data.values()]}; d={nd}")
    if not smoke and nd != args.expect_d:
        raise FH.ReadRefused(f"bank q has d={nd}, expected {args.expect_d}")
    # ---- (1b) the in-sample check statistics; the sample s0 must reproduce E-NS-HEAD's (a mismatch is a refusal)
    s0 = data["s0"]
    ts_sample = token_stats(s0["pdms"], s0["sel"], s0["ss"])
    sample_stats = stat_means(ts_sample)
    chk_tokens = [str(t) for t in check_doc["tokens"]]
    pos_b = {t: i for i, t in enumerate(bank["tokens"])}
    if any(t not in pos_b for t in chk_tokens):
        raise FH.ReadRefused("the check-subset file has tokens that are not in the bank fan")
    chk_idx = np.asarray(sorted(pos_b[t] for t in chk_tokens))
    ts_bank_all = token_stats(bank["pdms"], bank["sel"], bank["ss"])
    ts_check = {k: v[chk_idx] for k, v in ts_bank_all.items()}
    repro = sample_reproduction(sample_stats)
    res["sample_reproduction"] = repro
    if args.evaluation_set == "devbox":
        # the dev-box sample is a different device's fans: it is not expected to reproduce E-NS-HEAD's pod statistics; its identity is checked instead
        # (DEVSAMPLE_identity, a no-fit control below) and this comparison is reported
        repro["role"] = "INFORMATIONAL (evaluation set = dev box, K5): the dev-box sample s0 vs E-NS-HEAD's pod statistics; not a refusal"
    elif not repro["pass"] and not smoke:
        raise FH.ReadRefused(f"the sample s0 statistics do not reproduce E-NS-HEAD's: {json.dumps(repro['rows'])[:600]}")
    check_logs = [bank["logs"][i] for i in chk_idx]
    delta = unpaired_log_bootstrap(ts_check, check_logs, ts_sample, s0["logs"])
    in_sample = {"check_subset": {"n_tokens": int(len(chk_idx)), "n_logs": len(set(check_logs)), **stat_means(ts_check)},
                 "sample_s0": {"n_tokens": len(s0["tokens"]), "n_logs": len(set(s0["logs"])), **sample_stats},
                 "delta_check_minus_sample": delta, "estimator": "unpaired log-cluster bootstrap, B 2000, seed 0",
                 **in_sample_verdict({k: delta[k]["delta_point"] for k in ("own_pdms_x100", "H", "spearman")}),
                 "delta_share_own_reaches_oracle": delta["share_own_reaches_oracle"]["delta_point"]}
    res["in_sample_check"] = in_sample
    log(f"in-sample check: {in_sample['verdict']} {in_sample['delta']}")
    # ---- (2) no-fit controls
    controls = dict(load_k_records(args.controls_dir))
    controls["K5"] = k5_routing(controls["K5"], args.evaluation_set)
    if args.evaluation_set == "devbox":
        controls["DEVSAMPLE_identity"] = devsample_identity(args.devsample_coverage, {"s0": args.fan_s0, "s1": args.fan_s1})
    for sd in INF_SEEDS:
        d = data[sd]
        controls[f"C5_{sd}"] = R0.c5_counts(d["tokens"], d["sub"], args.expected_n, sd)
        controls[f"C5_{sd}"]["tokens_equal_tokens_json_sample"] = bool(set(d["tokens"]) == set(sample_doc["tokens"]) and len(d["tokens"]) == len(set(d["tokens"])))
        controls[f"C5_{sd}"]["pass"] = bool(controls[f"C5_{sd}"]["pass"] and controls[f"C5_{sd}"]["tokens_equal_tokens_json_sample"])
        controls[f"Q3_{sd}"] = R1.q3_shape(d["q"], len(d["tokens"]) if smoke else args.expected_n, (nd if sd == "s1" else None), d["qtok"], d["tokens"])
        controls[f"C1_{sd}"] = R0.c1_identity(d["ss"], d["sel"], d["pdms"], variant="amendment1")
        controls[f"C1_MUT_{sd}"] = R0.c1_identity(d["ss"], d["sel"], d["pdms"], mutate=True)
    controls["Q3_bank"] = R1.q3_shape(bank["q"], len(bank["tokens"]), nd, bank["qtok"], bank["tokens"])
    controls["C5_bank"] = bank_counts(bank["tokens"], bank["sub"], bank_doc)
    controls["K2_recheck_disjoint"] = disjoint_recheck(set(bank["logs"]), set(s0["logs"]), set(bank["tokens"]), set(s0["tokens"]))
    controls["bank_logs_equal_log_names"] = {"pass": bool(set(bank["logs"]) == set(bank_log_order) and len(bank_log_order) == len(set(bank_log_order))),
                                             "n_log_names": len(bank_log_order)}
    # ---- features (FEAT_DTYPE float64, chunked), q dropped as soon as X is built
    t0 = time.time()
    Xb, names = build_X32(bank["fan"], bank["q"])
    bank["q"] = None
    Xs = {}
    for sd in INF_SEEDS:
        Xs[sd], nm = build_X32(data[sd]["fan"], data[sd]["q"])
        assert nm == names
        data[sd]["q"] = None
    gc.collect()
    controls["C4_features"] = c4_names_407(names, nd)
    log(f"features built {Xb.shape} + {[x.shape for x in Xs.values()]} {np.dtype(FEAT_DTYPE).name} in {time.time() - t0:.1f}s")
    res["controls"] = controls
    res["controls_all_pass_no_fit"] = bool(all(c["pass"] for c in controls.values()))
    log("no-fit controls: " + ", ".join(f"{k}={'PASS' if v['pass'] else 'FAIL'}" for k, v in controls.items()))
    res["d"] = nd
    res["inputs"] = {k: getattr(args, k) for k in ("bank_fan", "bank_q", "bank_scores", "bank_tokens", "bank_check_tokens", "fan_s0", "fan_s1", "q_s0", "q_s1",
                                                    "scores_s0", "scores_s1", "tokens_json", "navsim_ci", "controls_dir", "l7ns1_picks", "prereg")}
    res["inputs_sha256"] = {k: FH.sha256_file(getattr(args, k)) for k in ("bank_fan", "bank_q", "bank_tokens", "bank_check_tokens", "fan_s0", "fan_s1", "q_s0", "q_s1",
                                                                          "tokens_json", "navsim_ci")}
    res["inputs_sha256"]["fan_headroom.py"] = FH.sha256_file(FH.__file__)
    res["inputs_sha256"]["l7ns0_rerank.py"] = FH.sha256_file(R0.__file__)
    res["inputs_sha256"]["l7ns1_rerank.py"] = FH.sha256_file(R1.__file__)
    res["inputs_sha256"]["l7ns2_rerank.py"] = FH.sha256_file(os.path.abspath(__file__))
    # a POD read after K5 routed the decision to the dev box is still computed: the prereg reports BOTH evaluations (this one not deciding)
    reported_only = bool(args.evaluation_set == "pod" and controls["K5"].get("routed_to") == "devbox"
                         and [k for k, v in controls.items() if not v["pass"]] == ["K5"])
    if not res["controls_all_pass_no_fit"] and not args.compute_anyway and not reported_only:
        failing = [k for k, v in controls.items() if not v["pass"]]
        res.update({"controls_all_pass": False, "failing_controls": failing, "outcome": None, "outcome_status": "NO_OUTCOME_DRAWN_CONTROL_FAILED", "G": {},
                    "stopped_before_fits": True, "wall_s": round(time.time() - t_start, 1)})
        log(f"STOP: failing controls {failing}; no fit run (use --compute-anyway to compute the UNADMISSIBLE numbers)")
        return res
    # ---- (3) fits
    n_b = len(bank["tokens"])
    mtt = args.max_train_tokens if smoke else 0
    rng = np.random.RandomState(12345)

    def cap(tok_idx):
        tok_idx = np.arange(n_b) if tok_idx is None else np.asarray(tok_idx)
        if mtt and len(tok_idx) > mtt:
            return np.sort(rng.choice(tok_idx, mtt, replace=False))
        return tok_idx

    fit_times = []

    def fit_eval(tok_idx, seed, cols=None, label=""):
        tr = cap(tok_idx)
        t = time.time()
        Xtr, ytr = train_rows(Xb, bank["pdms"], tr, cols)
        Xte = [Xs[sd] if cols is None else np.ascontiguousarray(Xs[sd][:, cols]) for sd in INF_SEEDS]
        preds = fit_predict_multi(Xtr, ytr, Xte, seed)
        fit_times.append(time.time() - t)
        log(f"  fit {label} seed={seed} train_tok={len(tr)} {fit_times[-1]:.1f}s")
        return {sd: p.reshape(-1, N_CAND) for sd, p in zip(INF_SEEDS, preds)}

    # C4 leak arm: the TRUE pdms appended as a feature on both sides (bank rows train, sample s0 rows evaluate)
    log("C4 leak arm (true pdms as the 408th feature; training seed 0, evaluated on the sample s0)")
    tr = cap(None)
    Xl_b = np.concatenate([Xb.reshape(n_b, N_CAND, -1)[tr].reshape(-1, Xb.shape[1]), bank["pdms"][tr].reshape(-1, 1).astype(FEAT_DTYPE)], axis=1)
    Xl_s = np.concatenate([Xs["s0"], s0["pdms"].reshape(-1, 1).astype(FEAT_DTYPE)], axis=1)
    pred_l = fit_predict_multi(Xl_b, bank["pdms"][tr].reshape(-1), [Xl_s], 0)[0].reshape(-1, N_CAND)
    del Xl_b, Xl_s
    gc.collect()
    pk = R0.pick_from_pred(pred_l, s0["ss"])
    g_leak = float(R0.gap100(s0["pdms"], pk, s0["sel"]).mean())
    own, orc, _ = FH.own_and_oracle(s0["pdms"], s0["sel"])
    h_here = float(100.0 * (orc - own).mean())
    controls["C4_leak_arm"] = {"names": SEALED_NAMES + [f"q_000..q_{nd - 1:03d}", R0.LEAK_NAME], "n_features": len(SEALED_NAMES) + nd + 1, "G_leak": g_leak, "H_on_sample_s0": h_here,
                               "ratio": (g_leak / h_here if h_here else None), "bar": LEAK_FRAC, "n_tokens": int(len(pk)), "pass": bool(g_leak >= LEAK_FRAC * h_here)}
    log(f"  leak arm G={g_leak:.4f} H={h_here:.4f}")
    res["controls"] = controls
    res["controls_all_pass"] = bool(all(c["pass"] for c in controls.values()))
    res["failing_controls"] = [k for k, v in controls.items() if not v["pass"]]
    log(f"CONTROLS BEFORE OUTCOME: all_pass={res['controls_all_pass']} failing={res['failing_controls']}")
    # the main fits: ONE fit per training seed on ALL bank tokens, predicting both inference seeds
    cells = [(ts, sd) for ts in TRAIN_SEEDS for sd in INF_SEEDS]
    preds_main = {ts: fit_eval(None, ts, label="main(all bank tokens)") for ts in TRAIN_SEEDS}
    picks, G, lo, cellres = {}, {}, {}, {}
    for ts, sd in cells:
        d = data[sd]
        name = f"train{ts}_{sd}"
        pick = R0.pick_from_pred(preds_main[ts][sd], d["ss"])
        picks[(ts, sd)] = pick
        cs = cell_stats(d["pdms"], d["sub"], d["sel"], pick, d["logs"], ci)
        G[(ts, sd)] = cs["G"]
        lo[(ts, sd)] = cs["interval"].get("lo") if cs["interval"]["status"] == "OK" else None
        write_picks(out, name, d["tokens"], pick, d["sel"])
        cr = {"training_seed": ts, "inference_seed": sd, "n_tokens": len(d["tokens"]), **{k: v for k, v in cs.items() if k != "gap"}, "gap_vector_mean": float(cs["gap"].mean())}
        cr["paired_vs_l7ns1"] = paired_vs_l7ns1(args.l7ns1_picks, name, d, pick, cs["gap"], ci)
        if args.evaluation_set == "devbox":
            cr["paired_vs_l7ns1"]["evaluation_set_note"] = ("L7-NS-1's picks were made on the POD fans; here their candidate INDICES are scored on the dev-box fans "
                                                            "and scores (same anchors up to the K5 device difference)")
        cellres[name] = cr
        log(f"  {name}: G={cs['G']:.4f} lo={lo[(ts, sd)]} H={cs['H_same_tokens']:.4f} changed={cs['frac_pick_ne_own']:.3f} "
            f"G2-G1={cr['paired_vs_l7ns1'].get('mean_diff_G2_minus_G1')}")
    if args.skip_q_only:
        for c in cellres.values():
            c["q_only_ablation"] = {"status": "SKIPPED (--skip-q-only)"}
    else:
        qcols = list(range(len(SEALED_NAMES), len(SEALED_NAMES) + nd))
        for ts in TRAIN_SEEDS:
            pq = fit_eval(None, ts, cols=qcols, label="q-only")
            for sd in INF_SEEDS:
                d = data[sd]
                pkq = R0.pick_from_pred(pq[sd], d["ss"])
                gq = R0.gap100(d["pdms"], pkq, d["sel"])
                cellres[f"train{ts}_{sd}"]["q_only_ablation"] = {"status": "OK", "G": float(gq.mean()), "interval": FH.bootstrap_H(gq, d["logs"], ci),
                                                                  "frac_pick_ne_own": float((pkq != d["sel"]).mean()), "n_features": nd}
    res["cells"] = cellres
    f_train = {sd: abs(G[(0, sd)] - G[(1, sd)]) for sd in INF_SEEDS}
    f_inf = {ts: abs(G[(ts, "s0")] - G[(ts, "s1")]) for ts in TRAIN_SEEDS}
    res["F_train_per_inference_seed"] = f_train
    res["F_inf_per_training_seed"] = {str(k): v for k, v in f_inf.items()}
    od = draw_outcome(G, lo, f_train, f_inf, cells)
    res["outcome_rule_detail"] = od
    res["G"] = {f"train{ts}_{sd}": G[(ts, sd)] for ts, sd in cells}
    if smoke:
        res["outcome"], res["outcome_status"] = None, "SMOKE_NO_OUTCOME"
        res["outcome_if_it_were_a_full_read_UNADMISSIBLE"] = od["outcome"]
    elif res["controls_all_pass"]:
        res["outcome"], res["outcome_status"] = od["outcome"], "DRAWN"
    elif reported_only and res["failing_controls"] == ["K5"]:
        res["outcome"], res["outcome_status"] = None, REPORTED_NOT_DECIDING
        res["outcome_if_deciding"] = od["outcome"]
    else:
        res["outcome"], res["outcome_status"] = None, "NO_OUTCOME_DRAWN_CONTROL_FAILED"
        res["outcome_if_controls_had_passed_UNADMISSIBLE"] = od["outcome"]
    res["next_lever_if_not_pass"] = ("section 8: learning-curve rule below" + ("; SHIFT -> a bank from held-out logs or a less-trained snapshot" if in_sample["verdict"] == "SHIFT" else ""))
    # ---- (4) learning curve (training seed 0; nested first-k logs in sampled order; 100 % = the main seed-0 fit)
    if args.skip_curve:
        res["learning_curve"] = {"status": "SKIPPED (--skip-curve)"}
    else:
        sizes = curve_sizes(len(bank_log_order))
        subsets = nested_log_subsets(bank_log_order, sorted(set(sizes.values())))
        btl = np.asarray(bank["logs"])
        curve = {}
        for frac in CURVE_FRACS:
            k = sizes[frac]
            if frac == 1.0:
                pr = preds_main[0]
                n_tr = n_b
            else:
                tok_idx = np.where(np.isin(btl, list(subsets[k])))[0]
                pr = fit_eval(tok_idx, 0, label=f"curve {int(frac * 100)}% ({k} logs)")
                n_tr = int(len(tok_idx))
            row = {"n_logs": k, "n_train_tokens": n_tr}
            for sd in INF_SEEDS:
                d = data[sd]
                cs = cell_stats(d["pdms"], d["sub"], d["sel"], R0.pick_from_pred(pr[sd], d["ss"]), d["logs"], ci)
                row[sd] = {"G": cs["G"], "interval": cs["interval"], "frac_pick_ne_own": cs["frac_pick_ne_own"]}
            curve[f"{int(frac * 100)}pct"] = row
        # the rule: 100 % (all logs) minus 50 % (half the logs)
        res["learning_curve"] = {"curve": curve, "nested_by_log": all(subsets[a] <= subsets[b] for a, b in zip(sorted(subsets)[:-1], sorted(subsets)[1:])),
                                 "rule": curve_rule({sd: curve["50pct"][sd]["G"] for sd in INF_SEEDS}, {sd: curve["100pct"][sd]["G"] for sd in INF_SEEDS}),
                                 "training_seed": 0}
    res["fit_seconds"] = {"n_fits": len(fit_times) + 1, "per_fit": [round(t, 1) for t in fit_times]}
    res["wall_s"] = round(time.time() - t_start, 1)
    return res


def paired_vs_l7ns1(picks_dir: str, name: str, d: dict, pick: np.ndarray, gap_new: np.ndarray, ci) -> dict:
    """Beside: G2 - G1 on the same tokens, the paired log-cluster bootstrap of the per-token difference (``R1.paired_cell``)."""
    pp = os.path.join(picks_dir, f"picks_{name}.npz") if picks_dir else ""
    if not pp or not os.path.exists(pp):
        return {"status": "NOT_RUN", "reason": "no L7-NS-1 picks file for this cell"}
    z = np.load(pp, allow_pickle=False)
    pos = {str(t): i for i, t in enumerate(z["token"])}
    if not all(t in pos for t in d["tokens"]):
        return {"status": "UNAVAILABLE", "reason": "L7-NS-1 picks do not cover this cell's sample tokens"}
    j = np.asarray([pos[t] for t in d["tokens"]])
    pick1 = z["pick_idx"][j].astype(np.int64)
    gap1 = R0.gap100(d["pdms"], pick1, d["sel"])
    pc = R1.paired_cell(gap_new, gap1, d["logs"], ci)
    pc.update({"status": "OK", "mean_diff_G2_minus_G1": pc["mean_diff_G1_minus_G0"], "G2": pc["G1"], "G1": pc["G0"], "l7ns1_picks_file": pp,
               "l7ns1_sel_idx_equal": bool(np.array_equal(z["sel_idx"][j].astype(np.int64), d["sel"])), "frac_pick_ne_l7ns1_pick": float((pick != pick1).mean())})
    return pc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("bank-fan", "bank-q", "bank-scores", "bank-tokens", "bank-check-tokens", "fan-s0", "fan-s1", "q-s0", "q-s1", "scores-s0", "scores-s1", "tokens-json",
              "navsim-ci", "controls-dir", "prereg", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--l7ns1-picks", default="", help="dir with L7-NS-1's picks_train{0,1}_{s0,s1}.npz (paired G2 - G1)")
    ap.add_argument("--smoke", action="store_true", help="capped training tokens; synthetic q allowed; never an outcome; a non-reproducing sample is not a refusal")
    ap.add_argument("--max-train-tokens", type=int, default=500, help="smoke only: bank tokens per fit")
    ap.add_argument("--skip-q-only", action="store_true")
    ap.add_argument("--skip-curve", action="store_true")
    ap.add_argument("--compute-anyway", action="store_true", help="run the fits even when a no-fit control failed (numbers are then UNADMISSIBLE, no outcome)")
    ap.add_argument("--evaluation-set", choices=EVAL_SETS, default="pod",
                    help="pod = the banked E-NS-HEAD sample fans/scores; devbox = the dev-box sample fans (both seeds) + dev-box cache scores (K5 routes which decides)")
    ap.add_argument("--devsample-coverage", default="", help="devbox: controls/DEVSAMPLE_coverage.json from chain/s7_devsample.py (fan md5s per seed)")
    ap.add_argument("--expected-n", type=int, default=2089)
    ap.add_argument("--expect-d", type=int, default=Q_DIM)
    args = ap.parse_args(argv)
    try:
        res = run(args)
    except FH.ReadRefused as e:
        os.makedirs(args.out, exist_ok=True)
        res = {"outcome": None, "outcome_status": "NO_OUTCOME_DRAWN_INCOMPLETE_INPUT", "refused": str(e), "G": {}, "controls_all_pass": False}
        print("ZZL7NS2_REFUSED " + str(e), flush=True)
    with open(os.path.join(args.out, "L7NS2_VERDICT.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    lc = res.get("learning_curve", {})
    line = "ZZL7NS2 " + json.dumps({"outcome": res["outcome"], "status": res.get("outcome_status"), "evaluation_set": res.get("evaluation_set"),
                                    "outcome_if_deciding": res.get("outcome_if_deciding"), "G": {k: round(v, 4) for k, v in res["G"].items()},
                                    "controls_all_pass": res.get("controls_all_pass"), "failing_controls": res.get("failing_controls"),
                                    "in_sample": (res.get("in_sample_check") or {}).get("verdict"),
                                    "curve_mean_delta": (lc.get("rule") or {}).get("mean_delta"),
                                    "next_lever": (lc.get("rule") or {}).get("next_lever")})
    with open(os.path.join(args.out, "read.out"), "w", encoding="utf-8") as fh:
        fh.write(line + "\n")
    print(line, flush=True)
    st = res.get("outcome_status")
    return 2 if st == "NO_OUTCOME_DRAWN_INCOMPLETE_INPUT" else (3 if st == "NO_OUTCOME_DRAWN_CONTROL_FAILED" else 0)


if __name__ == "__main__":
    sys.exit(main())
