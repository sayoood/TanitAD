#!/usr/bin/env python3
"""l7ns1_rerank -- L7-NS-1 Stage A (PREREG_L7NS1_QRERANK.md): the L7-NS-0 re-ranker with ONE change, the input: the 23 sealed fan features + A1's own per-candidate query q
(d components, ``q_000 .. q_<d-1>``).  Everything else is imported from ``l7ns0_rerank`` (folds, HGB config, pick, G, bootstrap, C1 (AMENDMENT-1) .. C5, outcome rule).  CPU only.

  python l7ns1_rerank.py --fan-s0 F0 --fan-s1 F1 --q-s0 Q0 --q-s1 Q1 --scores-s0 D0 --scores-s1 D1 --tokens-json T.json --navsim-ci navsim_ci.py \
      --banked-verdict FANHEAD_VERDICT.json --q1-json Q1.json --q2-json Q2.json --l7ns0-picks DIR --out OUT [--smoke]

Added to the L7-NS-0 controls (all must PASS before an outcome is drawn): Q1 (q identity, read from Q1.json made by q_identity.py), Q2 (roll identity, Q2.json from
q_roll_identity.py), Q3 (q shape / finite / aligned with the fan, computed here).  Beside (never gating): G1 - G0 per cell paired against L7-NS-0's banked picks
(per-token difference of the x100 PDMS gaps through ``fan_headroom.bootstrap_H`` = the log-cluster bootstrap, B 2000, seed 0, single stage, i.e. a PAIRED log-cluster bootstrap
of the mean per-token difference), a q-only ablation, per-subscore gaps, captured share, fraction of picks changed.  ``--smoke``: fold 0 only, capped training tokens, Q1/Q2
optional, never an outcome.  A q file carrying a ``synthetic`` key is REFUSED outside ``--smoke``.
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.environ.get("L7NS0_CODE", ""), os.path.join(HERE, "..", "..", "l7ns0_build", "code")):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)
import l7ns0_rerank as R0  # noqa: E402  (the L7-NS-0 kit, unedited)

FH = R0.FH
PREREG = "PREREG_L7NS1_QRERANK.md"
N_CAND = R0.N_CAND
INF_SEEDS = R0.INF_SEEDS
TRAIN_SEEDS = R0.TRAIN_SEEDS
SEALED_NAMES = list(R0.FEATURE_NAMES)                      # the 23, in order
LEAK_NAME = R0.LEAK_NAME


def q_names(d: int) -> list:
    return [f"q_{i:03d}" for i in range(int(d))]


_FIT_PREDICT_ORIG = R0.fit_predict


def _fit_predict_retry(*a, **k):
    """MM 2026-12-03: the dev box is shared (other sessions' jobs hold >15 GB of commit), and two full reads died of MemoryError
    inside an HGB fit. A fixed-seed HGB fit is deterministic, so refitting from scratch after a MemoryError changes no number.
    Retries up to 30 x 60 s per fit, then re-raises."""
    for attempt in range(1, 31):
        try:
            return _FIT_PREDICT_ORIG(*a, **k)
        except MemoryError as e:  # numpy's _ArrayMemoryError subclasses MemoryError
            gc.collect()
            print(f"[mem] MemoryError in fit (attempt {attempt}/30): {str(e)[:120]}; retry in 60 s", flush=True)
            time.sleep(60)
    raise MemoryError("fit_predict: 30 consecutive MemoryError retries")


R0.fit_predict = _fit_predict_retry          # R0.cv_predictions resolves fit_predict through its module globals at call time


def build_q_features(q) -> np.ndarray:
    """q [n,149,d] -> [n*149, d] float64, rows token-major like ``build_features`` (row = token_i * 149 + candidate).  Takes q ONLY."""
    q = np.asarray(q)
    assert q.ndim == 3 and q.shape[1] == N_CAND, q.shape
    return q.reshape(-1, q.shape[2]).astype(np.float64)


def build_all_features(fan: dict, q) -> tuple:
    """(X [n*149, 23 + d], names) = the sealed 23 (L7-NS-0's builder, fan arrays only) followed by the d q columns."""
    X23, names23 = R0.build_features(fan)
    Xq = build_q_features(q)
    assert Xq.shape[0] == X23.shape[0], (Xq.shape, X23.shape)
    return np.concatenate([X23, Xq], axis=1), list(names23) + q_names(Xq.shape[1])


def c4_features_q(names, d: int) -> dict:
    p_fan = list(inspect.signature(R0.build_features).parameters)
    p_q = list(inspect.signature(build_q_features).parameters)
    want = SEALED_NAMES + q_names(d)
    ok = list(names) == want and p_fan == ["fan"] and p_q == ["q"]
    return {"names_equal_23_sealed_plus_q_columns_in_order": bool(list(names) == want), "n_features": len(names), "n_sealed": len(SEALED_NAMES), "d": int(d),
            "sealed_builder_signature": p_fan, "q_builder_signature": p_q, "pass": bool(ok)}


def q3_shape(q, n_expected: int, d_other=None, tokens=None, fan_tokens=None) -> dict:
    q = np.asarray(q)
    fin = bool(np.isfinite(q).all())
    shape_ok = q.ndim == 3 and q.shape[0] == n_expected and q.shape[1] == N_CAND
    d = int(q.shape[2]) if q.ndim == 3 else None
    same_d = d_other is None or d == d_other
    tok_ok = True if tokens is None else bool([str(t) for t in tokens] == [str(t) for t in fan_tokens])
    return {"shape": list(q.shape), "expected": [n_expected, N_CAND, "d"], "d": d, "finite": fin, "d_equal_across_seeds": bool(same_d),
            "tokens_equal_fan_tokens_in_order": tok_ok, "pass": bool(shape_ok and fin and same_d and tok_ok and d and d > 0)}


def paired_cell(gap_new: np.ndarray, gap_old: np.ndarray, logs, ci) -> dict:
    """G1 - G0 on the same tokens: bootstrap_H over the per-token difference of the x100 gaps (log-cluster, B 2000, seed 0, single stage)."""
    diff = np.asarray(gap_new, np.float64) - np.asarray(gap_old, np.float64)
    bs = FH.bootstrap_H(diff, logs, ci)
    return {"mean_diff_G1_minus_G0": float(diff.mean()), "G1": float(np.mean(gap_new)), "G0": float(np.mean(gap_old)), "interval": bs}


def load_json_maybe(path):
    if not path or not os.path.exists(path):
        return None
    return json.load(open(path, encoding="utf-8"))


def control_from_q1(q1: dict, qpaths: dict, smoke: bool) -> dict:
    if q1 is None:
        return {"pass": bool(smoke), "status": "NOT_RUN" + ("_SMOKE" if smoke else ""), "reason": "no --q1-json"}
    # MM 2026-12-03, PREREG_L7NS1_QRERANK.AMENDMENT-1: Q1 gates on the PRE-GRAFT form (head(q) vs the head's own output conf_pre);
    # a Q1.json produced under the strict form does not satisfy the amended control.
    ok = bool(q1.get("pass")) and q1.get("form") == "pre_graft"
    bind = {}
    for sd in INF_SEEDS:
        want = (q1.get("seeds", {}).get(sd) or {}).get("file_sha256")
        have = FH.sha256_file(qpaths[sd])
        bind[sd] = {"q1_json_file_sha256": want, "q_file_sha256": have, "equal": bool(want == have)}
        ok = ok and bind[sd]["equal"]
    return {"pass": bool(ok), "q1_form": q1.get("form"), "q1_strict_all": q1.get("Q1_strict_pass_all_seeds"), "q1_pre_graft_all": q1.get("Q1_pre_graft_pass_all_seeds"),
            "q1_mut_all": q1.get("Q1_MUT_pass"), "q_file_binding": bind, "q1_json_pass": bool(q1.get("pass")), "refused": q1.get("refused")}


def control_from_q2(q2: dict, fanpaths: dict, smoke: bool) -> dict:
    if q2 is None:
        return {"pass": bool(smoke), "status": "NOT_RUN" + ("_SMOKE" if smoke else ""), "reason": "no --q2-json"}
    ok = bool(q2.get("pass")) and not q2.get("subset_ok")
    bind = {}
    for sd in INF_SEEDS:
        want = (q2.get("seeds", {}).get(sd) or {}).get("new_sha256")
        have = FH.sha256_file(fanpaths[sd])
        bind[sd] = {"q2_json_new_sha256": want, "fan_file_sha256": have, "equal": bool(want == have)}
        ok = ok and bind[sd]["equal"]
    return {"pass": bool(ok), "q2_json_pass": bool(q2.get("pass")), "q2_subset_mode": bool(q2.get("subset_ok")), "fan_file_binding": bind}


class _FitTimer:
    def __init__(self, echo):
        self.echo, self.times = echo, []

    def __call__(self, s):
        m = re.search(r"fold=(\d+) .* ([0-9.]+)s$", s)
        if m:
            self.times.append(float(m.group(2)))
        self.echo(s)


def run(args) -> dict:
    t_start = time.time()
    out = args.out
    os.makedirs(out, exist_ok=True)

    def log(s):
        print(f"[{time.time() - t_start:7.1f}s] {s}", flush=True)

    smoke = bool(args.smoke)
    timer = _FitTimer(log)
    tj = json.load(open(args.tokens_json, encoding="utf-8"))
    token_log = {str(k): v for k, v in tj["token_log"].items()}
    R0._ensure_taniteval_importable(args.navsim_ci)
    ci = FH.load_navsim_ci(args.navsim_ci)
    banked = None
    if args.banked_verdict:
        bv = json.load(open(args.banked_verdict, encoding="utf-8"))
        banked = {sd: float(bv["seeds"][sd]["H"]) for sd in INF_SEEDS}
    prereg_sha = FH.sha256_file(args.prereg) if args.prereg else None
    res = {"prereg": PREREG, "prereg_sha256": prereg_sha, "inherits": "PREREG_L7NS0_RERANK.md (sealed ddcd7a63) + AMENDMENT-1 (2d5e5de8)",
           "amendment_l7ns0_sha256": (FH.sha256_file(args.amendment) if args.amendment else None), "smoke": smoke,
           "tier": "T1-family NAVSIM v1.1 PDMS, non-reactive open loop, Stage A pilot on the navtrain selection sample on which A1 was chosen; not a navtest number",
           "estimator": "navsim_log_cluster_bootstrap over the sample's logs (B 2000, seed 0, single stage) via fan_headroom.bootstrap_H: answers 'would another draw of LOGS say "
                        "this'; blind to training and inference variance (H-ESTIM-SEED-1). Paired G1-G0 = the same call on the per-token difference.",
           "hgb_params": dict(R0.HGB_PARAMS, random_state="<training seed>"), "sealed_feature_names": SEALED_NAMES,
           "c1_variant": "AMENDMENT-1 one_hot(sel_idx)"}
    data = {}
    for sd in INF_SEEDS:
        fan = FH.load_fan(getattr(args, f"fan_{sd}"))
        zq = np.load(getattr(args, f"q_{sd}"), allow_pickle=False)
        if "synthetic" in zq.files and not smoke:
            raise FH.ReadRefused(f"{getattr(args, f'q_{sd}')} is SYNTHETIC test data: refused outside --smoke")
        q = zq["q"]
        qtok = [str(t) for t in zq["token"]]
        toks = [str(t) for t in fan["token"]]
        miss = [t for t in toks if t not in token_log]
        if miss:
            raise FH.ReadRefused(f"{len(miss)} fan tokens have no log in --tokens-json (e.g. {miss[:2]})")
        sub, missing = FH.load_scores(getattr(args, f"scores_{sd}"), toks)
        if sub is None:
            raise FH.ReadRefused(f"{sd}: {len(missing)} fan tokens without a score file (e.g. {missing[:2]})")
        data[sd] = {"fan": fan, "q": q, "qtok": qtok, "tokens": toks, "sub": sub, "sel": np.asarray(fan["sel_idx"], np.int64), "logs": [token_log[t] for t in toks]}
    log(f"loaded fans+q+scores; n tokens {[len(d['tokens']) for d in data.values()]} d {[d['q'].shape[-1] for d in data.values()]}")
    controls, diag = {}, {}
    for sd in INF_SEEDS:
        d = data[sd]
        controls[f"C5_{sd}"] = R0.c5_counts(d["tokens"], d["sub"], args.expected_n, sd)
        controls[f"C5_{sd}"]["tokens_equal_tokens_json_sample"] = bool(set(d["tokens"]) == set(tj["tokens"]) and len(d["tokens"]) == len(set(d["tokens"])))
        controls[f"C5_{sd}"]["pass"] = bool(controls[f"C5_{sd}"]["pass"] and controls[f"C5_{sd}"]["tokens_equal_tokens_json_sample"])
        d_other = data["s0"]["q"].shape[-1] if sd == "s1" else None
        controls[f"Q3_{sd}"] = q3_shape(d["q"], args.expected_n, d_other, d["qtok"], d["tokens"])
        if smoke and len(d["tokens"]) != args.expected_n:
            controls[f"Q3_{sd}"]["pass"] = bool(controls[f"Q3_{sd}"]["finite"])           # smoke on a token subset: only finiteness is meaningful
        X, names = build_all_features(d["fan"], d["q"])
        d["X"], d["names"] = X, names
        if sd == "s0":
            controls["C4_features"] = c4_features_q(names, d["q"].shape[-1])
        # MM 2026-12-03: the first full read died of MemoryError at d = 384 (dev-box commit limit). Only q.shape[-1] is used after
        # this point, so drop the raw q (~0.48 GB per seed) once X is built. Numerics unchanged (X stays float64 as designed).
        d["q"] = d["q"][:1].copy()
        gc.collect()
        pdms, ss = d["sub"]["pdms"], np.asarray(d["fan"]["sel_score"], np.float64)
        d["pdms"], d["ss"] = pdms, ss
        controls[f"C1_{sd}"] = R0.c1_identity(ss, d["sel"], pdms, variant="amendment1")
        controls[f"C1_MUT_{sd}"] = R0.c1_identity(ss, d["sel"], pdms, mutate=True)
        diag[f"C1_as_sealed_{sd}"] = R0.c1_identity(ss, d["sel"], pdms, variant="sealed")
        controls[f"C2_{sd}"] = R0.c2_oracle(pdms, d["sel"], ss, None if banked is None else banked[sd])
        if banked is None:
            controls[f"C2_{sd}"]["pass"] = False
            controls[f"C2_{sd}"]["reason"] = "no --banked-verdict given; C2 needs E-NS-HEAD's H"
        d["folds"] = R0.make_folds(d["tokens"], token_log)
    controls["C3_folds_s0"] = R0.c3_folds(data["s0"]["folds"], data["s0"]["tokens"], token_log)
    controls["C3_folds_s1"] = R0.c3_folds(data["s1"]["folds"], data["s1"]["tokens"], token_log)
    qpaths = {sd: getattr(args, f"q_{sd}") for sd in INF_SEEDS}
    fanpaths = {sd: getattr(args, f"fan_{sd}") for sd in INF_SEEDS}
    controls["Q1_q_identity"] = control_from_q1(load_json_maybe(args.q1_json), qpaths, smoke)
    controls["Q2_roll_identity"] = control_from_q2(load_json_maybe(args.q2_json), fanpaths, smoke)
    log("no-fit controls done: " + ", ".join(f"{k}={'PASS' if v['pass'] else 'FAIL'}" for k, v in controls.items()))
    # ---- C4 leak arm on 23 + d features
    fold_ids = [0] if smoke else None
    mtt = args.max_train_tokens if smoke else 0
    d0 = data["s0"]
    nd = d0["q"].shape[-1]
    Xleak = np.concatenate([d0["X"], d0["pdms"].reshape(-1, 1)], axis=1)
    log(f"C4 leak arm (true pdms appended to the {23 + nd} features; training seed 0, s0)")
    pred_l, held_l = R0.cv_predictions(Xleak, d0["pdms"], d0["folds"], 0, fold_ids=fold_ids, max_train_tokens=mtt, log=timer)
    pk = R0.pick_from_pred(pred_l[held_l], d0["ss"][held_l])
    g_leak = float(R0.gap100(d0["pdms"][held_l], pk, d0["sel"][held_l]).mean())
    own, orc, _ = FH.own_and_oracle(d0["pdms"][held_l], d0["sel"][held_l])
    h_here = float(100.0 * (orc - own).mean())
    controls["C4_leak_arm"] = {"names": SEALED_NAMES + [f"q_000..q_{nd - 1:03d}", LEAK_NAME], "n_features": 23 + nd + 1, "G_leak": g_leak, "H_on_same_tokens": h_here,
                               "ratio": g_leak / h_here if h_here else None, "bar": R0.LEAK_FRAC, "n_tokens": int(held_l.sum()),
                               "pass": bool(g_leak >= R0.LEAK_FRAC * h_here)}
    log(f"  leak arm G={g_leak:.4f} H={h_here:.4f}")
    del Xleak, pred_l
    gc.collect()
    res["controls"] = controls
    res["controls_all_pass"] = bool(all(c["pass"] for c in controls.values()))
    res["diagnostics"] = diag
    log(f"CONTROLS BEFORE OUTCOME: all_pass={res['controls_all_pass']}  failing={[k for k, v in controls.items() if not v['pass']]}")
    # ---- cells
    cells = [(ts, sd) for ts in TRAIN_SEEDS for sd in INF_SEEDS]
    G, lo, cellres = {}, {}, {}
    qcols = list(range(23, 23 + nd))
    for ts, sd in cells:
        d = data[sd]
        name = f"train{ts}_{sd}"
        log(f"cell {name}: 23 + {nd} feature re-ranker")
        pred, held = R0.cv_predictions(d["X"], d["pdms"], d["folds"], ts, fold_ids=fold_ids, max_train_tokens=mtt, log=timer)
        hi = np.where(held)[0]
        pick = R0.pick_from_pred(pred[hi], d["ss"][hi])
        gp = R0.gap100(d["pdms"][hi], pick, d["sel"][hi])
        bs = FH.bootstrap_H(gp, [d["logs"][i] for i in hi], ci)
        G[(ts, sd)] = float(gp.mean())
        lo[(ts, sd)] = bs.get("lo") if bs["status"] == "OK" else None
        toks_hi = [d["tokens"][i] for i in hi]
        np.savez(os.path.join(out, f"picks_{name}.npz"), token=np.asarray(toks_hi), pick_idx=pick, sel_idx=d["sel"][hi])
        sub = d["sub"]
        ar = np.arange(len(hi))
        per_sub = {s: round(float(100.0 * (sub[s][hi][ar, pick] - sub[s][hi][ar, d["sel"][hi]]).mean()), 4) for s in FH.BESIDE_SUBS + ("pdms",)}
        _, orc_h, _ = FH.own_and_oracle(d["pdms"][hi], d["sel"][hi])
        own_h = d["pdms"][hi][ar, d["sel"][hi]]
        H_cell = float(100.0 * (orc_h - own_h).mean())
        cr = {"training_seed": ts, "inference_seed": sd, "n_tokens": int(len(hi)), "G": G[(ts, sd)], "interval": bs, "H_same_tokens": H_cell,
              "captured_share_G_over_H": (G[(ts, sd)] / H_cell if H_cell else None), "frac_pick_ne_own": float((pick != d["sel"][hi]).mean()),
              "per_subscore_gap_pick_minus_own_x100": per_sub}
        # beside: paired against L7-NS-0's banked picks of the same cell
        cr["paired_vs_l7ns0"] = {"status": "NOT_RUN"}
        pp = os.path.join(args.l7ns0_picks, f"picks_{name}.npz") if args.l7ns0_picks else ""
        if pp and os.path.exists(pp):
            z = np.load(pp, allow_pickle=False)
            ptok = [str(t) for t in z["token"]]
            pos = {t: i for i, t in enumerate(ptok)}
            if all(t in pos for t in toks_hi):
                j = np.asarray([pos[t] for t in toks_hi])
                pick0 = z["pick_idx"][j].astype(np.int64)
                sel_ok = bool(np.array_equal(z["sel_idx"][j].astype(np.int64), d["sel"][hi]))
                gp0 = R0.gap100(d["pdms"][hi], pick0, d["sel"][hi])
                pc = paired_cell(gp, gp0, [d["logs"][i] for i in hi], ci)
                pc.update({"status": "OK", "l7ns0_picks_file": pp, "l7ns0_sel_idx_equal": sel_ok, "frac_pick_ne_l7ns0_pick": float((pick != pick0).mean()),
                           "n_tokens": int(len(hi))})
                cr["paired_vs_l7ns0"] = pc
            else:
                cr["paired_vs_l7ns0"] = {"status": "UNAVAILABLE", "reason": "L7-NS-0 picks do not cover this cell's held-out tokens"}
        # beside: own-score-only baseline and the q-only ablation
        pred_o, _ = R0.cv_predictions(d["X"], d["pdms"], d["folds"], ts, fold_ids=fold_ids, max_train_tokens=mtt, cols=[0], log=None)
        pko = R0.pick_from_pred(pred_o[hi], d["ss"][hi])
        gpo = R0.gap100(d["pdms"][hi], pko, d["sel"][hi])
        cr["own_score_only_baseline"] = {"G": float(gpo.mean()), "interval": FH.bootstrap_H(gpo, [d["logs"][i] for i in hi], ci),
                                         "frac_pick_ne_own": float((pko != d["sel"][hi]).mean())}
        if args.skip_q_only:
            cr["q_only_ablation"] = {"status": "SKIPPED (--skip-q-only)"}
        else:
            pred_q, _ = R0.cv_predictions(d["X"], d["pdms"], d["folds"], ts, fold_ids=fold_ids, max_train_tokens=mtt, cols=qcols, log=timer)
            pkq = R0.pick_from_pred(pred_q[hi], d["ss"][hi])
            gpq = R0.gap100(d["pdms"][hi], pkq, d["sel"][hi])
            cr["q_only_ablation"] = {"status": "OK", "G": float(gpq.mean()), "interval": FH.bootstrap_H(gpq, [d["logs"][i] for i in hi], ci),
                                     "frac_pick_ne_own": float((pkq != d["sel"][hi]).mean()), "n_features": nd}
        cellres[name] = cr
        pv = cr["paired_vs_l7ns0"]
        log(f"  G={G[(ts, sd)]:.4f} lo={lo[(ts, sd)]} H={H_cell:.4f} changed={cr['frac_pick_ne_own']:.3f} "
            f"G1-G0={pv.get('mean_diff_G1_minus_G0')} q_only_G={cr['q_only_ablation'].get('G')}")
    res["cells"] = cellres
    f_train = {sd: abs(G[(0, sd)] - G[(1, sd)]) for sd in INF_SEEDS}
    f_inf = {ts: abs(G[(ts, "s0")] - G[(ts, "s1")]) for ts in TRAIN_SEEDS}
    res["F_train_per_inference_seed"] = f_train
    res["F_inf_per_training_seed"] = {str(k): v for k, v in f_inf.items()}
    od = R0.draw_outcome(G, lo, f_train, f_inf, cells)
    res["outcome_rule_detail"] = od
    if smoke:
        res["outcome"] = "SMOKE_NO_OUTCOME"
        res["outcome_if_it_were_a_full_read_UNADMISSIBLE"] = od["outcome"]
    elif res["controls_all_pass"]:
        res["outcome"] = od["outcome"]
    else:
        res["outcome"] = "NO_OUTCOME_DRAWN_CONTROL_FAILED"
        res["outcome_if_controls_had_passed_UNADMISSIBLE"] = od["outcome"]
    res["G"] = {f"train{ts}_{sd}": G[(ts, sd)] for ts, sd in cells}
    res["d"] = int(nd)
    res["fit_seconds"] = {"n_fits": len(timer.times), "mean": (float(np.mean(timer.times)) if timer.times else None), "max": (float(np.max(timer.times)) if timer.times else None),
                          "per_fit": [round(t, 1) for t in timer.times]}
    res["wall_s"] = round(time.time() - t_start, 1)
    keys = ("fan_s0", "fan_s1", "q_s0", "q_s1", "scores_s0", "scores_s1", "tokens_json", "navsim_ci", "banked_verdict", "q1_json", "q2_json", "l7ns0_picks")
    res["inputs"] = {k: getattr(args, k) for k in keys}
    res["inputs_sha256"] = {k: FH.sha256_file(getattr(args, k)) for k in ("fan_s0", "fan_s1", "q_s0", "q_s1", "tokens_json", "navsim_ci")}
    res["inputs_sha256"]["fan_headroom.py"] = FH.sha256_file(FH.__file__)
    res["inputs_sha256"]["l7ns0_rerank.py"] = FH.sha256_file(R0.__file__)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("fan-s0", "fan-s1", "q-s0", "q-s1", "scores-s0", "scores-s1", "tokens-json", "navsim-ci", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--banked-verdict", default="")
    ap.add_argument("--q1-json", default="")
    ap.add_argument("--q2-json", default="")
    ap.add_argument("--l7ns0-picks", default="", help="dir with L7-NS-0's picks_train{0,1}_{s0,s1}.npz (paired G1-G0)")
    ap.add_argument("--prereg", default="", help="PREREG_L7NS1_QRERANK.md (its sha256 is recorded)")
    ap.add_argument("--amendment", default="", help="PREREG_L7NS0_RERANK.AMENDMENT-1.md (sha256 recorded)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-train-tokens", type=int, default=500)
    ap.add_argument("--skip-q-only", action="store_true", help="skip the q-only ablation (beside item; saves 20 full-width fits)")
    ap.add_argument("--expected-n", type=int, default=2089)
    args = ap.parse_args(argv)
    try:
        res = run(args)
    except FH.ReadRefused as e:
        os.makedirs(args.out, exist_ok=True)
        res = {"outcome": "NO_OUTCOME_DRAWN_INCOMPLETE_INPUT", "refused": str(e), "G": {}, "controls_all_pass": False}
        print("ZZL7NS1_REFUSED " + str(e), flush=True)
    with open(os.path.join(args.out, "L7NS1_VERDICT.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    line = "ZZL7NS1 " + json.dumps({"outcome": res["outcome"], "G": {k: round(v, 4) for k, v in res["G"].items()}, "controls_all_pass": res["controls_all_pass"]})
    with open(os.path.join(args.out, "read.out"), "w", encoding="utf-8") as fh:
        fh.write(line + "\n")
    print(line, flush=True)
    return 0 if res["outcome"] != "NO_OUTCOME_DRAWN_INCOMPLETE_INPUT" else 2


if __name__ == "__main__":
    sys.exit(main())
