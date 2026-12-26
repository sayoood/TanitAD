"""det_fit_am1.py -- MM 4a3d05 2026-12-21, lever 1 under AMENDMENT1_DETFIT.md (radius rule replaced) (PREREG_DETFIT.md sha256 55a84590). CPU.
FIT per head on the navtrain sample (F4B rule: centre NMS radius from R_GRID by FIT AP@2 m, tie -> smaller; gate = FIT P = R point after
NMS; secondary F1-max gate), then READ the frozen point on navtest 1,000 (+ the 276 reel scenes) with DETREAD's scope and matcher.
NMS is detection_nms.centre_nms_keep's rule (re-implemented here on numpy; P_FLOOR 0.05 always kept, inclusive radius, stable order),
applied to all 300 slots of a scene BEFORE the scope cut.
usage: det_fit.py <fit labels> <fit tokens> <fit rows> <fit side> <read labels> <read tokens> <read rows> <read side>
                  <reel tokens> <reel rows> <reel side> <out.json>
"""
import json
import math
import sys

import numpy as np

SEED, R, NB = 20261221, 2.0, 2000
R_GRID = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
P_FLOOR = 0.05
HEADS = ("box", "agent")
a = sys.argv[1:]
if len(a) != 12:
    sys.exit(__doc__)


def load_set(lab_p, tok_p, rows_p, side):
    lab = json.load(open(lab_p))
    tk = json.load(open(tok_p))
    toks = tk["tokens"] if isinstance(tk, dict) else tk
    idx = {}
    for ln in open(rows_p, encoding="utf-8"):
        r = json.loads(ln)
        idx[r["token"]] = int(r["diag"]["hx_idx"])
    miss = [t for t in toks if t not in idx or t not in lab]
    assert not miss, f"{len(miss)} scenes have no export or no label ({tok_p})"
    return {"lab": lab, "toks": list(toks), "idx": idx, "side": side}


FIT = load_set(*a[0:4])
READ = load_set(*a[4:8])
REEL = load_set(a[4], a[8], a[9], a[10])
out_p = a[11]


def in_scope(x, y):
    return (np.abs(np.arctan2(y, x)) <= math.radians(60.0)) & (x > 2.5) & (x <= 60.0) & (np.abs(y) <= 16.0)


def labels_of(S, t):
    b = S["lab"][t]["boxes"]
    xy = np.array([[v[0], v[1]] for v in b], np.float64).reshape(-1, 2)
    return xy[in_scope(xy[:, 0], xy[:, 1])] if len(xy) else xy


_cache = {}


def raw_slots(S, t, head):
    k = (id(S), t, head)
    if k not in _cache:
        z = np.load(f"{S['side']}/hx_{S['idx'][t]:05d}.npz")
        _cache[k] = (z[head + "_box"][:, :2].astype(np.float64), z[head + "_presence"].astype(np.float64))
    return _cache[k]


def nms_keep(p, xy, r, D=None):
    """centre_nms_keep's rule, vectorised: in descending p (stable), a slot >= P_FLOOR is kept iff no already-KEPT slot lies within r
    (inclusive); a kept slot then marks every slot within r as suppressed. Identical decisions to the reference loop."""
    hi = p >= P_FLOOR
    keep = ~hi
    cand = np.nonzero(hi)[0]
    order = cand[np.argsort(-p[cand], kind="mergesort")]
    if D is None:
        D = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    sup = np.zeros(len(p), bool)
    for i in order:
        if not sup[i]:
            keep[i] = True
            sup |= D[i] <= r
    return keep


def nms_keep_ref(p, xy, r):
    """detection_nms.centre_nms_keep, verbatim logic (the reference loop) -- used only by the equality control below."""
    hi = p >= P_FLOOR
    keep = ~hi
    cand = np.nonzero(hi)[0]
    order = cand[np.argsort(-p[cand], kind="mergesort")]
    kept = []
    for i in order:
        xi, yi = float(xy[i, 0]), float(xy[i, 1])
        for j in kept:
            if math.hypot(xi - float(xy[j, 0]), yi - float(xy[j, 1])) <= r:
                break
        else:
            kept.append(int(i))
    keep[kept] = True
    return keep


def slots(S, t, head, r):
    xy, p = raw_slots(S, t, head)
    if r is not None:
        k = nms_keep(p, xy, r)
        xy, p = xy[k], p[k]
    m = in_scope(xy[:, 0], xy[:, 1])
    return xy[m], p[m]


def match(sxy, sp, lxy):
    order = np.argsort(-sp, kind="stable")
    used = np.zeros(len(lxy), bool)
    tp = np.zeros(len(sp), bool)
    for i in order:
        if not len(lxy):
            break
        dist = np.hypot(lxy[:, 0] - sxy[i, 0], lxy[:, 1] - sxy[i, 1])
        dist[used] = np.inf
        j = int(np.argmin(dist))
        if dist[j] <= R:
            used[j] = True
            tp[i] = True
    return tp


def build(S, head, r, lab_tok=None):
    """-> dict of flat arrays over in-scope slots + per-scene label info (for boxes per object)."""
    P, TP, SC, nlab, near = [], [], [], [], []
    for k, t in enumerate(S["toks"]):
        sxy, sp = slots(S, t, head, r)
        lxy = labels_of(S, (lab_tok or {}).get(t, t))
        P.append(sp)
        TP.append(match(sxy, sp, lxy))
        SC.append(np.full(len(sp), k))
        nlab.append(len(lxy))
        # per label: the slot presences within 2 m (for boxes-per-object at any gate)
        if len(lxy) and len(sxy):
            D = np.hypot(lxy[:, None, 0] - sxy[None, :, 0], lxy[:, None, 1] - sxy[None, :, 1])
            near.append([(k, sp[D[i] <= R]) for i in range(len(lxy))])
        else:
            near.append([(k, np.zeros(0)) for _ in range(len(lxy))])
    P, TP, SC = np.concatenate(P), np.concatenate(TP), np.concatenate(SC)
    o = np.argsort(-P, kind="stable")
    return {"P": P[o], "TP": TP[o], "SC": SC[o], "nlab": np.array(nlab, np.float64), "near": [x for s in near for x in s]}


def ap_of(B, w=None):
    P, TP = B["P"], B["TP"]
    ws = np.ones(len(P)) if w is None else w[B["SC"]]
    L = B["nlab"].sum() if w is None else float((w * B["nlab"]).sum())
    tw, fw = np.cumsum(ws * TP), np.cumsum(ws * ~TP)
    rec = tw / max(L, 1e-12)
    prec = tw / np.maximum(tw + fw, 1e-12)
    mp = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * mp)), prec, rec


def gates(B):
    _, prec, rec = ap_of(B)
    k_pr = int(np.argmin(np.abs(prec - rec)))
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    k_f1 = int(np.argmax(f1))
    return {"pr_gate": float(B["P"][k_pr]), "pr_gate_prec": float(prec[k_pr]), "pr_gate_rec": float(rec[k_pr]),
            "f1_gate": float(B["P"][k_f1]), "f1_gate_f1": float(f1[k_f1])}


def at_gate(B, g, w=None):
    ws = np.ones(len(B["P"])) if w is None else w[B["SC"]]
    sel = B["P"] >= g
    L = B["nlab"].sum() if w is None else float((w * B["nlab"]).sum())
    tp, nd = float((ws * (sel & B["TP"])).sum()), float((ws * sel).sum())
    p, r_ = tp / max(nd, 1e-12), tp / max(L, 1e-12)
    f1 = 2 * p * r_ / max(p + r_, 1e-12)
    cnt, wt = [], []
    for k, ps in B["near"]:
        c = int((ps >= g).sum())
        if c >= 1:
            cnt.append(c)
            wt.append(1.0 if w is None else w[k])
    bpo = float(np.average(cnt, weights=wt)) if cnt and sum(wt) > 0 else float("nan")
    return {"n_det": nd, "tp": tp, "n_lab": L, "prec": p, "rec": r_, "f1": f1, "conf_ratio": nd / max(L, 1e-12), "boxes_per_object": bpo}


def boot(S, fn, nb=NB):
    logs = np.array([S["lab"][t]["log"] for t in S["toks"]])
    ul = np.unique(logs)
    rng = np.random.default_rng(SEED)
    outs = []
    for _ in range(nb):
        cnt = np.bincount(np.searchsorted(ul, rng.choice(ul, len(ul))), minlength=len(ul))
        outs.append(fn(cnt[np.searchsorted(ul, logs)].astype(np.float64)))
    return outs, len(ul)


def ci(v):
    v = np.asarray([x for x in v if x == x], np.float64)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def derangement(S):
    toks = S["toks"]
    rng = np.random.default_rng(SEED)
    perm = list(rng.permutation(len(toks)))
    logs = [S["lab"][t]["log"] for t in toks]
    for _ in range(50):
        bad = [i for i in range(len(toks)) if logs[perm[i]] == logs[i]]
        if not bad:
            break
        for i in bad:
            j = int(rng.integers(len(toks)))
            perm[i], perm[j] = perm[j], perm[i]
    assert all(logs[perm[i]] != logs[i] for i in range(len(toks))), "derangement failed"
    return {toks[i]: toks[perm[i]] for i in range(len(toks))}


# CONTROL N1: the vectorised NMS equals the reference loop on the first 40 FIT scenes, both heads, every radius
_n_eq = 0
for t in FIT["toks"][:40]:
    for head in HEADS:
        xy, p = raw_slots(FIT, t, head)
        for r in R_GRID:
            assert np.array_equal(nms_keep(p, xy, r), nms_keep_ref(p, xy, r)), f"NMS mismatch r={r}"
            _n_eq += 1
print("control N1 NMS equality", _n_eq, "cases OK")

out = {"control_N1_nms_equal_cases": _n_eq, "prereg_sha256_prefix": "55a84590", "amendment1_sha256_prefix": "25ddff67", "match_radius_m": R, "r_grid": R_GRID, "p_floor": P_FLOOR,
       "fit_set": {"n_scenes": len(FIT["toks"]), "n_logs": len({FIT['lab'][t]['log'] for t in FIT['toks']})},
       "read_set": {"n_scenes": len(READ["toks"])}, "heads": {}}
for head in HEADS:
    H = {}
    # ---------------- FIT (navtrain only) ----------------
    # AMENDMENT 1 (sha256 25ddff67): r = the SMALLEST radius whose NAVTRAIN boxes per object at its own navtrain P = R gate is <= 1.20
    grid = {"none": {"fit_ap2m": ap_of(build(FIT, head, None))[0]}}
    for r in R_GRID:
        B_ = build(FIT, head, r)
        gg = gates(B_)
        grid[f"{r:g}"] = {"fit_ap2m": ap_of(B_)[0], "fit_pr_gate": gg["pr_gate"], "fit_bpo_at_pr_gate": at_gate(B_, gg["pr_gate"])["boxes_per_object"]}
    passing = [r for r in R_GRID if grid[f"{r:g}"]["fit_bpo_at_pr_gate"] <= 1.20]
    fit_pass = bool(passing)
    best = min(passing) if passing else min(R_GRID, key=lambda r: (grid[f"{r:g}"]["fit_bpo_at_pr_gate"], r))
    Bf = build(FIT, head, best)
    g = gates(Bf)
    H["fit"] = {"rule": "AMENDMENT1 smallest radius with navtrain boxes/object <= 1.20", "fit_reaches_1p20": fit_pass, "grid": grid,
                "radius_m": best, **g, "fit_at_pr_gate": at_gate(Bf, g["pr_gate"])}
    # ---------------- READ (navtest, frozen) ----------------
    Br, Bn = build(READ, head, None), build(READ, head, best)
    ap_raw, ap_nms = ap_of(Br)[0], ap_of(Bn)[0]
    G = g["pr_gate"]
    rd = {"ap2m_raw": ap_raw, "ap2m_nms": ap_nms, "delta_ap2m": ap_nms - ap_raw,
          "at_pr_gate_nms": at_gate(Bn, G), "at_pr_gate_raw": at_gate(Br, G),
          "at_f1_gate_nms": at_gate(Bn, g["f1_gate"])}

    def bfn(w):
        a_r, a_n = ap_of(Br, w)[0], ap_of(Bn, w)[0]
        s = at_gate(Bn, G, w)
        return (a_r, a_n, a_n - a_r, s["f1"], s["conf_ratio"], s["boxes_per_object"], s["prec"], s["rec"])
    bs, nlogs = boot(READ, bfn)
    names = ("ap2m_raw", "ap2m_nms", "delta_ap2m", "f1", "conf_ratio", "boxes_per_object", "prec", "rec")
    rd["ci95"] = {n: ci([b[i] for b in bs]) for i, n in enumerate(names)}
    rd["estimator"] = f"log-cluster bootstrap over {nlogs} navtest logs, {NB} draws, seed {SEED} (another draw of LOGS only)"
    sh = derangement(READ)
    Bc = build(READ, head, best, lab_tok=sh)
    rd["C1_shuffle_ap2m_nms"] = ap_of(Bc)[0]
    rd["C1_shuffle_at_pr_gate"] = at_gate(Bc, G)
    H["read_navtest"] = rd
    # ---------------- REEL 276 (secondary) ----------------
    Rr, Rn = build(REEL, head, None), build(REEL, head, best)
    H["read_reel276"] = {"ap2m_raw": ap_of(Rr)[0], "ap2m_nms": ap_of(Rn)[0], "at_pr_gate_nms": at_gate(Rn, G)}
    # ---------------- decision (sec. 4) ----------------
    c = rd["ci95"]
    dec = {"a_delta_ap_ci_above_0": bool(c["delta_ap2m"][0] > 0),
           "b_boxes_per_object_le_1p20": bool(rd["at_pr_gate_nms"]["boxes_per_object"] <= 1.20),
           "c_conf_ratio_in_band": bool(0.5 <= rd["at_pr_gate_nms"]["conf_ratio"] <= 1.5),
           "d_shuffle_below_half": bool(rd["C1_shuffle_ap2m_nms"] < 0.5 * ap_nms)}
    dec["fit_reaches_1p20"] = fit_pass
    if not fit_pass:
        dec["outcome"], dec["display_gate"] = "NOT ADMITTED (no radius reaches 1.20 on navtrain)", None
    elif all(v for k_, v in dec.items() if k_ != "fit_reaches_1p20"):
        dec["outcome"], dec["display_gate"] = "ADMITTED (P=R gate)", G
    elif dec["a_delta_ap_ci_above_0"] and dec["b_boxes_per_object_le_1p20"] and dec["d_shuffle_below_half"]:
        dec["outcome"], dec["display_gate"] = "ADMITTED (secondary F1-max gate; (c) failed)", g["f1_gate"]
    else:
        dec["outcome"], dec["display_gate"] = "NOT ADMITTED", None
    dec["display_radius_m"] = best if dec["display_gate"] is not None else None
    H["decision"] = dec
    out["heads"][head] = H
    print(head, "r", best, "gate", round(G, 4), "f1gate", round(g["f1_gate"], 4), "| navtest AP raw", round(ap_raw, 4), "nms", round(ap_nms, 4),
          "d", [round(x, 4) for x in c["delta_ap2m"]], "| at gate", {k: round(v, 3) for k, v in rd["at_pr_gate_nms"].items()},
          "| raw at gate bpo", round(rd["at_pr_gate_raw"]["boxes_per_object"], 3), "| C1", round(rd["C1_shuffle_ap2m_nms"], 4), "|", dec["outcome"])
json.dump(out, open(out_p, "w"), indent=1)
print("ZZDETFIT_DONE", out_p)
