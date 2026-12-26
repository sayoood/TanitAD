"""det_score.py -- MM 4a3d05 2026-12-21: score R10-H's 3-D box slots against NavSim labels, exactly as PREREG_DETREAD.md (sha256 6798c779)
fixes: scope, AP@2m, presence AUROC, recall ceiling, best F1, gate 0.5, centre error; controls C1 shuffle, C2 constant presence, C3 identity;
log-cluster bootstrap (2,000, seed 20261221).
usage: det_score.py <labels.json> <tokens.json> <rows.jsonl> <hx_side dir> <out.json>
"""
import json
import math
import sys
from collections import defaultdict

import numpy as np

SEED, R, NB = 20261221, 2.0, 2000
HEAD = sys.argv[6] if len(sys.argv) > 6 else "box"   # SECONDARY (not pre-registered): "agent" = the 2-D agent slots that feed the planner
lab_p, tok_p, rows_p, side, out_p = sys.argv[1:6]
LAB = json.load(open(lab_p))
TOK = json.load(open(tok_p))["tokens"]
idx = {}
for ln in open(rows_p, encoding="utf-8"):
    r = json.loads(ln)
    idx[r["token"]] = int(r["diag"]["hx_idx"])
assert all(t in idx and t in LAB for t in TOK), "a scene has no export or no label"


def in_scope(x, y):
    return (np.abs(np.arctan2(y, x)) <= math.radians(60.0)) & (x > 2.5) & (x <= 60.0) & (np.abs(y) <= 16.0)


def scene_labels(t, vehicles_only=False):
    b = [v for v in LAB[t]["boxes"] if (not vehicles_only or v[5] == "automobile")]
    xy = np.array([[v[0], v[1]] for v in b], np.float64).reshape(-1, 2)
    return xy[in_scope(xy[:, 0], xy[:, 1])] if len(xy) else xy


def scene_slots(t):
    z = np.load(f"{side}/hx_{idx[t]:05d}.npz")
    xy, p = z[HEAD + "_box"][:, :2].astype(np.float64), z[HEAD + "_presence"].astype(np.float64)
    m = in_scope(xy[:, 0], xy[:, 1])
    return xy[m], p[m]


def match(sxy, sp, lxy):
    """Greedy in presence order, one-to-one, nearest unmatched label within R. -> tp flags (slot order as given), matched (dx, dy) list."""
    order = np.argsort(-sp, kind="stable")
    used = np.zeros(len(lxy), bool)
    tp = np.zeros(len(sp), bool)
    d = []
    for i in order:
        if not len(lxy):
            break
        dist = np.hypot(lxy[:, 0] - sxy[i, 0], lxy[:, 1] - sxy[i, 1])
        dist[used] = np.inf
        j = int(np.argmin(dist))
        if dist[j] <= R:
            used[j] = True
            tp[i] = True
            d.append((sxy[i, 0] - lxy[j, 0], sxy[i, 1] - lxy[j, 1]))
    return tp, d


def ceiling(sxy, lxy):
    if not len(lxy):
        return np.zeros(0, bool)
    if not len(sxy):
        return np.zeros(len(lxy), bool)
    D = np.hypot(lxy[:, None, 0] - sxy[None, :, 0], lxy[:, None, 1] - sxy[None, :, 1])
    return D.min(1) <= R


def build(scenes, lab_of, slots_of):
    P, TP, W, SC, nlab, cov, dd = [], [], [], [], {}, {}, []
    for k, t in enumerate(scenes):
        sxy, sp = slots_of(t)
        lxy = lab_of(t)
        tp, d = match(sxy, sp, lxy)
        P.append(sp)
        TP.append(tp)
        SC.append(np.full(len(sp), k))
        nlab[k] = len(lxy)
        cov[k] = int(ceiling(sxy, lxy).sum())
        dd += d
    return np.concatenate(P), np.concatenate(TP), np.concatenate(SC), nlab, cov, dd


def ap_auroc(P, TP, w, n_lab):
    o = np.argsort(-P, kind="stable")
    tw, fw = np.cumsum(w[o] * TP[o]), np.cumsum(w[o] * ~TP[o])
    rec = tw / max(n_lab, 1e-12)
    prec = tw / np.maximum(tw + fw, 1e-12)
    mp = np.maximum.accumulate(prec[::-1])[::-1]
    ap = float(np.sum(np.diff(np.concatenate([[0.0], rec])) * mp))
    # weighted AUROC (positives = TP), ties averaged via unique presence groups
    pos, neg = w * TP, w * ~TP
    u, inv = np.unique(P, return_inverse=True)
    gp, gn = np.bincount(inv, pos, len(u)), np.bincount(inv, neg, len(u))
    cn = np.cumsum(gn) - gn
    au = float((np.sum(gp * cn) + 0.5 * np.sum(gp * gn)) / max(gp.sum() * gn.sum(), 1e-12))
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    b = int(np.argmax(f1))
    g = P[o] >= 0.5
    k = int(g.sum())
    return {"ap": ap, "auroc": au, "best_f1": float(f1[b]), "best_f1_thr": float(P[o][b]), "best_f1_p": float(prec[b]), "best_f1_r": float(rec[b]),
            "gate05_n_slots": float(w[o][:k].sum()), "gate05_p": float(prec[k - 1]) if k else None, "gate05_r": float(rec[k - 1]) if k else 0.0}


def read(scenes, lab_of, slots_of, boot=True):
    P, TP, SC, nlab, cov, dd = build(scenes, lab_of, slots_of)
    w1 = np.ones(len(P))
    L = sum(nlab.values())
    res = ap_auroc(P, TP, w1, L)
    res.update({"n_scenes": len(scenes), "n_labels": int(L), "n_slots_in_scope": int(len(P)), "recall_ceiling": sum(cov.values()) / max(L, 1),
                "matched_centre_err_med_m": float(np.median(np.hypot(*np.array(dd).T))) if dd else None,
                "matched_dx_med_m": float(np.median([a for a, _ in dd])) if dd else None, "matched_dy_med_m": float(np.median([b for _, b in dd])) if dd else None})
    if boot:
        logs = np.array([LAB[t]["log"] for t in scenes])
        ul = np.unique(logs)
        rng = np.random.default_rng(SEED)
        ap_b, au_b, rc_b = [], [], []
        for _ in range(NB):
            cnt = np.bincount(np.searchsorted(ul, rng.choice(ul, len(ul))), minlength=len(ul))
            ws = cnt[np.searchsorted(ul, logs)].astype(np.float64)
            Lb = sum(ws[k] * nlab[k] for k in nlab)
            r = ap_auroc(P, TP, ws[SC], Lb)
            ap_b.append(r["ap"])
            au_b.append(r["auroc"])
            rc_b.append(sum(ws[k] * cov[k] for k in cov) / max(Lb, 1e-12))
        res["ci95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in (("ap", ap_b), ("auroc", au_b), ("recall_ceiling", rc_b))}
        res["estimator"] = f"log-cluster bootstrap over {len(ul)} navtest logs, {NB} draws, seed {SEED}"
    return res


out = {"prereg_sha256_prefix": "6798c779", "match_radius_m": R}
out["main"] = read(TOK, scene_labels, scene_slots)
out["vehicles"] = read(TOK, lambda t: scene_labels(t, True), scene_slots, boot=False)
# C1 shuffle: labels of another scene from a DIFFERENT log
rng = np.random.default_rng(SEED)
perm = list(rng.permutation(len(TOK)))
logs = [LAB[t]["log"] for t in TOK]
for _ in range(50):
    bad = [i for i in range(len(TOK)) if logs[perm[i]] == logs[i]]
    if not bad:
        break
    for i in bad:
        j = int(rng.integers(len(TOK)))
        perm[i], perm[j] = perm[j], perm[i]
assert all(logs[perm[i]] != logs[i] for i in range(len(TOK))), "derangement failed"
sh = {TOK[i]: TOK[perm[i]] for i in range(len(TOK))}
out["C1_shuffle"] = read(TOK, lambda t: scene_labels(sh[t]), scene_slots, boot=False)
# C2 constant presence
P, TP, SC, nlab, cov, dd = build(TOK, scene_labels, scene_slots)
out["C2_constant_presence_auroc"] = ap_auroc(np.zeros_like(P), TP, np.ones(len(P)), sum(nlab.values()))["auroc"]
# C3 identity
out["C3_identity"] = read(TOK, scene_labels, lambda t: (scene_labels(t), np.ones(len(scene_labels(t)))), boot=False)
m, c1 = out["main"], out["C1_shuffle"]
c1_ok = (m["ap"] < 0.05) or (c1["ap"] < 0.5 * m["ap"])
c2_ok = abs(out["C2_constant_presence_auroc"] - 0.5) < 1e-12
c3_ok = abs(out["C3_identity"]["ap"] - 1.0) < 1e-9 and abs(out["C3_identity"]["recall_ceiling"] - 1.0) < 1e-12
out["controls_ok"] = {"C1": bool(c1_ok), "C2": bool(c2_ok), "C3": bool(c3_ok)}
if not (c1_ok and c2_ok and c3_ok):
    v = "VOID (a control failed)"
elif m["recall_ceiling"] >= 0.60 and m["auroc"] >= 0.75 and m["ap"] >= 2 * c1["ap"]:
    v = "UNDER-CONFIDENT"
elif m["ap"] < 2 * c1["ap"] or m["auroc"] < 0.60 or m["recall_ceiling"] < 0.30:
    v = "WRONG"
else:
    v = "PARTLY"
out["verdict"] = v
json.dump(out, open(out_p, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("verdict", "controls_ok")}), "\nmain", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}),
      "\nC1", round(c1["ap"], 4), round(c1["recall_ceiling"], 4), "\nvehicles ap", round(out["vehicles"]["ap"], 4), "ceiling", round(out["vehicles"]["recall_ceiling"], 4))
