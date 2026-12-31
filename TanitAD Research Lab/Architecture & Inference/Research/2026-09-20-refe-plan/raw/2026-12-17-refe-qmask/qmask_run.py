"""PREREG_QMASK (H-REFE-QMASK-1, frozen at 224e6ca5, sha256 e47b30fb...): a fixed mask over C1's 64 proposal queries, read out of fold.
Run: driverl-eval python -I qmask_run.py <out_dir>.  0 GPU.  Reads the sealed index_l2 pool (sha-verified)."""
import hashlib, json, sys, time
import numpy as np

REFE = "C:/Users/Admin/l2fu_lr/tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/refe"
sys.path.insert(0, REFE)
import l2_common as C  # noqa: E402
import safehead_cvm as CVM  # noqa: E402
D = C.D
IDX = "E:/Projects/TanitAD-artifacts/level2/build/index_l2/index_l2.csv"
OUT = sys.argv[1]
STOP, CAP, NRAND, RSEED = 1e-4, 16, 20, 20261217
t0 = time.time()
pool = C.Pool(IDX)
n, NP = pool.n, pool.logits.shape[1]
assert NP == 64
agg = D.agg32(pool.logits)
cached = pool.pick.astype(np.int64)
VALS = {"pdms": pool.lab["tr_pdms"].astype(np.float64), "nc": pool.lab["tr_nc"], "dac": pool.lab["tr_dac"], "ttc": pool.lab["tr_ttc"],
        "ep": pool.lab["tr_ep"].astype(np.float64), "c": pool.lab["tr_c"]}
PD = VALS["pdms"]
ALL = np.arange(n)


def mpick(idx, mask):
    """C1's cached pick if it is not masked, else the float32 argmax of agg32 over the unmasked proposals (the planner's rule)."""
    p = cached[idx].copy()
    hit = mask[p]
    if hit.any():
        a = agg[idx[hit]].copy()
        a[:, mask] = -np.inf
        p[hit] = a.argmax(1)
    return p


def score(idx, mask):
    return float(PD[idx, mpick(idx, mask)].mean())


def greedy(idx):
    mask = np.zeros(NP, bool)
    cur, trace = score(idx, mask), []
    while mask.sum() < CAP:
        best_q, best_v = -1, -np.inf
        for q in range(NP):                      # ascending: ties go to the lowest index
            if mask[q]:
                continue
            m2 = mask.copy(); m2[q] = True
            v = score(idx, m2)
            if v > best_v:
                best_q, best_v = q, v
        if best_v - cur < STOP:
            break
        mask[best_q] = True
        trace.append({"q": int(best_q), "rise_x100": (best_v - cur) * 100})
        cur = best_v
    return mask, trace


def read(picks):
    tab = CVM.build_table(pool.log, picks, VALS)
    return CVM.decide(tab, sorted(picks))


def gain_row(dec, s=1):
    ps = dec["per_step"][s] if s in dec["per_step"] else dec["per_step"][str(s)]
    return ps


res = {"card": "PREREG_QMASK / H-REFE-QMASK-1", "frozen_commit": "224e6ca5d1affff1d064bec1bd28bf96c7d9c5b0", "n_tokens": int(n), "n_logs": len(set(pool.log.tolist())),
       "rule": json.loads(json.dumps(CVM.REGISTERED_RULE)), "evidence": "MEASURED (T0, out of fold, tracked labels from the rebuilt metric cache; NOT navtest)"}
# controls
res["CTRL_AGG"] = {"select_vs_cached_agreement": float((D.select(pool.logits) == cached).mean())}
res["CTRL_AGG"]["pass"] = res["CTRL_AGG"]["select_vs_cached_agreement"] >= 0.99
empty = np.zeros(NP, bool)
idp = mpick(ALL, empty)
d_id = read({0: cached, 1: idp})
g = gain_row(d_id)["gain"]
res["CTRL_ID"] = {"picks_identical": bool((idp == cached).all()), "gain": g, "pass": bool((idp == cached).all() and g["point"] == 0.0 and g["lo"] == 0.0 and g["hi"] == 0.0)}

folds = {"F1": pool.fold.astype(np.int64),
         "F2": np.array([int(hashlib.sha256(lg.encode("utf-8")).hexdigest()[:8], 16) % 5 for lg in pool.log], np.int64)}
leak_ok = True
for fname, fold in folds.items():
    oof = np.empty(n, np.int64)
    fmasks = {}
    for f in range(5):
        tr, te = ALL[fold != f], ALL[fold == f]
        leak_ok &= bool(len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == n)
        m, tr_ = greedy(tr)
        oof[te] = mpick(te, m)
        fmasks[f] = {"mask": [int(q) for q in np.flatnonzero(m)], "trace": tr_, "n_train": int(len(tr)), "n_test": int(len(te))}
    dec = read({0: cached, 1: oof})
    ps = gain_row(dec)
    r = {"folds": fmasks, "gain_x100": ps["gain"], "delta_x100": ps["delta"], "guard_ok": ps["guard_ok"], "eligible": bool(ps["eligible"]),
         "switch_rate_vs_c1": float((oof != cached).mean()), "oof_pdms_x100": float(PD[ALL, oof].mean() * 100), "c1_pdms_x100": float(PD[ALL, cached].mean() * 100)}
    # CTRL-RAND (descriptive): random masks of each fold's size
    rng = np.random.default_rng(RSEED)
    rg = []
    for _ in range(NRAND):
        rp = np.empty(n, np.int64)
        for f in range(5):
            te = ALL[fold == f]
            k = len(fmasks[f]["mask"])
            m = np.zeros(NP, bool)
            if k:
                m[rng.choice(NP, size=k, replace=False)] = True
            rp[te] = mpick(te, m)
        rg.append(float((PD[ALL, rp] - PD[ALL, cached]).mean() * 100))
    r["CTRL_RAND_descriptive"] = {"draws": NRAND, "mean_gain_x100_token_mean": float(np.mean(rg)), "min": float(np.min(rg)), "max": float(np.max(rg))}
    res[fname] = r
res["CTRL_LEAK"] = {"pass": leak_ok}
# full-pool mask (frozen for navtest only under outcome A)
fm, ftr = greedy(ALL)
res["full_pool_mask"] = {"mask": [int(q) for q in np.flatnonzero(fm)], "trace": ftr,
                         "sha256": hashlib.sha256(json.dumps([int(q) for q in np.flatnonzero(fm)]).encode()).hexdigest(),
                         "in_sample_gain_x100_token_mean": float((PD[ALL, mpick(ALL, fm)] - PD[ALL, cached]).mean() * 100), "note": "in-sample, descriptive; frozen for the navtest read only under outcome A"}
# descriptive: per-query pick frequency and PDMS when picked; random-subset order statistics
pq = []
for q in range(NP):
    s = cached == q
    pq.append({"q": q, "picked": int(s.sum()), "pdms_when_picked_x100": float(PD[s, q].mean() * 100) if s.any() else None,
               "oracle_gap_when_picked_x100": float((PD[s].max(1) - PD[s, q]).mean() * 100) if s.any() else None})
res["per_query_descriptive"] = pq
rng = np.random.default_rng(RSEED)
curve = {}
for m_ in (8, 16, 32, 64):
    v = []
    for _ in range(NRAND):
        keep = np.zeros(NP, bool); keep[rng.choice(NP, size=m_, replace=False)] = True
        a = agg.copy(); a[:, ~keep] = -np.inf
        v.append(float(PD[ALL, a.argmax(1)].mean() * 100))
    curve[m_] = {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
res["random_subset_curve_descriptive"] = curve
# outcome, exactly as committed
valid = res["CTRL_AGG"]["pass"] and res["CTRL_ID"]["pass"] and leak_ok
p1, p2 = res["F1"]["gain_x100"]["point"], res["F2"]["gain_x100"]["point"]
if not valid:
    oc = "INVALID"
elif res["F1"]["eligible"] and p2 > 0:
    oc = "A: static set composition is a lever; freeze the full-pool mask; navtest read opens once for C1 + mask under SSPOOL's bars"
elif p1 > 0:
    oc = "B: NULL-CV; a static mask does not move the pick beyond log noise; the remaining set lever is a per-token change (generator retrain, F-RJ5 + PI)"
else:
    oc = "C: static composition is not a lever; the proposal set is closed as a static lever"
res["outcome"] = oc
res["seconds"] = round(time.time() - t0, 1)
import os
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(f"{OUT}/qmask_read.json", "w", encoding="utf-8"), indent=1, default=float)
print("ZZQMASK", json.dumps({"outcome": oc, "F1": {k: res["F1"][k] for k in ("gain_x100", "eligible", "switch_rate_vs_c1")}, "F2_point": p2,
                              "masks_F1": {f: v["mask"] for f, v in res["F1"]["folds"].items()}, "ctrl": [res["CTRL_AGG"], res["CTRL_ID"]["pass"], leak_ok],
                              "rand": res["F1"]["CTRL_RAND_descriptive"], "curve": curve, "s": res["seconds"]}, default=float))
