"""PART C: selection rules tuned on NAVTRAIN ONLY (T0; 5-fold log CV = sorted log name, index mod 5; paired log-cluster bootstrap over 185 logs).
NO navtest PDMS is computed here. Rules use only C1 logits (labels only for tuning on train folds)."""
import json, sys
import numpy as np
from sklearn.isotonic import IsotonicRegression
import lab_common as C
D = C.D; OUT = C.OUT
c = C.load_navtrain()
N = len(c["token"]); ar = np.arange(N)
T = {m: c["tr_" + m].astype(np.float64) for m in ("nc", "dac", "ttc", "ep", "c", "ddc", "pdms")}
LG = c["logits"]; kC1 = c["pick"].astype(int)
assert (D.agg32(LG).argmax(1) == kC1).all()
logs = np.array(c["log"]); fol = D.cv_folds(logs, 5); fold = np.array([fol[l] for l in logs])
bt = C.Boot(list(logs))
P = C.sig(LG).astype(np.float64)                 # [N,64,6] nc dac ep ttc c ddc
logP = np.log(np.clip(P, 1e-12, 1))
pd1 = T["pdms"][ar, kC1]
print("C1 T0 mean pdms x100", pd1.mean() * 100, "N", N, "logs", len(set(logs)), flush=True)
hd = json.load(open(C.A + "headdiag_ds/HEADDIAG_DS_T0.json")); assert hd["n"] == N and hd["n_logs"] == 185
passing = (T["nc"] > 0) & (T["dac"] > 0)
zer = (((T["nc"][ar, kC1] == 0) | (T["dac"][ar, kC1] == 0)) & passing.any(1)).sum(); assert int(zer) == hd["n_zeroed"], (zer, hd["n_zeroed"])
agg = D.agg32(LG).astype(np.float64)


def mean_pd(k, idx): return T["pdms"][idx, k].mean()


def sc_temper(g, idx):
    Pi = P[idx]
    prog = (5 * Pi[..., 2] + 5 * Pi[..., 3] + 2 * Pi[..., 4]) / 12
    return (Pi[..., 0] * Pi[..., 1]) ** g * prog


GAMMAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def fit_temper(tr):
    return {"gamma": max(GAMMAS, key=lambda g: (mean_pd(sc_temper(g, tr).argmax(1), tr), -abs(g - 1)))}


def app_temper(p, idx): return sc_temper(p["gamma"], idx).argmax(1)


WGRID = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


def sc_hydra(w, idx): return (logP[idx] * np.asarray(w)[None, None, :]).sum(-1)


def fit_hydra(tr):
    w = [1.0, 1.0, 0.5, 0.5, 0.2, 0.0]          # start (nc,dac,ep,ttc,c,ddc); coordinate search, 3 sweeps; objective = train-fold mean PDMS
    f = lambda w: mean_pd(sc_hydra(w, tr).argmax(1), tr)
    cur = f(w)
    for sweep in range(3):
        moved = False
        for m in range(6):
            for v in WGRID:
                if v == w[m]: continue
                w2 = list(w); w2[m] = v
                if not any(w2): continue
                s = f(w2)
                if s > cur + 1e-12: cur, w, moved = s, w2, True
        if not moved: break
    return {"w": w, "train_pdms": float(cur)}


def app_hydra(p, idx): return sc_hydra(p["w"], idx).argmax(1)


ISO_ROWS = (0, 1, 2, 3, 4)
ISO_LAB = ("nc", "dac", "ep", "ttc", "c")


def fit_iso(tr):
    cal = {}
    for r in ISO_ROWS:
        x = P[tr][..., r].ravel(); y = T[ISO_LAB[r]][tr].ravel()
        cal[r] = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(x, y)
    return {"cal": cal}


def sc_iso(p, idx):
    Pc = P[idx].copy()
    for r, m in p["cal"].items(): Pc[..., r] = m.predict(P[idx][..., r].ravel()).reshape(Pc[..., r].shape)
    s = (Pc[..., 0] * Pc[..., 1]) * (5 * Pc[..., 2] + 5 * Pc[..., 3] + 2 * Pc[..., 4]) / 12
    return s + 1e-6 * agg[idx]                   # plateau tie-break by raw agg32 (isotonic output is piecewise-constant)


def app_iso(p, idx): return sc_iso(p, idx).argmax(1)


DELTAS = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]


def switch_apply(score, idx, delta):
    k0 = kC1[idx]; kb = score.argmax(1); r = np.arange(len(idx))
    return np.where(score[r, kb] - score[r, k0] > delta, kb, k0)


def fit_sw_temper(tr):
    best = None
    for g in GAMMAS:
        sc = sc_temper(g, tr)
        for dl in DELTAS:
            key = (mean_pd(switch_apply(sc, tr, dl), tr), dl, -abs(g - 1))     # tie -> larger delta (fewer switches)
            if best is None or key > best[0]: best = (key, g, dl)
    return {"gamma": best[1], "delta": best[2]}


def app_sw_temper(p, idx): return switch_apply(sc_temper(p["gamma"], idx), idx, p["delta"])


def fit_sw_iso(tr):
    p = fit_iso(tr); sc = sc_iso(p, tr); best = None
    for dl in DELTAS:
        key = (mean_pd(switch_apply(sc, tr, dl), tr), dl)
        if best is None or key > best[0]: best = (key, dl)
    p["delta"] = best[1]; return p


def app_sw_iso(p, idx): return switch_apply(sc_iso(p, idx), idx, p["delta"])


TAUS = [0.001, 0.005, 0.01, 0.02, 0.03] + [round(x, 2) for x in np.arange(0.05, 0.951, 0.05)] + [1.0]
PF = 1 - P[..., 0] * P[..., 1]


def veto_apply(idx, tau):
    k0 = kC1[idx]; r = np.arange(len(idx)); ok = PF[idx] <= tau
    alt = np.where(ok, agg[idx], -np.inf).argmax(1); do = (PF[idx][r, k0] > tau) & ok.any(1)
    return np.where(do, alt, k0)


def fit_veto(tr):
    return {"tau": max(TAUS, key=lambda t: (mean_pd(veto_apply(tr, t), tr), t))}


def app_veto(p, idx): return veto_apply(idx, p["tau"])


RULES = {"C1 (reference)": (lambda tr: {}, lambda p, idx: kC1[idx]),
         "R1 Hydra weighted log-sum": (fit_hydra, app_hydra),
         "R2 agg32 safety temper gamma": (fit_temper, app_temper),
         "R3 isotonic-calibrated agg32": (fit_iso, app_iso),
         "R4a conservative switch on tempered agg32 (gamma, delta)": (fit_sw_temper, app_sw_temper),
         "R4b conservative switch on isotonic agg32 (delta)": (fit_sw_iso, app_sw_iso),
         "R5 p_fail-threshold veto (tau), vetodiag Q3 form": (fit_veto, app_veto)}
NR = len(RULES) - 1
res = {"tier": "T0 navtrain out-of-fold; 11,813 tokens / 185 logs; labels = rebuilt cache (approximate, not harness-exact); NO navtest read",
       "folds": "sorted log name, index mod 5 (D.cv_folds)", "tuning_objective": "mean tr_pdms of the selected proposal on the 4 train folds",
       "n": N, "n_logs": 185, "c1_pdms_x100": float(pd1.mean() * 100), "bonferroni_alpha": 0.05 / NR, "rules": {}}
SUB = ("pdms", "nc", "dac", "ttc", "ep", "c", "ddc")
for name, (fit, app) in RULES.items():
    sel = kC1.copy(); params = []
    for f in range(5):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        p = fit(tr); sel[te] = app(p, te)
        params.append({k: v for k, v in p.items() if isinstance(v, (int, float, list))})
    sw = sel != kC1
    r = {"fold_params": params, "oof_pdms_x100": float(T["pdms"][ar, sel].mean() * 100), "switch_rate": float(sw.mean()), "n_switched": int(sw.sum()),
         "n_switched_better": int((sw & (T["pdms"][ar, sel] > pd1)).sum()), "n_switched_worse": int((sw & (T["pdms"][ar, sel] < pd1)).sum()), "delta": {}}
    for m in SUB:
        d = (T[m][ar, sel] - T[m][ar, kC1]) * 100
        r["delta"][m] = bt.ci(d); r["delta"][m]["lo_bonf"] = bt.ci(d, 0.05 / NR)["lo"]
    r["safety_sep_worse"] = [m for m in ("nc", "dac", "ttc", "ep", "c") if r["delta"][m]["hi"] < 0]
    r["ddc_sep_worse_info"] = bool(r["delta"]["ddc"]["hi"] < 0)
    r["clears"] = bool(r["delta"]["pdms"]["lo"] > 0 and not r["safety_sep_worse"] and not r["ddc_sep_worse_info"])
    r["clears_bonferroni"] = bool(r["delta"]["pdms"]["lo_bonf"] > 0 and not r["safety_sep_worse"])
    res["rules"][name] = r
    d = r["delta"]["pdms"]
    print(f"{name[:48]:48s} oof {r['oof_pdms_x100']:.3f} d {d['point']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}] sw {r['switch_rate']*100:.1f}% sepworse {r['safety_sep_worse']} clears {r['clears']} p0 {params[0]}", flush=True)
json.dump(res, open(OUT + "PART_C.json", "w"), indent=1, default=str)
print("DONE")
