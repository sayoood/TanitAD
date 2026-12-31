"""Is the straight-through-junction TTC loss of R10-BEV and R10-WPS two findings, or one lucky comparator?  Both were paired with A1X-C.  MM 4a3d05, 2026-12-14.  CPU only, read-only on the scores.
Paired log-cluster bootstrap (B 2000, seed 0; another draw of LOGS only), own implementation, checked against the official verdicts' rows."""
import csv, gzip, json, sys, numpy as np
RK = "/home/nvidia/r8ns/nt/readkit_mm/FlyWheels/TanitAD_EvalFlyWheel/incoming/"; TR = "/home/nvidia/r8ns/nt/thor_read/"; PC = "/home/nvidia/r8ns/nt/readkit_mm/podcsv/"
import importlib.util
sys.path[:0] = [RK + "2026-12-07-r10-arm-read/code", RK + "2026-12-02-nt-a1-navtest-read/code"]; import r10_read as R
F = {"A0": PC + "r8nt_a0_{}.csv", "A1": PC + "r8nt_a1_{}.csv", "A1XC": TR + "a1xc/navtest/xc/scores_navtest/r8nt_xc_{0}/r8nt_xc_{0}.csv", "BEV": TR + "r10bev/navtest/rb/scores_navtest/r8nt_rb_{0}/r8nt_rb_{0}.csv", "WPS": TR + "r10wps/navtest/rw/scores_navtest/r8nt_rw_{0}/r8nt_rw_{0}.csv"}
C = {"TTC": "time_to_collision_within_bound", "PDMS": "score", "NC": "no_at_fault_collisions", "DAC": "drivable_area_compliance", "EP": "ego_progress"}
rows = {(m, s): {r["token"]: r for r in csv.DictReader(open(F[m].format(s), encoding="utf-8")) if len(r["token"]) == 16} for m in F for s in ("R8_LEGAL", "R8_LEGAL_s1")}
toks = sorted(rows["A1XC", "R8_LEGAL"]); assert len(toks) == 12146 and all(set(v) == set(toks) for v in rows.values())
J = json.load(gzip.open("/home/nvidia/r8ns/navtest/inputs/navtest_inputs.json.gz", "rt")); 
def logs(J):
    for k in ("records", "tokens", "scenes", "items"):
        if isinstance(J, dict) and k in J: J = J[k]; break
    it = J.items() if isinstance(J, dict) else ((r["token"], r) for r in J)
    return {t: r.get("log_name") or r.get("log") for t, r in it if isinstance(r, dict) and (r.get("log_name") or r.get("log"))}
LG = logs(J); assert all(t in LG for t in toks), (type(J), list(J)[:5] if isinstance(J, dict) else None); ul = sorted({LG[t] for t in toks}); li = np.array([ul.index(LG[t]) for t in toks]); print("logs", len(ul))
SL = R.cap_slices(R.load_cap_labels(RK + "2026-12-04-capscorecard/fixtures"), toks); V = {k: np.array([float(v[t][c]) for t in toks]) for k, v in rows.items() for c in [C["TTC"]]}; VA = {(m, s, n): np.array([float(v[t][c]) for t in toks]) for (m, s), v in rows.items() for n, c in C.items()}
rng = np.random.default_rng(0); W = np.stack([np.bincount(rng.integers(0, len(ul), len(ul)), minlength=len(ul)) for _ in range(2000)]).astype(float)
def ci(d, m):
    a = np.bincount(li[m], d[m], len(ul)); n = np.bincount(li[m], minlength=len(ul)).astype(float); b = 100 * (W @ a) / (W @ n); return 100 * d[m].mean(), *np.percentile(b, [2.5, 97.5])
def mask(x):
    x = x[1] if isinstance(x, tuple) else x; x = np.asarray(x); return x if x.dtype == bool else np.isin(np.arange(len(toks)), x)
out = {}; S = [k for k in SL if "straight" in k or k in ("all_tokens", "cap1", "cap6_not_red", "cap2_right")]; M = {"all": np.ones(len(toks), bool), **{k: mask(SL[k]) for k in S}}
for k, m in M.items():
    print(f"== {k} n={int(m.sum())} TTC mean: " + " ".join(f"{x} {100*VA[x,'R8_LEGAL','TTC'][m].mean():.2f}/{100*VA[x,'R8_LEGAL_s1','TTC'][m].mean():.2f}" for x in F))
    for a, b in (("A1XC", "A1"), ("BEV", "A1XC"), ("WPS", "A1XC"), ("BEV", "A1"), ("WPS", "A1"), ("A1", "A0")):
        o = [ci(VA[a, s, "TTC"] - VA[b, s, "TTC"], m) for s in ("R8_LEGAL", "R8_LEGAL_s1")]; out[f"{k}|{a}-{b}"] = o; print(f"   {a}-{b}: " + " | ".join(f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]{' SEP' if x[1]*x[2] > 0 else ''}" for x in o))
m = M["cap3_straight_through"]
for s in ("R8_LEGAL", "R8_LEGAL_s1"):
    g = {x: VA[x, s, "TTC"] for x in F}; lb, lw = (g["BEV"] < g["A1XC"]) & m, (g["WPS"] < g["A1XC"]) & m; both = lb & lw; wb, ww = (g["BEV"] > g["A1XC"]) & m, (g["WPS"] > g["A1XC"]) & m
    print(f"{s}: lost BEV {lb.sum()} WPS {lw.sum()} both {both.sum()} (chance {lb.sum()*lw.sum()/m.sum():.1f}) | won {wb.sum()} {ww.sum()} both {(wb & ww).sum()} | A1 also failed there: BEV-lost {np.mean(g['A1'][lb] < 1):.2f}, WPS-lost {np.mean(g['A1'][lw] < 1):.2f}, both-lost {np.mean(g['A1'][both] < 1):.2f}, slice base rate {np.mean(g['A1'][m] < 1):.3f}")
    d = g["BEV"] - g["WPS"]; x = ci(d, m); print(f"   BEV-WPS {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]; corr of the two deltas {np.corrcoef((g['BEV']-g['A1XC'])[m], (g['WPS']-g['A1XC'])[m])[0,1]:.3f}")
json.dump(out, open("/home/nvidia/r8ns/nt/readkit_mm/out/shared_ctrl.json", "w"), indent=1)
