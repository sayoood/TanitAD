import numpy as np, sys, json
f = sys.argv[1]
z = np.load(f)
ci, t0, tick, reason, r, j = (z[k] for k in ("ci","t0","tick","reason","r","j"))
print("n", len(ci), "ticks", np.unique(tick))
m1 = tick == 1
c1, t1, re1, r1 = ci[m1], t0[m1], reason[m1], r[m1]
# per-clip window range from tick-1 rows (one row per window)
order = np.lexsort((t1, c1)); c1o, t1o = c1[order], t1[order]
uc, st, cnt = np.unique(c1o, return_index=True, return_counts=True)
tmax = np.maximum.reduceat(t1o, st); tmin = np.minimum.reduceat(t1o, st)
print("clips", len(uc), "windows", len(c1), "mean windows/clip", cnt.mean(), "contig", bool(((tmax - tmin + 1) == cnt).all()))
tm = dict(zip(uc.tolist(), tmax.tolist()))
tmx = np.array([tm[c] for c in c1.tolist()])
res = {"n_windows": int(len(c1))}
for k in (1, 2, 3):
    proxy = int(((t1 + 10 * k) > tmx).sum())            # j > T-31  (T-31 == tmax)
    res[f"proxy_end_edge_by_j_tick{k}"] = proxy
    res[f"proxy_frac_tick{k}"] = proxy / len(c1)
for k in (1, 2):
    mk = tick == k
    res[f"measured_end_edge_tick{k}"] = int((reason[mk] == 3).sum())
    res[f"measured_ok_tick{k}"] = int((reason[mk] == 0).sum())
    res[f"measured_n_tick{k}"] = int(mk.sum())
print(json.dumps(res, indent=1))
