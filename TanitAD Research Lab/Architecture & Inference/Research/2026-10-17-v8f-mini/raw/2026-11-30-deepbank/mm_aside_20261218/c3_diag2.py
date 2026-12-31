"""C3 diagnostic 2 (post-hoc, names nothing): v_a_ms per the label schema is v(NOW + 2 s). Read the join's own v_a at rows t0 + s and
check (a) the row/clip alignment: join v_a at t0 equals the code's v_a; (b) logged v(t0) equals join v_a at row t0 - 2 s (10 Hz rows)."""
import numpy as np
J = np.load("F:/TanitAD-scratch/strat1/read/inputs/join_eval141.npz", allow_pickle=True)
VA = 22                                                       # CONS_FIELDS = 12 lat + 10 lon + SPEED_GOAL; v_a_ms is the first SPEED_GOAL cell
off, n, cons, now = J["off"], J["n"], J["cons"], J["now_s"]
print("now_s step (s), first clip:", np.round(np.diff(now[off[0]:off[0] + 4]), 3))
z = np.load("F:/TanitAD-scratch/rollhist/deepbank/next_recov/codecarry/out/BS4_s0_code.npz")
ci, t0 = z["ci"].astype(int), z["t0"].astype(int)
m = (z["has"] > 0) & np.isfinite(z["v_a"])
row = off[ci] + t0
ok_rows = (t0 < n[ci])
a = cons[row[m & ok_rows], VA]
print("(a) join v_a at t0 == code v_a: max abs", float(np.nanmax(np.abs(a - z["v_a"][m & ok_rows]))), "n", int((m & ok_rows).sum()))
for s in (0, 5, 10, 15, 20, 25, 30):
    k = m & (t0 - s >= 0)
    r = off[ci[k]] + t0[k] - s
    x = cons[r, VA]; f = np.isfinite(x)
    print("(b) |join v_a at row t0-%2d - logged v(t0)| median %.4f  p90 %.4f  n %d" % (s, np.median(np.abs(x[f] - z["logged_v"][k][f])), np.percentile(np.abs(x[f] - z["logged_v"][k][f]), 90), f.sum()))
