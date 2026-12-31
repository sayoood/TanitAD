"""rmap_who.py: is the road reader too weak to count? Where it is good (its own scene error low), does it help there? And who knows the road better, it or Bf0? D, stored picks and maps, exploratory."""
import sys
import numpy as np, torch, runpy, io, contextlib
H = "/home/nvidia/hact"; sys.argv = ["rmap_read.py"]
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(f"{H}/sim/phys/rmap_read.py")
R2, P, t, fin, log, n = g["R2"], g["P"], g["t"], g["fin"], g["log"], g["n"]; r = np.load(f"{H}/sim/phys/rmap_d.npz"); w = r["road"]; err = ((r["logit"] > 0) != w)[:, :12, 28:93].mean((1, 2))                 # wrong share of the places up to 24 m ahead, 8 m across
u = np.load(f"{H}/work2/infer/Bf0_d.npz")["sub"].astype(np.float64); val = lambda p: R2.values(P, g["rule"](np.concatenate([p[..., None], u[..., 1:]], -1)).argmax(1)); b = val(u[..., 0]); o = g["lg"](u[..., 0])[..., None]; ctl = val(g["fit"]([o])[0]); v = val(g["fit"]([o, g["lay"](g["Q"])])[0]); tr = val(g["fit"]([o, g["lay"](g["T"])])[0]); tt = val(t[..., 1])
q = np.quantile(err, (0, .25, .5, .75, 1)); print("wrong places per scene, quartiles", q.round(4).tolist())
for i in range(4):
    m = (err >= q[i]) & (err <= q[i + 1]) if i == 3 else (err >= q[i]) & (err < q[i + 1]); f = lambda x: "%+.2f [%+.2f, %+.2f]" % tuple(R2.boot((x["PDMS"] - ctl["PDMS"])[m], log[m]))
    print("quarter %d of the scenes by the reader's error (%.1f %% wrong): Bf0 %.2f | + road read %s | + true road on the grid %s | full truth %s" % (i + 1, 100 * err[m].mean(), b["PDMS"][m].mean(), f(v), f(tr), f(tt)))
