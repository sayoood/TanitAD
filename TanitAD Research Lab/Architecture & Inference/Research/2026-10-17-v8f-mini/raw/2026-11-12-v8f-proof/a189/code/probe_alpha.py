"""probe_alpha.py -- does a wider ridge grid bring the clip-permuted control to 0 without changing the real read? CPU. Build-time diagnostic on CTLr_s0 (E0 tokens)."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
import numpy as np
import reader_a189 as R
import wua_a1 as A1
st = R.load_states(f"{R.OUT}/STATES_CTLr_s0.npz"); fr = R.Frame(st); gp = fr.permuted_gap()
mp = np.isfinite(fr.ego).all(1) & np.isfinite(gp) & (gp >= 0) & (gp <= 60)
for grid in ((0.1, 1.0, 10.0, 100.0, 1000.0), (0.1, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5, 1e6)):
    A1.ALPHAS = grid
    o = {}
    for s in R.STAGES:
        X = st[s].astype(np.float64)
        a, _ = R.read_state(fr, X, fr.gap, fr.mask("main")); b, _ = R.read_state(fr, X, gp, mp)
        o[s] = (round(R.dr2(a, fr.W)["dr2"], 4), round(R.dr2(b, fr.W)["dr2"], 4))
    print(len(grid), "real, perm:", o, flush=True)
