"""seams of HACT (HAct 2 alone), ECHO, SWAP (HACT with another scene's picture on the 1,000 scenes) in the stored order; the 450 real scenes (and unrehearsed ones) keep the PRIOR_ha0p poses (not read)."""
import sys
import numpy as np
from y_com import *
paths(); sys.path.insert(0, T + "/../taniteval"); from taniteval.bench.navsim.bridge import knots_to_navsim
z = np.load(W + "in.npz"); tok = z["token"]
def plans(kind):
    fs = [np.load(W + f"plan_{kind}{k}.npz") for k in range(NPART)]
    return {t: p for f in fs if len(f["token"]) for t, p in zip(f["token"].tolist(), f["plan"])}
hact = plans("in"); swapped = plans("swap"); e = np.load(W + "plan_echo.npz"); echo = dict(zip(e["token"].tolist(), e["plan"]))
assert set(hact) == set(tok.tolist()) == set(echo) and set(swapped) == set(tok[z["swap_i"]].tolist())
L = np.load(SEAM0); at = {t: i for i, t in enumerate(L["token"].tolist())}
for name, D in (("HACT", hact), ("ECHO", echo), ("SWAP", {**hact, **swapped})):
    po, kn = L["poses"].copy(), L["knots"].copy()
    for t, p in D.items():
        kn[at[t]] = p; po[at[t]] = knots_to_navsim(np.asarray(p, np.float64)).astype(np.float32)
    assert np.isfinite(po).all()
    np.savez(W + f"seam_{name}.npz", token=L["token"], fingerprint=L["fingerprint"], source=L["source"], poses=po, knots=kn, sampling=L["sampling"], arm=np.asarray("Y_" + name)); print("ZZY_SEAM", name, len(D))
print("swapped picture changes the plan on", round(float(np.mean([np.abs(swapped[t] - hact[t]).max() > 0.2 for t in swapped])), 3), "of the swapped scenes (more than 0.2 m)")
