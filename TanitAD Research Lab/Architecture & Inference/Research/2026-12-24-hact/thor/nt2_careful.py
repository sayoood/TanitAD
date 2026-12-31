"""The careful rule of PREREG_HACT2E.md, for one head's stored scores: distance kept counts 15 instead of 5, direction 0.20 instead of 0.05; nothing else changes. Only for heads trained with --say factors, whose score is SAY_SCALE times the rule.
nt2_careful.py OUT.npz IN.npz RUN_DIR"""
import json, os, sys
import numpy as np
def careful(res, sub, scale):
    """score + scale * ((15 - 5)/12 * NC * DAC * TTC - (0.20 - 0.05) * (1 - DDC)); sub is stored as DAC, NC, TTC, DDC, EP."""
    u = sub.astype(np.float64); r = res.copy(); r[..., 0] += scale * (10 / 12 * u[..., 1] * u[..., 0] * u[..., 2] - .15 * (1 - u[..., 3])); return r
if __name__ == "__main__":
    o, a, run = sys.argv[1:]; sys.path.insert(0, f"/home/nvidia/hact/tree_{open('/home/nvidia/hact/COMMIT').read()[:12]}/stack"); from tanitad.models.hact2 import SAY_SCALE
    c = json.dumps(json.load(open(os.path.join(run, "config.json")))); assert '"say": "factors"' in c, "this head does not speak through its factors"
    x = dict(np.load(a)); assert o != a and "rule" not in x, "already careful"; x["res"] = careful(x["res"], x["sub"], SAY_SCALE); x["rule"] = np.array("careful"); np.savez(o, **x); print("ZZNT2_CAREFUL", o, len(x["token"]), "scale", SAY_SCALE)
