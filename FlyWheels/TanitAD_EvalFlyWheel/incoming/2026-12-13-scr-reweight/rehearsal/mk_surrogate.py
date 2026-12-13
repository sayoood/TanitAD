"""Rehearsal inputs from A1's banked fan (NOT R10-SCR): sel_score -> sel_score_v3; heads = 'planted' (logit of the true sub-score + noise) or 'zero'."""
import os
import sys
import numpy as np
D = "C:/Users/Admin/scrrw/rehearse/"
for mode in ("planted", "zero"):
    for sd, f in (("s0", "fan_R8_LEGAL"), ("s1", "fan_R8_LEGAL_s1")):
        z = np.load(D + f"roll_fh12478/bridge/{f}.npz", allow_pickle=False)
        d = {k: z[k] for k in z.files}
        d["sel_score_v3"] = d.pop("sel_score")
        n = len(d["token"])
        L = np.zeros((n, 149, 5), np.float32)
        if mode == "planted":
            rng = np.random.default_rng(0 if sd == "s0" else 1)
            for i, t in enumerate(d["token"]):
                s = np.load(D + f"scores_{sd}/{t}.npz")
                for j, k in enumerate(("nc", "dac", "ttc", "c", "ep")):
                    p = np.clip(s[k].astype(float), 0.02, 0.98)
                    L[i, :, j] = np.log(p / (1 - p)) + 2.0 * rng.normal(size=149)
        d["r10_term_logits"] = L
        os.makedirs(D + mode, exist_ok=True)
        np.savez(D + f"{mode}/{f}.npz", **d)
print("ok")
