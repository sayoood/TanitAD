"""L2_BCE read (PREREG_REFE_BCE section 5 + AMENDMENT_1), from the official cv_select files and the saved step-0 logits.  python l2bce_read.py <RUN> <L2_RUN> <out.json>
Paired log-cluster bootstrap over the 107 logs, 10,000 draws, seed 20260927.  Controls: step-0 logits equal Level 2's; each arm's official gain is reproduced; the red arm chooses step 0."""
import json, sys
import numpy as np
RUN, L2, OUT = sys.argv[1:4]; S = (250, 500, 1000, 2000)
J = {"bce": json.load(open(f"{RUN}/cv_select_s0.json")), "foc": json.load(open(f"{L2}/cv_select_s0.json")), "red": json.load(open(f"{RUN}/cv_select_red.json"))}
logs = sorted(J["bce"]["per_log"]); n = np.array([J["bce"]["per_log"][l]["n"] for l in logs], float)
assert logs == sorted(J["foc"]["per_log"]) and all(J["foc"]["per_log"][l]["n"] == m for l, m in zip(logs, n)) and len(logs) == 107
K = [k for k in J["bce"]["per_log"][logs[0]]["per_step"]["0"] if "pdms" in k][0]
col = lambda a, s: np.array([J[a]["per_log"][l]["per_step"][str(s)][K] for l in logs], float)
off = J["bce"]["per_step"]["0"]["oof_pdms"]; c0 = col("bce", 0); m = (c0 * n).sum() / n.sum(); wt = n if min(abs(m - off), abs(100 * m - off)) < 1e-6 else np.ones_like(n)
sc = off / ((c0 * wt).sum() / n.sum()); rng = np.random.default_rng(20260927)
W = np.stack([np.bincount(rng.integers(0, len(logs), len(logs)), minlength=len(logs)) for _ in range(10000)]).astype(float)
def ci(x):
    v = (W @ (x * wt)) / (W @ n) * sc; return [round(float((x * wt).sum() / n.sum() * sc), 3), round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
T = {s: {"bce-C1": ci(col("bce", s) - c0), "focal-C1": ci(col("foc", s) - col("foc", 0)), "bce-focal": ci(col("bce", s) - col("foc", s))} for s in S}
d0 = float(np.abs(np.load(f"{RUN}/oof/oof_s0_step00000.npy").astype(np.float64) - np.load(f"{L2}/oof/oof_s0_step00000.npy").astype(np.float64)).max())
gain = {a: {s: J[a]["margin"][str(s)]["gain"]["point"] for s in S} for a in J}
C = {"step0_logits_max_abs_diff_vs_level2": d0, "CTRL-STEP0": d0 <= 1e-3, "CTRL-GAIN": all(abs(T[s]["bce-C1"][0] - gain["bce"][s]) < 2e-3 and abs(T[s]["focal-C1"][0] - gain["foc"][s]) < 2e-3 for s in S),
     "CTRL-RED": J["red"]["chosen_step"] == 0, "CTRL-CV": all(J[a]["ctrl_step0_gain_zero_exactly"] for a in ("bce", "red"))}
valid = all(v for k, v in C.items() if k.startswith("CTRL")); el = J["bce"]["eligible_steps"]; g = T[2000]["bce-C1"][0]; q = T[2000]["bce-focal"]
if not valid: o = "INVALID"
elif el: o = f"OUTCOME 1: eligible at {el}, chosen {J['bce']['chosen_step']}: the navtest read opens under SSPOOL's bars; seed 1 before any ADOPT"
elif g <= -0.5: o = "OUTCOME 3: the loss is not the only cause at this capacity; next lever = step size (lr, batch)"
else: o = "OUTCOME 2 NULL-CV; loss at full stack " + ("CONFIRMED" if q[1] > 0 else "NOT CONFIRMED") + ("; within 0.5 of C1: next lever = the proposal set" if abs(g) <= 0.5 else "")
json.dump({"table": T, "controls": C, "eligible": el, "outcome": o, "gain_red": gain["red"]}, open(OUT, "w"), indent=1)
for s in S: print(s, T[s])
print(C); print("ZZL2BCE_READ", o)
