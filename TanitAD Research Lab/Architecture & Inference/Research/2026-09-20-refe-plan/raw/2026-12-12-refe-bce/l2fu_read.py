"""Reads of the AMENDMENT_2_REFE_BCE arms.  python l2fu_read.py lr|s1 <RUN> <comparator RUN> <L2_RUN> <out.json>   comparator: lr -> L2_BCE's run folder; s1 -> Level 2's (gamma 2, seed 1)
Paired log-cluster bootstrap, 107 logs, 10,000 draws, seed 20260927.  Answers another draw of logs, not another training run."""
import json, sys
import numpy as np
ARM, RUN, CMP, L2, OUT = sys.argv[1:6]; S = (250, 500, 1000, 2000); a = "s0" if ARM == "lr" else "s1"; FLOOR = 0.4
J = {"arm": json.load(open(f"{RUN}/cv_select_{a}.json")), "cmp": json.load(open(f"{CMP}/cv_select_{a}.json"))}
if ARM == "lr": J["red"] = json.load(open(f"{RUN}/cv_select_red.json"))
logs = sorted(J["arm"]["per_log"]); n = np.array([J["arm"]["per_log"][l]["n"] for l in logs], float)
assert logs == sorted(J["cmp"]["per_log"]) and all(J["cmp"]["per_log"][l]["n"] == m for l, m in zip(logs, n)) and len(logs) == 107
K = [k for k in J["arm"]["per_log"][logs[0]]["per_step"]["0"] if "pdms" in k][0]
col = lambda x, s: np.array([J[x]["per_log"][l]["per_step"][str(s)][K] for l in logs], float)
off = J["arm"]["per_step"]["0"]["oof_pdms"]; c0 = col("arm", 0); m = (c0 * n).sum() / n.sum(); wt = n if min(abs(m - off), abs(100 * m - off)) < 1e-6 else np.ones_like(n)
sc = off / ((c0 * wt).sum() / n.sum()); rng = np.random.default_rng(20260927)
W = np.stack([np.bincount(rng.integers(0, len(logs), len(logs)), minlength=len(logs)) for _ in range(10000)]).astype(float)
def ci(x):
    v = (W @ (x * wt)) / (W @ n) * sc; return [round(float((x * wt).sum() / n.sum() * sc), 3), round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
T = {s: {"arm-C1": ci(col("arm", s) - c0), "cmp-C1": ci(col("cmp", s) - col("cmp", 0)), "arm-cmp": ci(col("arm", s) - col("cmp", s)), "switch_rate_vs_c1": round(J["arm"]["per_step"][str(s)]["switch_rate_vs_c1"], 3)} for s in S}
d0 = float(np.abs(np.load(f"{RUN}/oof/oof_{a}_step00000.npy").astype(np.float64) - np.load(f"{L2}/oof/oof_{a}_step00000.npy").astype(np.float64)).max())
gain = {x: {s: J[x]["margin"][str(s)]["gain"]["point"] for s in S} for x in J}
C = {"step0_logits_max_abs_diff_vs_level2": d0, "CTRL-STEP0": d0 <= 1e-3, "CTRL-GAIN": all(abs(T[s][f"{x}-C1"][0] - gain[x][s]) < 2e-3 for x in ("arm", "cmp") for s in S), "CTRL-CV": all(J[x]["ctrl_step0_gain_zero_exactly"] for x in J)}
if ARM == "lr": C["CTRL-RED"] = J["red"]["chosen_step"] == 0
def outcome(valid, el, g, q, sw):
    if not valid: return "INVALID"
    if el: return f"A: eligible at {el}: the card's outcome 1 applies to this arm; its seed 1 is trained before any ADOPT"
    if g <= -0.5: return "C: the step size is NOT sufficient; the remaining differences are the frozen trunk, the pool and the tracked label source"
    if q[1] > 0 and q[0] >= FLOOR: return "B: STEP SIZE CONFIRMED as a further cause; next lever outside the scorer" if sw >= 0.10 else "D: the scorer did not move (switch rate below 0.10): no step-size effect shown"
    return "D: no step-size effect shown"
assert [outcome(*x)[0] for x in ((1, [250], 1, [1, 1, 1], 1), (1, [], -0.5, [2, 1, 3], 1), (1, [], -0.1, [2, 1, 3], 0.5), (1, [], -0.1, [2, 1, 3], 0.05), (1, [], -0.1, [0.3, 0.1, 0.5], 0.5), (0, [250], 1, [1, 1, 1], 1))] == list("ACBDDI")
valid = all(v for k, v in C.items() if k.startswith("CTRL")); el = J["arm"]["eligible_steps"]; z = T[2000]
o = outcome(valid, el, z["arm-C1"][0], z["arm-cmp"], z["switch_rate_vs_c1"]) if ARM == "lr" else ("INVALID" if not valid else f"seed 1: eligible steps {el}, chosen {J['arm']['chosen_step']}; ADOPT is decided by the card's navtest rule, not here")
json.dump({"arm": ARM, "table": T, "controls": C, "eligible": el, "outcome": o, "gain": gain}, open(OUT, "w"), indent=1)
for s in S: print(s, T[s])
print(C); print("ZZL2FU_READ", o)
