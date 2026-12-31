"""build_head_csv.py -- joins the eval-141 per-frame lead-speed head table (ADD152, tier T0: heads on cached tokens of logged frames) with the label closing speed
(leadspeed.token_labels on the join, the row-217 labels: least-squares slope of the gap over the last <= RUN_MAX valid frames, NEGATIVE = the gap shrinks).
Input : rulefc/hc/table/HEAD_TABLE.npz (est = mean of the two row-217 heads, frames 0-8 NaN).  Output: head_label_table.csv (clip_index, frame, head_closing, label_closing, c148, c149).
Control: the Pearson r of est against the label over all finite pairs must match TABLE.json's reproduced eval-141 r (0.426 / 0.445 per head; the mean 0.513 is stated in the table card)."""
import sys, os, csv, json
import numpy as np
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/rulefc/leadspeed")
import leadspeed as L

RC = "F:/TanitAD-scratch/v8proof/rulefc"; OUT = "F:/TanitAD-scratch/v8proof/visuals"
J = np.load("F:/TanitAD-scratch/v8proof/rhacc10k/pins/join_eval141.npz", allow_pickle=True); J = {k: J[k] for k in J.files}
d = np.load(f"{RC}/hc/table/HEAD_TABLE.npz")
rows = []; r_est, r_148, r_149, r_lab = [], [], [], []
for ci in sorted(set(int(x) for x in d["clip_index"])):
    m = d["clip_index"] == ci; fr = d["frame"][m]; T = int(fr.max()) + 1
    o, n = int(J["off"][ci]), int(J["n"][ci])
    lv = (np.asarray(J["lead_valid"][o:o + n]) == 1).astype(int); hv = np.asarray(J["has"][o:o + n]).astype(int)
    _, _, clos = L.token_labels(2 * np.arange(n), hv, lv, np.asarray(J["lead_gap"][o:o + n], np.float64), T)
    for f, e, a, b in zip(fr, d["est"][m], d["c148"][m], d["c149"][m]):
        rows.append((ci, int(f), e, clos[f], a, b))
        if np.isfinite(clos[f]) and np.isfinite(e): r_lab.append(clos[f]); r_est.append(e); r_148.append(a); r_149.append(b)
r = lambda x: float(np.corrcoef(x, r_lab)[0, 1])
ctl = dict(n=len(r_lab), r_c148=r(r_148), r_c149=r(r_149), r_est=r(r_est))
print(ctl, "published eval-141 closing r: 0.4256 / 0.4446")
assert abs(ctl["r_c148"] - 0.4255526531822995) < 0.002 and abs(ctl["r_c149"] - 0.4445759283818997) < 0.002, "label join does not reproduce the row-217 r"
with open(f"{OUT}/head_label_table.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["clip_index", "frame", "head_closing", "label_closing", "c148", "c149"])
    for row in rows: w.writerow([row[0], row[1], row[2], row[3], row[4], row[5]])
json.dump(ctl, open(f"{OUT}/head_label_table_control.json", "w"), indent=1)
