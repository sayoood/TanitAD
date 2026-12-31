"""bank_kin3_check.py SEED -- the bank-side consistency of the label's own speed (CPU, reads only kin3 and arc of each bank shard; no model, no GPU). The swap writes the bank record's kin3 into the batch
(v8f_dagger.swap_rows: new["kin3"][rows] = rec["kin3"]) and the label is logged speed - kin3[:, 0]. The pose array carries no speed (x, y, yaw), so the independent route to the own speed is the record's own arc
(cumulative arc length of the own history, 16 frames): arc[:, -1] - arc[:, -2] must equal kin3[:, 0] x the history spacing (0.2 s), to float precision, on every record with kin3[:, 0] > 1 m/s.
Writes records/bank_kin3_arc_s<seed>.json. EVIDENCE CLASS: MEASURED consistency (kin3[:, 0] is the own track's speed at NOW); it does NOT prove kin3[:, 0] equals the T1 read's st.d['v'][t0] (the read's own state), which stays
UNVERIFIED here and is covered at the GPU smoke only for the label (logged - bank kin3), not for the read."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
KIT12 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
seed = sys.argv[1] if len(sys.argv) > 1 else "0"
d = f"C:/Users/Admin/deepbank/bank/s{seed}"
res = {"bank": d, "shards": [], "history_spacing_s": 0.2}
n = 0
worst = 0.0
for k in range(4):
    z = np.load(f"{d}/shard_{k:03d}of004.npz")
    kin3, arc = z["kin3"], z["arc"]
    da = arc[:, -1] - arc[:, -2]
    m = np.isfinite(da) & np.isfinite(kin3[:, 0]) & (kin3[:, 0] > 1.0)
    err = np.abs(da[m] - 0.2 * kin3[m, 0])
    res["shards"].append({"shard": k, "n_records": int(len(kin3)), "n_checked": int(m.sum()), "max_abs_err_m": float(err.max()), "median_abs_err_m": float(np.median(err))})
    n += int(m.sum())
    worst = max(worst, float(err.max()))
res.update(n_checked=n, max_abs_err_m=worst, at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
json.dump(res, open(f"{KIT12}/records/bank_kin3_arc_s{seed}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "shards"}))
