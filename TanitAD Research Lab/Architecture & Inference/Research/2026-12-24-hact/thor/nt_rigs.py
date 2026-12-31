"""The camera record of every navtest rig (17), as the planner's own bridge derives it from the logs, keyed by rig. usage: nt_rigs.py INPUTS BANK LOGS OUT. No image is read."""
import collections, gzip, json, sys
sys.path.insert(0, "/home/nvidia/r8ns/code/pkg/code")
import run_bridge8 as RB8
inp, bank, logs, out = sys.argv[1:]
doc = json.load(gzip.open(inp, "rt", encoding="utf-8"))["tokens"]; T = json.load(open(bank + "/index.json", encoding="utf-8"))["tokens"]
by = collections.defaultdict(dict)
for t, r in T.items():
    if t in doc: by[r["rig_key"]].setdefault(doc[t]["log_name"], t)
want = [t for d in by.values() for _, t in sorted(d.items())]                  # one scene of every log, so a rig is read in every log it occurs in
rec = RB8.stage1_rigs(want, doc, logs); R = {}
for t in want:
    r = json.loads(json.dumps(rec[t], default=lambda o: o.tolist())); k = r["rig_key"]
    assert k == T[t]["rig_key"], (t, k)
    f = {q: r[q] for q in ("virtual_R_cam_to_lidar", "f0_sensor2lidar_translation")}
    assert R.setdefault(k, r) and all(R[k][q] == f[q] for q in f), k
A = json.load(open("/home/nvidia/r8ns/nt/RIGS_A1.json", encoding="utf-8")); both = [k for k in R if k in A]
gap = max(abs(a - b) for k in both for q in ("virtual_R_cam_to_lidar", "f0_sensor2lidar_translation") for a, b in zip(sum(R[k][q], []) if isinstance(R[k][q][0], list) else R[k][q], sum(A[k][q], []) if isinstance(A[k][q][0], list) else A[k][q]))
json.dump({k: {q: r[q] for q in ("rig_key", "virtual_R_cam_to_lidar", "f0_sensor2lidar_translation")} for k, r in R.items()}, open(out, "w", encoding="utf-8"), indent=1)
print("ZZNT_RIGS", json.dumps({"rigs": len(R), "logs": len(want), "also_in_training_records": len(both), "largest_difference_there": gap, "heights_m": sorted(round(r["f0_sensor2lidar_translation"][2], 3) for r in R.values())}))
