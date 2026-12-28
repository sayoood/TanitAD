"""Beside card H-HACT2-24, no marks: every term of HAct 2 alone against the echo, holding the motion and the planner on the simulated scenes, paired bootstrap over recordings (B 2,000). Reads the official rows anew, without y_read's functions."""
import csv, glob, json
import numpy as np
W = "/home/nvidia/hact/p/y/full/"; z = np.load(W + "in.npz"); tok, log = z["token"].astype(str), z["log"].astype(str)
import re; NR = re.search(r'NR\s*=\s*(.+)', open("/home/nvidia/hact/p/y/y_com.py").read()).group(0); ns = {}; exec("R='/home/nvidia/'\n" if "R +" in NR else "", ns)
try: exec(NR.split(";")[0], ns); NR = ns["NR"]
except Exception as e: print("NR line:", NR[:200], e); raise
def rows(fs): return {r["token"]: r for f in fs for r in csv.DictReader(open(f)) if not r["token"].startswith("extended")}
A = {a: rows(glob.glob(W + f"scores/{a}_k*/score_{a}_k*__navhard_two_stage.csv")) for a in ("HACT", "ECHO")}; A.update({n: rows(glob.glob(NR + f"scores_navhard_thor/{a}_THOR/*__navhard_two_stage.csv")) for n, a in (("HOLD", "PRIOR_ha0p"), ("PLANNER", "R8_LEGAL"))})
K = ["score"] + [k + "_stage_two" for k in ("no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance", "traffic_light_compliance", "ego_progress", "time_to_collision_within_bound", "lane_keeping", "history_comfort", "two_frame_extended_comfort")]
X = {a: np.array([[float(r[t][k]) for k in K] for t in tok]) * 100 for a, r in A.items()}; u = np.unique(log); by = [np.flatnonzero(log == g) for g in u]; n = np.array([len(i) for i in by]); d = np.random.default_rng(1).integers(0, len(u), (2000, len(u)))
for b in ("ECHO", "HOLD", "PLANNER"):
    x = X["HACT"] - X[b]; s = np.array([x[i].sum(0) for i in by]); q = np.percentile(s[d].sum(1) / n[d].sum(1)[:, None], [2.5, 97.5], axis=0); print("HAct 2 alone minus", b)
    for j, k in enumerate(K): print(f"   {k.replace('_stage_two', ''):32s} {X['HACT'][:, j].mean():6.2f} - {X[b][:, j].mean():6.2f} = {x[:, j].mean():+6.2f} [{q[0, j]:+.2f}, {q[1, j]:+.2f}]{' WORSE' if q[1, j] < 0 else ' better' if q[0, j] > 0 else ''}")
