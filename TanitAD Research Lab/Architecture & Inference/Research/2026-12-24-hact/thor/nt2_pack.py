"""The file HAct 2 reads on navtest: plans, the planner's ranking, turn command and measured motion, and which two frames belong to a scene. Every field that would hold an answer (scores, first failures, direction, the human's drive, road users) is blank, so nothing of it can reach a pick.
nt2_pack.py WORK SET SCRIPTS PROBE_DIR TANITEVAL   reads WORK/pack_SET.npz and WORK/p2, writes WORK/in2_SET.npz"""
import json, os, sys
import numpy as np
WN, SET, S, SC, TE = sys.argv[1:]; sys.path[:0] = [S + "/..", S]
import hact2_data as D2, hact_data as D
D._init(SC, TE, [], ""); RF = D._W["RF"]; z = np.load(f"{WN}/pack_{SET}.npz"); n, m = z["terms"].shape[:2]; tok = z["token"].tolist(); T, A = len(D2.T_BOX), D2.A_MAX
keys = {(k[0], k[1]): i for i, k in enumerate(json.load(open(f"{WN}/p2/keys.json"))["keys"])}; st = json.load(open(f"{WN}/p2/state.json")); assert st["done"] == st["n"] == len(keys)
fr = np.full((n, len(D2.STEPS)), -1, np.int64)
for i, t in enumerate(tok):
    for h, j in enumerate(D2.STEPS): fr[i, h] = keys.get((f"nt:{t}", j), -1)
assert (fr[:, :2] >= 0).all() and (fr[:, 2:] < 0).all(), "frames"                 # the present one and the one 0.5 s before, no later one
off = np.stack([D2.off_command(RF, z["fan"][i], int(z["cmd"][i])) for i in range(n)])
np.savez(f"{WN}/in2_{SET}.npz", **{k: z[k] for k in ("token", "log", "fan", "key", "v0", "a0", "yr", "cmd")}, off_cmd=off, frames=fr, frames_sha=st["sha"],
         terms=np.zeros_like(z["terms"]), log_xy=np.zeros_like(z["log_xy"]), log_ok=np.zeros_like(z["log_ok"]), ddc=np.zeros((n, m), np.float32), t_fail=np.full((n, m, 4), 255, np.uint8), prog=np.zeros((n, m), np.float32), ref=np.zeros(n, np.float32),
         box=np.zeros((n, A, T, 5), np.float16), box_t=np.zeros((n, T), bool), box_ok=np.zeros((n, A, T), bool), kind=np.full((n, A), 2, np.int8), pose=np.zeros((n, len(D2.STEPS), 3), np.float32))
print("ZZNT2_IN", SET, n, "scenes; plans against the turn command %.3f" % off.mean())
