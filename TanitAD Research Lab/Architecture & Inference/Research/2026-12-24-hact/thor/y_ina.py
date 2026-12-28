"""navsim-cpu python. Reads the 5,462 simulated scenes (motion, command, initial token, how far off the recorded path) and checks the definitions of v0, a0, yaw rate, command on navtest (logs against the pack)."""
import glob, os, pickle, sys
import numpy as np
sys.path.insert(0, "/home/nvidia/navsim-thor/code/thor"); import thor_compat; thor_compat.install()
from y_com import *
sys.path.insert(0, T)
from tanitad.eval.r10rl_families import parse_command


def yaw_of(q):
    q = np.asarray(q, np.float64); return np.arctan2(2 * (q[0] * q[3] - q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))     # pyquaternion yaw_pitch_roll[0], what NAVSIM uses


def motion(v, a, y_prev, y, t_prev, t):
    dy = y - y_prev
    return float(np.hypot(v[0], v[1])), float(a[0]), float(np.arctan2(np.sin(dy), np.cos(dy)) / ((t - t_prev) / 1e6))


# ---- definitions on navtest: the same function on the logs must give the pack's numbers
P = np.load(WN + "pack_nts0.npz"); tok, log = P["token"].astype(str), P["log"].astype(str); v0, a0, yr, cmd = (P[k] for k in ("v0", "a0", "yr", "cmd"))
logs = np.unique(log); LG = {}
def load(x):
    return pickle.load(open(LOGS + x + ".pkl", "rb"))
diff, ndone = np.zeros(3), 0; bad = 0
for x in logs[:: max(len(logs) // 40, 1)]:
    fr = load(x); row = {f["token"]: i for i, f in enumerate(fr)}
    for i in np.flatnonzero(log == x):
        j = row[tok[i]]; f, p = fr[j], fr[j - 1]; e = f["ego_dynamic_state"]
        m = motion(e[:2], e[2:4], yaw_of(p["ego2global_rotation"]), yaw_of(f["ego2global_rotation"]), p["timestamp"], f["timestamp"])
        diff = np.maximum(diff, np.abs(np.array(m) - [v0[i], a0[i], yr[i]])); bad += parse_command(f["driving_command"]) != cmd[i]; ndone += 1
print("Y_DEF navtest scenes", ndone, "| largest difference v0 %.2g m/s, a0 %.2g m/s2, yr %.2g rad/s" % tuple(diff), "| command differs on", int(bad), flush=True)
assert diff[0] < 1e-3 and diff[1] < 1e-3 and diff[2] < 1e-3 and bad == 0, "definitions differ"
# ---- the simulated scenes
files = sorted(glob.glob(PKL + "*.pkl")); assert len(files) == 5462
if REH:
    files = [PKL + s + ".pkl" for s in json.load(open(W + "reh_scenes.json"))]
out = {k: [] for k in ("scene", "token", "log", "v0", "a0", "yr", "cmd", "off_path_m", "vy")}; cache = {}
for q, f in enumerate(files):
    d = pickle.load(open(f, "rb")); md = d["scene_metadata"]; assert md["num_history_frames"] == 4
    a, b = d["frames"][2], d["frames"][3]; e = b["ego_status"]
    m = motion(e["ego_velocity"], e["ego_acceleration"], a["ego_status"]["ego_pose"][2], e["ego_pose"][2], a["timestamp"], b["timestamp"])
    c = parse_command(e["driving_command"]); assert c >= 0, "command"
    x = md["log_name"]
    if x not in cache:
        fr = load(x); cache[x] = np.array([g["ego2global_translation"][:2] for g in fr], np.float64)
    pl = cache[x]; p = np.asarray(e["ego_pose"][:2], np.float64); s, t = pl[:-1], pl[1:] - pl[:-1]
    u = np.clip(((p - s) * t).sum(1) / np.maximum((t * t).sum(1), 1e-9), 0, 1); off = float(np.linalg.norm(p - s - u[:, None] * t, axis=1).min())
    for k, val in zip(out, (md["scene_token"], md["initial_token"], x, *m, c, off, float(e["ego_velocity"][1]))):
        out[k].append(val)
    assert md["scene_token"] == os.path.basename(f)[:-4]
    if q % 1000 == 0:
        print(q, "of", len(files), flush=True)
o = {k: np.array(v) for k, v in out.items()}
print("Y_SIM scenes", len(o["scene"]), "| v0 %.2f..%.2f, median |lateral speed| %.3f, |yr| max %.2f | commands" % (o["v0"].min(), o["v0"].max(), np.median(np.abs(o["vy"])), np.abs(o["yr"]).max()), np.bincount(o["cmd"], minlength=4).tolist(), "| off the recorded path, m: quartiles", np.round(np.percentile(o["off_path_m"], [25, 50, 75, 100]), 2).tolist())
np.savez(W + "a.npz", **o); print("ZZY_INA done")
