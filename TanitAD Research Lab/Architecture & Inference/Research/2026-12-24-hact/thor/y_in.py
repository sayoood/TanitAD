"""training python. a.npz + cameras -> in.npz (all inputs), in_part{k}.npz (the form hact2_train.Scenes reads), swap_part{k}.npz (mark 3: another scene's picture)."""
import hashlib, json, shutil
import numpy as np, pandas as pd
from y_com import *
o = dict(np.load(W + "a.npz")); N = len(o["scene"])
rep = json.load(open(BANK + "BUILD_REPORT.json")); tab = pd.read_parquet(BANK + "frames_provenance.parquet").set_index("scene_token")
assert np.array_equal(tab.loc[o["scene"], "log_name"].values.astype(str), o["log"])
rk = tab.loc[o["scene"], "rig_key"].values.astype(str)
rig = np.array([[*np.ravel(rep["rigs"][k]["virtual_R_cam_to_lidar"]), *rep["rigs"][k]["f0_sensor2lidar_translation"]] for k in rk], np.float32)
seam = np.load(SEAM0); st = set(seam["token"].tolist()); assert all(t in st for t in o["token"]) and len(set(o["token"])) == N
m = np.column_stack([o["v0"] / 0.5, o["a0"] / 0.3, o["yr"] / 0.02]); log, cmd = o["log"], o["cmd"]
el = np.array([REH or bool(((cmd == cmd[i]) & (log != log[i])).any()) for i in range(N)]); g = np.random.default_rng(24); I = np.sort(g.choice(np.flatnonzero(el), min(NSWAP, int(el.sum())), replace=False)); J = []     # the 1,000 are drawn from the scenes that have a twin at all
print("Y_SWAP eligible", int(el.sum()), "of", N, "; without a twin candidate, by command:", np.bincount(cmd[~el], minlength=4).tolist())
for i in I:
    c = np.flatnonzero((cmd == cmd[i]) & (log != log[i]))
    if not len(c):
        assert REH, "no scene of another recording with this command"; c = np.flatnonzero(log != log[i])
    J.append(c[np.abs(m[c] - m[i]).max(1).argmin()])
J = np.array(J); gap = np.abs(m[J] - m[I]) * [0.5, 0.3, 0.02]
print("Y_SWAP", len(I), "scenes; twin differs by (median) v0 %.3f, a0 %.3f, yr %.4f; same command %.3f, same recording %d" % (*np.median(gap, 0), (cmd[I] == cmd[J]).mean(), (log[I] == log[J]).sum()))
np.savez(W + "in.npz", rig=rig, swap_i=I, swap_j=J, **o)


def pack(path, rows, frame):
    n = len(rows); z = lambda *s, t=np.float32: np.zeros((n, *s), t); fr = np.full((n, 6), -1, np.int64); fr[:, 1] = frame
    keys = o["scene"][rows]
    np.savez(path, token=o["token"][rows], log=o["log"][rows], fan=z(1, 8, 2), key=z(1, t=np.float64), terms=z(1, 5), log_xy=z(16, 2), log_ok=z(16, t=bool), v0=o["v0"][rows].astype(np.float32), a0=o["a0"][rows].astype(np.float32), yr=o["yr"][rows].astype(np.float32),
             cmd=o["cmd"][rows].astype(np.int8), box=z(1, 1, 5, t=np.float16), box_t=z(11, t=bool), box_ok=z(1, 1, t=bool), kind=z(1, t=np.int8), pose=z(6, 3), off_cmd=z(1, t=np.uint8), ddc=z(1), t_fail=np.full((n, 1, 4), 255, np.uint8), prog=z(1), ref=z(), frames=fr, frames_sha=SHA[k])


part = [np.arange(N)[k::NPART] for k in range(NPART)]; SHA = {}
for k in range(NPART):
    SHA[k] = hashlib.sha256(json.dumps(o["scene"][part[k]].tolist()).encode()).hexdigest(); d = W + f"cells{k}/"; os.makedirs(d, exist_ok=True)
    np.save(d + "rig.npy", rig[part[k]]); shutil.copyfile(WN + "p2_Tf0/basis.npz", d + "basis.npz")
    pack(W + f"in_part{k}.npz", part[k], np.arange(len(part[k])))
    w = J % NPART == k; pack(W + f"swap_part{k}.npz", I[w], J[w] // NPART)
    assert np.array_equal(part[k][J[w] // NPART], J[w])
print("ZZY_IN done", N)
