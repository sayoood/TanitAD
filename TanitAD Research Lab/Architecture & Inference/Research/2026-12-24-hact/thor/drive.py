"""drive.py PACK OUT PROCS MC_DIR [PICKS.npy | LIMIT] : where NAVSIM's own car really goes when it is handed each plan (its PDMSimulator, unchanged: tracker and bicycle model), at 0.5 .. 4 s in the car's frame at t0: x, y, heading, speed; and the start state it uses. No road user, map or label is read. navsim-cpu python."""
import sys, os, glob, time, numpy as np, multiprocessing as mp
PACK, OUT, NP, MC = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; LIM = sys.argv[5] if len(sys.argv) > 5 else ""
TL = "/home/nvidia/r8ns/nt/launch_tree_r10rl_b941030da7dc/stack"
def init():
    sys.path[:0] = ["/home/nvidia/r8ns/nt/r10_code", TL]
    from tanitad.refs import refcv10_labeller as L
    L._pdm_init("/home/nvidia/r8ns/nt/r10_code"); import navsim_pdm_targets as T; globals().update(L=L, T=T, S=T._setup())
def job(a):
    i, path, fan = a
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array
    ego = L.load_parts(path)[1]; plans8 = np.stack([L._W["conv"](np.asarray(k, np.float64)) for k in fan]).astype(np.float32)
    st = np.stack([get_trajectory_as_array(transform_trajectory(Trajectory(p, S["samp8"]), ego), S["samp"], ego.time_point) for p in plans8]); sim = S["sim"].simulate_proposals(st, ego)
    e = np.array([ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading]); c, s = np.cos(e[2]), np.sin(e[2]); d = sim[:, 5::5, :2] - e[:2]
    r = np.concatenate([(c * d[..., 0] + s * d[..., 1])[..., None], (-s * d[..., 0] + c * d[..., 1])[..., None], ((sim[:, 5::5, 2] - e[2] + np.pi) % (2 * np.pi) - np.pi)[..., None], sim[:, 5::5, 3:4]], -1)
    return i, r.astype(np.float32), sim[0, 0].astype(np.float64), plans8[..., 2]
if __name__ == "__main__":
    z = np.load(PACK); tok, fan = z["token"], z["fan"]; idx = {os.path.basename(os.path.dirname(p)): p for p in glob.iglob(MC + "/*/*/*/metric_cache.pkl")}
    I = np.arange(len(tok)) if not LIM else np.load(LIM) if LIM.endswith(".npy") else np.arange(int(LIM)); R = np.zeros((len(I), *fan.shape[1:3], 4), np.float32); A = np.zeros((len(I), 11)); Y = np.zeros((len(I), *fan.shape[1:3]), np.float32); at = {int(k): j for j, k in enumerate(I)}; t0 = time.time()
    with mp.Pool(NP, init) as p:
        for n, (i, r, s0, y) in enumerate(p.imap_unordered(job, ((int(i), idx[str(tok[i])], fan[i]) for i in I), chunksize=4), 1):
            R[at[i]], A[at[i]], Y[at[i]] = r, s0, y
            if n % 500 == 0: print(n, "of", len(I), f"{(time.time() - t0) / n:.3f} s per scene", flush=True)
    np.savez(OUT + ".tmp.npz", token=tok[I], row=I, drive=R, start=A, yaw=Y); os.replace(OUT + ".tmp.npz", OUT); print("ZZDRIVE_DONE", len(I), f"{time.time() - t0:.0f} s")
