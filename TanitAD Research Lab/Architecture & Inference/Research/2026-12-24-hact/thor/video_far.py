"""How far do the training recordings go on after a scene's present moment? Strategic labels of 6 to 30 s need that. Every 12th recording."""
import glob, os, pickle, numpy as np
D = os.environ["NTR"] + "/navsim_logs/trainval"; T = set(np.load("/home/nvidia/hact/work2/pack2_train.npz")["token"].astype(str)); F = sorted(glob.glob(D + "/*.pkl"))[::12]; R, turn = [], []; keys = None
for f in F:
    q = pickle.load(open(f, "rb")); keys = keys or sorted(q[0]); t = np.array([x["timestamp"] for x in q]) / 1e6; p = np.array([np.asarray(x["ego2global_translation"])[:2] for x in q]); gap = np.flatnonzero(np.diff(t) > .8); s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    for i, x in enumerate(q):
        if x["token"] in T: e = gap[gap >= i]; j = e[0] if len(e) else len(q) - 1; R.append((t[j] - t[i], s[min(i + 60, j)] - s[i]))
R = np.array(R); print("recordings read", len(F), "training scenes in them", len(R)); print({h: "%.0f %%" % (100 * (R[:, 0] >= h).mean()) for h in (6, 8, 10, 15, 20, 30)}, "median metres driven in the next 30 s %.0f" % np.median(R[R[:, 0] >= 30, 1])); print(keys)
