import sys, numpy as np, types
H = "/home/nvidia/hact/"; sys.path[:0] = [H + "q/tree/stack/scripts", H + "q/tree/stack"]
import hact2_train as TR
from tanitad.models import hact2 as M
fr = np.concatenate([np.load(H + f"work2/pack2_{s}.npz")["frames"] for s in ("train", "x")]); own = np.load(H + "work2/own/train/own_train.npz"); fo = own["frames"] if "frames" in own.files else None
print("pictures there, frame by frame:", (fr >= 0).mean(0).round(3), "own", None if fo is None else (fo >= 0).mean(0).round(3), "times", M.FRAME_T)
c = types.SimpleNamespace(seed=0, future="imagined"); g = np.random.default_rng(0)
def count(w, n, steps=1500):
    R = np.zeros((steps, 3), int); K = np.zeros(steps, int)
    for k in range(steps):
        at = TR.looked_at(w, g.choice(len(w), n, replace=False), c, k); f = at[at[:, 1] > 1, 1]; K[k] = len(f)
        for lv, p in enumerate(M.SEEN_AT): R[k, lv] = np.isin(f, [q[0] for q in p]).sum()
    return R, K
for n, w, b in (("navtrain, 32 a step", fr, 32), ("navtrain, 8 a step", fr, 8), ("our set, 16 a step", fo, 16)):
    if w is None: continue
    R, K = count(w, b); print(n, "| scenes with a later picture", K.mean().round(1), "|", {q: (R[:, i].mean().round(1), "least 1 %:", int(np.quantile(R[:, i], 0.01)), "under 4:", float((R[:, i] < 4).mean().round(3))) for i, q in enumerate("OTS")})
