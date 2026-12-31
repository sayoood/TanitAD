"""How large is one more camera's picture at the detail HAct 2 uses (1.9 degrees per 16 pixels), how many distinct pictures are needed, and which failed scenes one, two, three more cameras could have seen."""
import glob, io, json, os, sys, tarfile
import numpy as np
from PIL import Image
R = "/home/nvidia/hact/"; T = R + "tree_8d02b48e6efa/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]
import hact_read as R1
f = sorted(glob.glob(R + "open/front/*.tar*"), key=os.path.getsize)[-1]; s = {}
with tarfile.open(f) as t:
    for i, m in enumerate(t):
        if i % 7 or "CAM_F0" in m.name: continue
        try: im = Image.open(io.BytesIO(t.extractfile(m).read())).convert("RGB")
        except Exception: break
        w = 544; im2 = im.resize((w, round(w * im.height / im.width)), Image.LANCZOS)
        for q in (90, 95): b = io.BytesIO(); im2.save(b, "JPEG", quality=q); s.setdefault(q, []).append(b.tell())
        if len(s[90]) >= 60: break
print("side pictures measured", len(s[90]), "from", os.path.basename(f), "size", im.size, "->", im2.size, {q: "%.0f KB" % (np.mean(v) / 1e3) for q, v in s.items()})
P = np.load(R + "work2/pack2_d.npz"); z = np.load(R + "work2/infer/Tf0_d.npz"); k = np.asarray(R1.pick(P["key"], z["res"])); n = np.arange(len(k)); Y = P["terms"][n, k].astype(float); sc = 100 * Y[:, 0] * Y[:, 1] * (5 * Y[:, 4] + 5 * Y[:, 2] + 2 * Y[:, 3]) / 12
TB = np.array([0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6]); TT = np.array([0, .5, 1, 1.5, 2, 3, 4, 5, 6]); box, ok, tf = P["box"].astype(float), P["box_ok"], P["t_fail"][n, k].astype(int); fan = np.concatenate([np.zeros((len(k), 1, 2)), P["fan"][n, k]], 1).astype(float); g = np.zeros(len(k), int)
for i in np.flatnonzero((Y[:, 0] < 1) | (Y[:, 2] < 1)):
    kind = 1 if Y[i, 0] < 1 else 2; t = min(max(tf[i, kind], 1), 40) / 10; c = np.array([np.interp(t, TT, fan[i, :, q]) for q in (0, 1)]); j = np.abs(TB - t).argmin(); a = np.flatnonzero(ok[i, :, j] & ok[i, :, 0])
    if not len(a): g[i] = 5; continue
    q = a[np.linalg.norm(box[i, a, j, :2] - c - [1.4, 0], axis=1).argmin()]; b = box[i, q, 0, :2] - [1.4, 0]; d = abs(np.degrees(np.arctan2(b[1], b[0]))); g[i] = 1 if d <= 60 else 2 if d <= 87 else 3 if d <= 144 else 4
lost = 100 - sc; log = P["log"].astype(str); u = np.unique(log); by = [np.flatnonzero(log == x) for x in u]; G = np.random.default_rng(0); draw = [np.concatenate([by[x] for x in G.integers(0, len(u), len(u))]) for _ in range(1000)]
for name, m in (("seen today (front 120)", g == 1), ("full width of the three front cameras, 60 to 87", g == 2), ("side cameras L1 R1, 87 to 144", g == 3), ("rear camera B0, over 144", g == 4), ("ALL not seen today", (g >= 2) & (g <= 4))): x = lost * m; print(f"{name:50s} {int(m.sum()):4d} scenes, {x.mean():.2f} points of the mean score {np.round(np.percentile([x[r].mean() for r in draw], [2.5, 97.5]), 2).tolist()}")
fr = set()
for q in ("train", "x", "d", "r1s0"):
    a = np.load(R + f"work2/pack2_{q}.npz"); fr |= {(q in ("r1s0",), int(x)) for x in np.unique(a["frames"][:, :2]) if x >= 0}
print("distinct pictures per camera at t0 and 0.5 s before, scenes we have:", len(fr))
