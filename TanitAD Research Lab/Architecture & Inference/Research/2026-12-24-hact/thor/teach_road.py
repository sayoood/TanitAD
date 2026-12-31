"""road.py: exploratory, stored picks of Bf0 on D. The truth about the road brings one point: in which scenes, and is the place where a plan leaves the road in the picture?"""
import sys
import numpy as np, torch
H = "/home/nvidia/hact"; T0 = f"{H}/tree_96356c468156/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
from tanitad.models import hact as H1, hact2 as M
torch.set_num_threads(4); z = np.load(f"{H}/work2/pack2_d.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; log = P["log"].astype(str); n = len(log); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0); t = P["terms"].astype(np.float64)
u = np.load(f"{H}/work2/infer/Bf0_d.npz")["sub"].astype(np.float64); tf = z["t_fail"][..., 0]; i = np.arange(n)
def rule(u): dac, nc, ttc, ddc, e = np.moveaxis(u, -1, 0); return np.where(fin, nc * dac * (5 * ttc + 5 * e + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - ddc) + .05 * k0, -1e9)
a = rule(u).argmax(1); v = u.copy(); v[..., 0] = t[..., 1]; b = rule(v).argmax(1); A, B = R2.values(P, a), R2.values(P, b); g = B["PDMS"] - A["PDMS"]; fail = t[i, a, 1] < 1
c = H1.resample_knots(torch.from_numpy(z["fan"].astype(np.float32))).numpy()[:, :, :8]; bend = np.degrees(np.abs(np.arctan2(*(c[i, a, 7] - c[i, a, 5]).T[::-1]))); far = np.linalg.norm(c[i, a, 7], axis=-1)
print("values of the step a plan leaves the road:", np.unique(tf[fin], return_counts=True)); print("gain %.2f | from scenes whose pick leaves the road %.2f (%.2f %% of scenes) | from scenes whose pick stays on it but was too careful %.2f" % (g.mean(), g[fail].sum() / n, 100 * fail.mean(), g[~fail].sum() / n))
def by(nm, sets): print("  by " + nm + ": " + " | ".join("%s %.2f in %.0f %% (road failures %.1f %%)" % (k, g[w].sum() / n, 100 * w.mean(), 100 * fail[w].mean()) for k, w in sets))
by("bend of the pick after 3-4 s", (("under 10 deg", bend < 10), ("10-40", (bend >= 10) & (bend < 40)), ("over 40", bend >= 40))); by("speed", [("%d-%d m/s" % q, (z["v0"] >= q[0]) & (z["v0"] < q[1])) for q in ((0, 1), (1, 5), (5, 10), (10, 40))]); by("city", [(q, z["city"].astype(str) == q) for q in np.unique(z["city"].astype(str))]); by("command", [(str(q), P["cmd"] == q) for q in np.unique(P["cmd"])])
w = np.sort(log); U, inv = np.unique(log, return_inverse=True); s = np.bincount(inv, g) / n; o = np.argsort(-s); print("  drives: the first 5 of %d hold %.2f of it" % (len(U), s[o[:5]].sum()))
e = tf < 8 if tf.max() > 40 or True else None; q = np.clip(tf.astype(int), 0, 7); at = np.take_along_axis(c, q[..., None, None].repeat(2, -1), 2)[:, :, 0]; left = (t[..., 1] < 1) & fin; seen = (np.abs(at[..., 1]) < 1.8 * at[..., 0]) & (at[..., 0] > 3); dist = np.linalg.norm(at, axis=-1); p = u[..., 0]
for nm, m in (("in the picture", left & seen), ("beside or under the car", left & ~seen)): print("  plans that leave the road %s: %.0f %% of them, believed safe %.3f, %.1f m ahead" % (nm, 100 * m.sum() / left.sum(), p[m].mean(), dist[m].mean()))
for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 30), (30, 60)): m = left & (dist >= lo) & (dist < hi); print("     leaving %d-%d m from here: %.0f %% of them, believed safe %.3f" % (lo, hi, 100 * m.sum() / left.sum(), p[m].mean()))
y = t[..., 1] >= 1; L = -np.where(y, np.log(np.clip(p, 1e-5, 1)), np.log(np.clip(1 - p, 1e-5, 1))); print("  surprise about the road: all %.4f | plans within %s" % (L[fin].mean(), " ".join("%s deg %.4f" % (k, L[w][fin[w]].mean()) for k, w in (("<10", bend < 10), ("10-40", (bend >= 10) & (bend < 40)), (">40", bend >= 40)))))
