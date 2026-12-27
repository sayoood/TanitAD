"""Before the card is sealed: how far can a price per metre move the pick of TODAY'S model when its tactical goal is moved? Goal = the driven place after 4 s (the best case of a goal), scores = the adopted run's on R1 (not D)."""
import numpy as np, sys
H = "/home/nvidia/hact/"; sys.path[:0] = [H + "p/tree/stack", H + "p/tree/stack/scripts"]
import hact2_read as R2
f = np.load(H + "p/fake/Jf0_r1s0.npz"); q = np.load(H + "work2/pack2_r1s0.npz"); P = {k: q[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; ok = P["log_ok"][:, 7]; s = f["one_score"].astype(float); xy = P["fan"][:, :, 5]; G = np.where(ok[:, None], P["log_xy"][:, 7], 0); i = np.arange(len(s)); far = lambda v: np.linalg.norm(v, axis=-1)
def leave(g, free=(1, .1)): return np.clip(far(xy - g[:, None]) - free[0] - free[1] * far(g)[:, None], 0, 10)
b = s.argmax(1); base = R2.values(P, b)["PDMS"].mean(); w = ok & (far(G) > 10); print("scenes", w.sum(), "base", round(base, 2))
for p in (0, .01, .02, .04, .08, .16, .32):
    a = (s - 4.5 * p * leave(G)).argmax(1); row = [f"price {p}: cost {R2.values(P, a)['PDMS'].mean() - base:+.2f}"]
    for k in (.7, .85, 1.15):
        c = (s - 4.5 * p * leave(G * k)).argmax(1); dg, dp = (k - 1) * far(G)[w], (far(xy[i, c]) - far(xy[i, a]))[w]; row.append(f"goal x{k}: follows {(dg * dp).sum() / (dg * dg).sum():.2f}, PDMS {R2.values(P, c)['PDMS'].mean() - base:+.2f}")
    print(" | ".join(row))
