"""Which true second does every imagined map fit? Belief (freed from the threefold weight of training: p = q / (3 - 2 q)) inside the camera's 120 degrees, against where vehicles and people really were 0 .. 6 s later, in the frame of the
present car. Labels as in training. Average precision over cells; all road users, and the cells that change (taken now or then, not both)."""
import numpy as np, torch, vid as V, sys
sys.path[:0] = ["/home/nvidia/hact/tree_96356c468156/stack"]
from tanitad.models.hact2 import occupancy
xy = torch.tensor(V.CELLS, dtype=torch.float32); fan = (xy[..., 1].abs() < 1.8 * xy[..., 0]).numpy(); T = (0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
def ap(p, y):
    o = np.argsort(-p, kind="stable"); y = y[o]; c = np.cumsum(y); return float((c / np.arange(1, len(y) + 1))[y > 0].mean()) if y.sum() else np.nan
P, Y = {k: [] for k in [("now", 0)] + [("O", s) for s in range(4)] + [("T", s) for s in range(6)]}, []
for ci, c in enumerate(V.C):
    for k, m in enumerate(c["m"]):
        F, i = c["frames"], m["frame"]
        if i + 12 >= len(F): continue
        pose = F[i]["ego"]; tr = sorted({t for q in range(13) for t in F[i + q]["track"]}); ix = {t: n for n, t in enumerate(tr)}; box, ok, kind = np.zeros((len(tr), 11, 5), np.float32), np.zeros((len(tr), 11), bool), np.zeros(len(tr), int)
        for h, t in enumerate(T):
            f = F[i + int(t * 2)]
            for b, n, tk in zip(f["box"], f["name"], f["track"]): a = ix[tk]; box[a, h, :2] = V.into(pose, b[:2]); box[a, h, 2:] = b[2] - pose[2], b[3], b[4]; ok[a, h] = True; kind[a] = 0 if n == "vehicle" else 1 if n in ("pedestrian", "bicycle") else 2
        y = occupancy(torch.tensor(box)[None], torch.tensor(ok)[None], torch.tensor(kind)[None], xy)[0, :, :2].any(1).numpy()[:, fan] if len(tr) else np.zeros((11, fan.sum()), bool); Y.append(y)
        f = lambda q: (lambda r: r / (3 - 2 * r))(q[:2].astype(np.float32)).max(0)[fan]
        P["now", 0].append(f(m["occ_now"])); [P["O", s].append(f(m["occ_O"][s])) for s in range(4)]; [P["T", s].append(f(m["occ_T"][s])) for s in range(6)]
Y = np.stack(Y); print("moments", len(Y), "| cells in view", int(fan.sum()), "of", fan.size); print("average precision of each map against the true places after ... s"); print("map      " + "".join("%6.1f" % t for t in T) + "   best | cells that change: own time, the present map instead")
for (lv, s), p in P.items():
    p = np.stack(p); t = 0 if lv == "now" else (s + 1) * (.5 if lv == "O" else 1); r = [ap(p.ravel(), Y[:, h].ravel()) for h in range(11)]; h = T.index(t); ch = Y[:, h] != Y[:, 0]
    print("%-3s%4.1f s " % (lv, t) + "".join("%6.3f" % q for q in r) + "  %4.1f" % T[int(np.nanargmax(r))] + ("  | %.3f  %.3f (n %d)" % (ap(p[ch], Y[:, h][ch]), ap(np.stack(P["now", 0])[ch], Y[:, h][ch]), ch.sum()) if t else ""), flush=True)
q = np.stack(P["now", 0]).ravel(); print("is the freed belief honest? said -> true share:", [(round(float(q[w].mean()), 2), round(float(Y[:, 0].ravel()[w].mean()), 2)) for a, b in zip((0, .05, .1, .2, .35, .5, .7), (.05, .1, .2, .35, .5, .7, 1.01)) for w in [(q >= a) & (q < b)]])
for s in (3, 5): q = np.stack(P["T", s]).ravel(); h = T.index(s + 1); print("  after %d s:" % (s + 1), [(round(float(q[w].mean()), 2), round(float(Y[:, h].ravel()[w].mean()), 2)) for a, b in zip((0, .05, .1, .2, .35, .5, .7), (.05, .1, .2, .35, .5, .7, 1.01)) for w in [(q >= a) & (q < b)] if w.any()])
