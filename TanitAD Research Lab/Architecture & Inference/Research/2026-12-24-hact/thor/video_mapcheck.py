import numpy as np, vid as V
G = {"road users": (slice(0, 2), ("vehicle", "pedestrian", "bicycle")), "vehicles": (slice(0, 1), ("vehicle",)), "people, bicycles": (slice(1, 2), ("pedestrian", "bicycle")), "other things": (slice(2, 3), None)}
tab = {}
for nm, (s, names) in G.items():
    for th in (.25, .5):
        tot = hit = rt = rec = 0
        for c in V.C:
            for m in c["m"]:
                F = c["frames"][m["frame"]]; pose = F["ego"]; f = m["occ_now"][s].astype(float); f = (f / (3 - 2 * f)).max(0) * V.VIEW; P = V.place(pose, V.CELLS.reshape(-1, 2)); near = np.zeros(len(P), bool)
                for b, n in zip(F["box"], F["name"]):
                    if (n in names) if names else n not in ("vehicle", "pedestrian", "bicycle"):
                        q = V.into(b[:3], P); near |= (abs(q[:, 0]) < b[3] / 2 + 1.5) & (abs(q[:, 1]) < b[4] / 2 + 1.5); e = V.into(pose, b[:2])
                        if 3 < e[0] < 50 and abs(e[1]) < min(18, 1.8 * e[0]): rt += 1; rec += V.sample(f, e[None])[0] > th
                z = f.ravel() > th; tot += z.sum(); hit += (z & near).sum()
        print("%-17s over %.0f %%: places %5d right within 1.5 m %3.0f %% | true ones marked %3.0f %% of %d" % (nm, 100 * th, tot, 100 * hit / max(tot, 1), 100 * rec / max(rt, 1), rt))
print({n for c in V.C for F in c["frames"][::5] for n in F["name"]})
