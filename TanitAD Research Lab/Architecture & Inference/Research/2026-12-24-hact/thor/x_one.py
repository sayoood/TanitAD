"""Which scene of X has side data of other plans, and why. Reading only."""
import glob, json, pickle, sys, collections
import numpy as np
H = "/home/nvidia/hact"; W2 = H + "/work2"; T = H + "/tree_30ab37c822fc/stack"
sys.path[:0] = [T, T + "/scripts"]
import hact_data as D
F, lost = D.read_fans(W2, "x")
print("scenes", len(F["token"]), "lost", lost if not hasattr(lost, "__len__") else len(lost), {k: v.shape for k, v in F.items()})
rec = collections.defaultdict(list); n = 0
for f in sorted(glob.glob(W2 + "/ex/x.[0-9]*/*.pkl")):
    with open(f, "rb") as h:
        while True:
            try: r = pickle.load(h)
            except (EOFError, pickle.UnpicklingError): break
            n += 1; rec[r["t_us"]].append((f.split("/ex/")[1], r))
print("records", n, "times", len(rec), "times with several records", sum(len(v) > 1 for v in rec.values()), "keys", sorted(rec[next(iter(rec))][0][1]))
sg = lambda r: (r["nc2"].tobytes(), r["t_dac"].tobytes(), r["t_ttc"].tobytes(), np.asarray(r["prog"]).tobytes(), np.asarray(r["prog_ref"]).tobytes())
dif = [t for t, v in rec.items() if len({sg(r) for _, r in v}) > 1]
print("times whose records differ", len(dif), dif[:10])
tus = {}
for l in open("/home/nvidia/r8ns/nt/launch_tree_r9final/x") if False else []: pass
json.dump([int(t) for t in dif], open("/tmp/x_dif.json", "w"))
for t in dif[:5]:
    v = rec[t]
    for f, r in v: print(t, f, "prog_ref", float(r["prog_ref"]), "nc sum", r["nc2"].sum(), "dac", (r["t_dac"] < 255).sum(), "ttc", (r["t_ttc"] < 255).sum(), "prog", np.round(np.asarray(r["prog"])[:4], 4))
    ds = [np.flatnonzero((v[0][1]["nc2"] != r["nc2"]) | ((v[0][1]["t_dac"] < 255) != (r["t_dac"] < 255)) | ((v[0][1]["t_ttc"] < 255) != (r["t_ttc"] < 255))) for _, r in v[1:]]
    print("  plans whose verdict differs from the first record:", [x.tolist()[:10] for x in ds])
