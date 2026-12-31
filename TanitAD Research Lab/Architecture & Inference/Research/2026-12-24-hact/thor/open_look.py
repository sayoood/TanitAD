import glob, json, os, sys
import numpy as np
sys.path.insert(0, "/home/nvidia/hact/sim"); import sim_logs as L
W2 = L.W2; a = np.concatenate([np.load(f) for f in sorted(glob.glob("/home/nvidia/hact/open/scan*.npy"))]); H = L.held(); dr = np.array([L.drive(x) for x in a["log"]])
j = json.load(open("/home/nvidia/r8ns/navtest/frame_bank/index.json"))["shards"]; w = {}; [w.setdefault(x, []).append(s) for s, d in j.items() for x in d["logs_in_shard"]]; print("test recordings", len(w), "in more than one archive", sum(len(v) > 1 for v in w.values())); nt = {L.drive(x) for x in w}
P = {s: set(np.load(W2 + f"pack2_{s}.npz")["token"].astype(str).tolist()) for s in ("train", "x", "r2", "tr4k") if os.path.exists(W2 + f"pack2_{s}.npz")}; print({k: len(v) for k, v in P.items()}); used = P["train"] | P["x"]; nav = {l.split("/")[-2] for f in glob.glob(os.environ["MC"] + "/metadata/*.csv") for l in open(f).read().split("\n")[1:] if l.strip()}
hd = np.isin(dr, sorted(H)); us = np.isin(a["token"], sorted(used)); isn = np.isin(a["token"], sorted(nav)); r2 = np.isin(a["token"], sorted(P.get("r2", set()))); print("whole", len(a), "held-back drives", hd.sum(), "trained", us.sum(), "no route", (~a["route"]).sum(), "| drives also in the test set:", len(set(dr) & nt), "moments there", np.isin(dr, sorted(nt)).sum(), "of them trained on", (us & np.isin(dr, sorted(nt))).sum())
print("trained on: share by city & kind"); f = a["route"] & ~hd & ~us & ~r2; std = (a["v"] < .5) & (a["go"] < 2)
for c in sorted(set(a["city"])):
    m = a["city"] == c
    for n, g in (("trained", us & m), ("free", f & m)): d = a[g]; s = std[g]; print("  %-26s %-8s %6d | logs %3d | standing on %.2f | moving, within 1 m of keeping on %.2f, 1-3 m %.2f, 3-8 m %.2f, over 8 m %.2f | turn over 15 deg %.2f | in the official list %d" % (c, n, g.sum(), len(set(d["log"])), s.mean(), (~s & (d["dev"] < 1)).mean(), (~s & (d["dev"] >= 1) & (d["dev"] < 3)).mean(), (~s & (d["dev"] >= 3) & (d["dev"] < 8)).mean(), (~s & (d["dev"] >= 8)).mean(), (np.abs(d["turn"]) > .26).mean(), (isn[g]).sum()))
