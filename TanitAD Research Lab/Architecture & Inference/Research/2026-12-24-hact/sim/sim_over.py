"""Which real drives the simulated scenes come from: counts against our own sets, by drive (log) and by scene. sim_over.py NAMES.txt"""
import collections, json, sys
import numpy as np
W = "/home/nvidia/hact/work2/"; S = {}
for s in ("train", "x", "d", "r1s0", "r2"):
    z = np.load(W + f"pack2_{s}.npz", allow_pickle=False); S[s] = (set(map(str, z["token"].tolist())), set(map(str, z["log"].tolist())))
names = [l.split("/")[-1].strip()[:-4] for l in open(sys.argv[1]) if l.strip().endswith(".pkl")]; R = []
for n in names:
    log, tok, k = n.rsplit("-", 2); R.append((log, tok, k))
print("scenes", len(R), "real scenes", len({t for _, t, _ in R}), "logs", len({l for l, _, _ in R}), "suffix", collections.Counter(k for *_, k in R).most_common(4))
sl = {l for l, _, _ in R}; print("our log names look like", sorted(S["d"][1])[:2], "theirs", sorted(sl)[:2])
drive = lambda l: "_".join(l.split("_")[:2])
for s, (t, l) in S.items(): dl = {drive(x) for x in l}; print(s, "scenes", len(t), "logs", len(l), "| simulated from its scenes", sum(b in t for _, b, _ in R), "from its logs", sum(a in l for a, _, _ in R), "from its drives", sum(drive(a) in dl for a, _, _ in R))
held = set().union(*({drive(x) for x in S[s][1]} for s in ("d", "r1s0"))); keep = [r for r in R if drive(r[0]) not in held]; known = S["train"][0] | S["x"][0]
print("usable (no held-out drive)", len(keep), "of which their real scene is in our training sets", sum(b in known for _, b, _ in keep))
