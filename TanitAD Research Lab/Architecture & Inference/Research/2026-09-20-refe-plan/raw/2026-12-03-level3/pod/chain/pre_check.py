#!/usr/bin/env python3
"""PRE (pod): the label table sha and the pod index, row for row.  usage: pre_check.py <labels7760.npz> <expected-sha256> <index_l3_pod.csv> <index_l2_pod.csv (agent index)> <index_l2.csv (dev-box copy)>
Asserts: table sha; table is the compact table (7760 tokens) whose `token` order == the index's; the pod index `frames` == the agent index `frames` row for row AND every frame file exists;
token/log/split/fold/oos columns == index_l2.csv's row for row; file/sha256 columns point at the table.  Exit 0 = PASS, 3 = FAIL (every failure printed)."""
import csv, hashlib, os, sys
import numpy as np
tab, want, ipod, iagent, iorig = sys.argv[1:6]
fails = []
h = hashlib.sha256()
with open(tab, "rb") as fh:
    for ch in iter(lambda: fh.read(1 << 22), b""):
        h.update(ch)
got = h.hexdigest()
if got != want:
    fails.append(f"table sha256 {got} != {want}")
rd = lambda p: list(csv.DictReader(open(p, newline="", encoding="utf-8")))
P, A, O = rd(ipod), rd(iagent), rd(iorig)
print("rows", len(P), len(A), len(O))
if not (len(P) == len(A) == len(O) == 7760):
    fails.append(f"row counts {len(P)}/{len(A)}/{len(O)} != 7760")
else:
    badf = [i for i in range(len(P)) if P[i]["frames"] != A[i]["frames"]]
    if badf:
        fails.append(f"frames differ from the agent index in {len(badf)} rows (first {badf[:3]})")
    for c in ("token", "log", "split", "fold", "oos"):
        bad = [i for i in range(len(P)) if P[i][c] != O[i][c]]
        if bad:
            fails.append(f"column {c} differs from index_l2.csv in {len(bad)} rows (first {bad[:3]})")
    badt = [i for i in range(len(P)) if P[i]["file"] != tab or P[i]["sha256"] != got]
    if badt:
        fails.append(f"file/sha256 columns do not point at the table in {len(badt)} rows")
    z = np.load(tab, allow_pickle=False)
    toks = [str(t) for t in z["token"]]
    if toks != [r["token"] for r in P]:
        fails.append("the table's token order != the index token order")
    nf = 0; miss = []
    for r in P:
        for f in r["frames"].split("|"):
            nf += 1
            if not os.path.isfile(f):
                miss.append(f)
    print("frame files", nf, "missing", len(miss))
    if miss:
        fails.append(f"{len(miss)} frame files missing (first {miss[:2]})")
print("PRE", "PASS" if not fails else "FAIL")
for f in fails:
    print("FAIL:", f)
sys.exit(0 if not fails else 3)
