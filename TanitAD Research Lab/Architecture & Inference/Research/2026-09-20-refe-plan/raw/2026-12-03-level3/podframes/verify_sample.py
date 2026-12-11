#!/usr/bin/env python3
"""Dev-box check: sha256 of a random sample of the local F: frames vs the pod's frames_sha256.tsv.
  verify_sample.py <frames_sha256.tsv> [--n 300] [--seed 20261203] [--all]
Rel path <log>/<CAM>/<name>.jpg maps to F:/safehead_cache/frames/<rel> (parent) or F:/vdactrk_frames/<rel) (x150), per index_l2.csv."""
import argparse, csv, hashlib, json, os, random, sys

IDX = "E:/Projects/TanitAD-artifacts/level2/build/index_l2/index_l2.csv"
ap = argparse.ArgumentParser()
ap.add_argument("tsv")
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--seed", type=int, default=20261203)
ap.add_argument("--all", action="store_true")
ap.add_argument("--out", default="E:/Projects/TanitAD-artifacts/level3/podframes/VERIFY_SAMPLE.json")
a = ap.parse_args()
pod = {}
for ln in open(a.tsv):
    r, sz, h = ln.rstrip("\n").split("\t")
    pod[r] = (int(sz), h)
local = {}                                   # rel -> local windows path (as listed in the index)
for r in csv.DictReader(open(IDX, newline="")):
    for x in r["frames"].split("|"):
        k = "/safehead_cache/frames/" if "/safehead_cache/frames/" in x else "/vdactrk_frames/"
        local[x.split(k, 1)[1]] = x
rels = sorted(local)
assert set(rels) == set(pod), f"rel sets differ: local-only {len(set(rels)-set(pod))}, pod-only {len(set(pod)-set(rels))}"
sample = rels if a.all else random.Random(a.seed).sample(rels, a.n)
match = mism = miss = 0
bad = []
for r in sample:
    p = local[r]
    if not os.path.exists(p):
        miss += 1; bad.append((r, "local-missing")); continue
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    sz = os.path.getsize(p)
    if h == pod[r][1] and sz == pod[r][0]:
        match += 1
    else:
        mism += 1; bad.append((r, "mismatch"))
res = {"pod_files": len(pod), "index_unique_files": len(rels), "sampled": len(sample), "seed": a.seed, "all": a.all,
       "match": match, "mismatch": mism, "local_missing": miss, "bad": bad[:20]}
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res))
sys.exit(0 if mism == 0 and miss == 0 else 1)
