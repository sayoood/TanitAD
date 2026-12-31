import gzip, json, collections, sys, os, glob
NT="/home/nvidia/r8ns/nt/"; W="/home/nvidia/hact/work/"
ix=json.load(gzip.open(NT+"TOKEN_INDEX_A1.json.gz"))["index"]; S=json.load(open(W+"SPLIT.json"))["logs"]
dr=lambda l:"_".join(l.split("_")[:2]); by=collections.Counter(r["log"] for r in ix.values()); print("one row", next(iter(ix.items())))
h=set(json.load(open(NT+"launch_tree/stack/tanitad/configs/refcv8_nt/nt_heldout.json"))["heldout_logs"]); print("heldout logs in index", len(h & set(by)), "of", len(h))
used=set(S["train"])|set(S["r2"]); r1r={dr(l) for l in S["r1"]}; rest=[l for l in by if l not in used and l not in h]
print("logs", len(by), "scenes", len(ix), "rest logs", len(rest), "scenes", sum(by[l] for l in rest)); print("rest in R1 recordings", sum(dr(l) in r1r for l in rest), sum(by[l] for l in rest if dr(l) in r1r))
rec=collections.defaultdict(lambda:[0,0,0,0])
for l in by:
    k=dr(l); rec[k][0]+=by[l]; rec[k][1]+=1; rec[k][2]+=by[l]*(l in set(S["train"])); rec[k][3]+=by[l]*(l in set(S["r2"]))
print("recordings", len(rec)); free=[(k,v) for k,v in rec.items() if v[2]==0 and v[3]==0 and k not in r1r]; print("recordings untouched by train/R2/R1", len(free), sum(v[0] for k,v in free)); print(sorted([(v[0],v[1],k) for k,v in free])[::-1][:60])
print("have image", sum(os.path.exists(f"{NT}v2ep_a1/{t}") or True for t in list(ix)[:1]))
