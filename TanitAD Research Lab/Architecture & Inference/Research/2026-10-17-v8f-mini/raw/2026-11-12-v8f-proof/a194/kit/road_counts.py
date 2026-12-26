import json, sys, collections
strata = {r["clip_id"]: r for r in json.load(open(sys.argv[1]))}
train = [json.loads(l) for l in open(sys.argv[2]) if l.strip()]
names = json.load(open(sys.argv[3]))
print("train records", len(train), "keys", list(train[0].keys())[:8])
def cid(r):
    for k in ("clip_id", "clip", "id"):
        if k in r: return r[k]
    return None
tc = collections.Counter(); tcn = collections.Counter(); miss = 0
for r in train:
    s = strata.get(cid(r))
    if s is None: miss += 1; continue
    tc[s["road_class"]] += 1; tcn[(s["road_class"], s["daynight_clock"])] += 1
print("train road_class", dict(tc), "missing", miss)
print("train road x daynight", {f"{a}|{b}": v for (a, b), v in sorted(tcn.items())})
ev = names if isinstance(names, list) else list(names.values()) if isinstance(names, dict) else []
if isinstance(names, dict): print("clip_names keys", list(names.keys())[:5])
ec = collections.Counter(); em = 0
for n in ev:
    n2 = n if isinstance(n, str) else n.get("clip_id")
    s = strata.get(n2)
    if s is None: em += 1; continue
    ec[s["road_class"]] += 1
print("eval road_class", dict(ec), "missing", em, "of", len(ev))
