"""Splits of the second HAct version. D = the 26 recordings that neither train, R2 nor R1 touches: only for choosing between designs, never trained on. X = every other scene left: more training scenes."""
import collections, json, os, sys
sys.path[:0] = [open("/home/nvidia/hact/TREE_NT").read().strip() + "/stack/scripts"]
import hact_data as D
W = "/home/nvidia/hact/work2/"; os.makedirs(W + "fan_sh", exist_ok=True); os.makedirs(W + "log", exist_ok=True); os.makedirs(W + "ex", exist_ok=True)
ix = D.token_index(); S = json.load(open("/home/nvidia/hact/work/SPLIT.json"))["logs"]; dr = lambda l: "_".join(l.split("_")[:2])
used = {dr(l) for k in ("train", "r2", "r1") for l in S[k]}; old = {l for k in ("train", "r2", "r1") for l in S[k]}; r1 = {dr(l) for l in S["r1"]}
d = sorted(t for t, r in ix.items() if dr(r["log"]) not in used); x = sorted(t for t, r in ix.items() if dr(r["log"]) in used and r["log"] not in old and dr(r["log"]) not in r1)
have = lambda q: [t for t in q if os.path.exists(D.v2ep(t))]; out = {"d": have(d), "x": have(x)}
lg = lambda q: {ix[t]["log"] for t in q}; nt = {l for l in os.listdir("/home/nvidia/r8ns/navtest/nsdata/openscene/navsim_logs/test")}
assert not {dr(l) for l in lg(d)} & {dr(l) for l in lg(x)} and not lg(x) & (set(S["r2"]) | set(S["r1"])) and not {l.replace(".pkl", "") for l in nt} & (lg(d) | lg(x))
for k, q in out.items():
    json.dump({"tokens": q}, open(W + f"tokens_{k}.json", "w"))
    for i in range(3): json.dump({"tokens": q[i::3]}, open(W + f"tokens_{k}.{i}.json", "w"))
json.dump({"d": {"scenes": len(out["d"]), "logs": len(lg(d)), "recordings": len({dr(l) for l in lg(d)}), "no_picture": len(d) - len(out["d"])}, "x": {"scenes": len(out["x"]), "logs": len(lg(x)), "no_picture": len(x) - len(out["x"])},
           "logs": {"d": sorted(lg(d)), "x": sorted(lg(x))}}, open(W + "SPLIT2.json", "w"), indent=1); print({k: v for k, v in json.load(open(W + "SPLIT2.json")).items() if k != "logs"})
