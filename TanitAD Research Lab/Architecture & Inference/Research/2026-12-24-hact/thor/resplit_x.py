"""resplit_x.py SLOTS: spreads what is left of X evenly over SLOTS processes (after YIELD_X, with no process running). A finished scene stays in its slot; the lists and the record of every slot are written anew."""
import glob, json, os, subprocess, sys
import numpy as np
W, n = "/home/nvidia/hact/work2/", int(sys.argv[1])
assert not subprocess.run(["pgrep", "-f", "scripts/[h]act_fan.py --probe"], capture_output=True).stdout, "processes are running"
want = json.load(open(W + "tokens_x.json"))["tokens"]; slots = sorted(glob.glob(W + "tokens_x.[0-9]*.json")); done, meta = {}, {}
for p in slots:
    i = int(p.split(".")[-2]); done[i] = []
    for q in sorted(glob.glob(W + f"fan_sh/x.{i}/part_*.npz")): done[i] += [str(t) for t in np.load(q)["token"]]
    m = W + f"fan_sh/x.{i}/meta_R8_LEGAL.json"; meta[i] = json.load(open(m)) if os.path.exists(m) else None
fin = {t for v in done.values() for t in v}; assert len(fin) == sum(map(len, done.values())), "a scene twice"
rest = [t for t in want if t not in fin]; k = max(n, max(done) + 1 if done else 0); part = {i: rest[i::n] if i < n else [] for i in range(k)}
for i in range(k):
    l = done.get(i, []) + part[i]; json.dump({"tokens": l}, open(W + f"tokens_x.{i}.json", "w"))
    if meta.get(i): meta[i]["n_tokens"] = len(l); assert not meta[i]["no_metric_cache"]; json.dump(meta[i], open(W + f"fan_sh/x.{i}/meta_R8_LEGAL.json", "w"), indent=1)
    print(i, "done", len(done.get(i, [])), "to do", len(part[i]))
al = [t for i in range(k) for t in json.load(open(W + f"tokens_x.{i}.json"))["tokens"]]; assert sorted(al) == sorted(want); print("ZZRESPLIT", len(want), "scenes, done", len(fin))
