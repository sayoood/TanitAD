"""check_bs4_arms.py (MM) -- after training: log completeness, along_sup in every line, built levers, checkpoint sha256."""
import glob, hashlib, json, math, os
for k in (0, 1):
    d = f"C:/Users/Admin/lever3/runs/BS4_s{k}/train"
    rows = [json.loads(x) for x in open(d + "/train_log.jsonl", encoding="utf-8") if x.strip()]
    su = json.load(open(d + "/summary.json", encoding="utf-8"))
    tr = [r for r in rows if "along_sup" in r]
    v = [r["along_sup"] for r in tr]
    def mean(x): return sum(x) / len(x)
    print(f"BS4_s{k}: lines {len(rows)}, with along_sup {len(tr)}, finite {all(math.isfinite(x) for x in v)}, n>0 on {sum(r.get('along_sup_n', 0) > 0 for r in tr)}, last step {rows[-1].get('step')}")
    print("   term mean of first 15 / last 15 lines: %.3f / %.3f" % (mean(v[:15]), mean(v[-15:])))
    print("   built levers.along_sup", (su.get("levers") or {}).get("along_sup"), "| steps", su.get("steps"), "| keys of a line", sorted(rows[-1])[:30])
    for p in sorted(glob.glob(d + "/*.pt")):
        print("   ", os.path.basename(p), os.path.getsize(p), hashlib.sha256(open(p, "rb").read()).hexdigest())
