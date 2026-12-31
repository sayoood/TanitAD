import json
R = "/home/nvidia/r8ns/nt/runs/nt-r10bev-s0/metrics.jsonl"; d = []
for l in open(R, encoding="utf-8", errors="replace"):
    try: r = json.loads(l)
    except ValueError: continue
    if "dcb_share_read" in r: d.append((r["step"], round(r["dcb_share_read"], 4), r.get("dcb_w_eff"), r.get("dcb_clamped")))
print(d); v = [x[1] for x in d[2:]]; print("mean after 2:", round(sum(v) / len(v), 4), "n", len(v))
