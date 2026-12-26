import json
P="C:/Users/Admin/.claude/projects/E--Projects-TanitAD/bfe78918-15e8-439b-8566-593ca3297bd8.jsonl"
n=0
with open(P,"rb") as f:
    for ln in f:
        if b"2026-11-05T2" not in ln: continue
        if b"pack-objects" not in ln and b"b_0" not in ln and b"prune-packed" not in ln: continue
        if b'"tool_use"' not in ln: continue
        j=json.loads(ln)
        for b in (j.get("message") or {}).get("content") or []:
            if isinstance(b,dict) and b.get("type")=="tool_use":
                t=json.dumps(b["input"])
                if "pack" in t:
                    print(j["timestamp"], t[:1800]); print(); n+=1
print(n)
