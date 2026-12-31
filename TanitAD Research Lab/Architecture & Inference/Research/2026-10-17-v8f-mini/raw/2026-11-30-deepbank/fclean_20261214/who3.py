import json,sys
D="C:/Users/Admin/.claude/projects/E--Projects-TanitAD/"
S=["4a3d05c7-0ead-4eba-a77c-659814aeb9bf","bfe78918-15e8-439b-8566-593ca3297bd8","d1b9de00-7d76-4030-8bc5-507afd36195b","e07efd49-d158-4484-85f3-d8888196bc46","c216c849-5fe7-4d43-a3be-32429241f811","a085b71c-4fb3-409b-ae6b-65f605ed575e"]
P=["ship_fa43d9c5ce","ship_9cc6ace6ad","ship_35be81285e","work/ship_","compose_fix","c_moved_20261103"]
PB=[p.encode() for p in P]
for s in S:
    seen={p:0 for p in P}
    with open(D+s+".jsonl","rb") as f:
        for ln in f:
            if b'"tool_use"' not in ln or not any(p in ln for p in PB): continue
            try: j=json.loads(ln)
            except ValueError: continue
            if str(j.get("sessionId"))[:8]!=s[:8]: continue
            c=(j.get("message") or {}).get("content")
            if not isinstance(c,list): continue
            for b in c:
                if not isinstance(b,dict) or b.get("type")!="tool_use": continue
                t=json.dumps(b.get("input"))
                for p in P:
                    if p in t and seen[p]<2:
                        seen[p]+=1; i=t.find(p)
                        print(s[:8],j.get("timestamp"),p,"|",t[max(0,i-200):i+150].replace("\\n"," ; "))
