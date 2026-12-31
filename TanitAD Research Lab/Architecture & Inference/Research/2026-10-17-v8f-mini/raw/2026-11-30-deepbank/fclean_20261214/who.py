"""Read-only: which session issued the commands that created the set-aside folders (first tool_use per transcript)."""
import json
import sys

D = "C:/Users/Admin/.claude/projects/E--Projects-TanitAD/"
S = ["4a3d05c7-0ead-4eba-a77c-659814aeb9bf", "bfe78918-15e8-439b-8566-593ca3297bd8",
     "d1b9de00-7d76-4030-8bc5-507afd36195b", "e07efd49-d158-4484-85f3-d8888196bc46",
     "c216c849-5fe7-4d43-a3be-32429241f811", "32aa99af-8277-4d82-acbe-4ffdf34dacb0"]
P = [b"aside_from_E", b"aside_from_C", b"aside_mm_20261105"]
for s in S:
    seen = {p: 0 for p in P}
    with open(D + s + ".jsonl", "rb") as f:
        for ln in f:
            hit = [p for p in P if p in ln]
            if not hit or b'"tool_use"' not in ln:
                continue
            try:
                j = json.loads(ln)
            except ValueError:
                continue
            c = (j.get("message") or {}).get("content")
            if not isinstance(c, list):
                continue
            for b in c:
                if not isinstance(b, dict) or b.get("type") != "tool_use":
                    continue
                t = json.dumps(b.get("input"))
                for p in hit:
                    q = p.decode()
                    if q in t and seen[p] < 3:
                        seen[p] += 1
                        i = t.find(q)
                        print(s[:8], j.get("timestamp"), str(j.get("sessionId"))[:8], "side" if j.get("isSidechain") else "main",
                              q, "|", t[max(0, i - 260):i + 160].replace("\\n", " ; "))
sys.stdout.flush()
