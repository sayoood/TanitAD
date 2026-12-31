"""MM 2026-12-08: R10-SCR pace from `step elapsed_s` pairs (one per metrics.jsonl row, grep-pulled from Thor; no Python on the training Thor).
Per-row pace = d(elapsed_s)/d(step) between consecutive rows of ONE launch segment (elapsed_s resets per launch: a drop starts a new segment).
PREREG_R10SCR S3 / RUNBOOK sec. 9: the MEDIAN over steps 200-1,200 of the launch (resume 12,478 -> steps 12,678-13,678) decides vs the 13.0 cap.
Usage: pace.py <pairs.txt> [resume_step] -> prints JSON."""
import json
import statistics
import sys

pairs = []
for line in open(sys.argv[1], encoding="utf-8"):
    p = line.split()
    if len(p) == 2:
        pairs.append((int(float(p[0])), float(p[1])))
r0 = int(sys.argv[2]) if len(sys.argv) > 2 else 12478
rows, seg = [], 0
for (s0, e0), (s1, e1) in zip(pairs, pairs[1:]):
    if e1 < e0 or s1 <= s0:
        seg += 1
        continue
    rows.append({"step": s1, "pace": (e1 - e0) / (s1 - s0), "seg": seg})
win = [r for r in rows if r0 + 200 < r["step"] <= r0 + 1200 + 50]
out = {"last_step": pairs[-1][0] if pairs else None, "n_rows": len(rows), "segments": seg + 1,
       "all_median": round(statistics.median([r["pace"] for r in rows]), 3) if rows else None,
       "window": f"rows {win[0]['step']}-{win[-1]['step']} (steps {r0 + 200}-{r0 + 1200} of the launch)" if win else None,
       "window_n": len(win), "window_median": round(statistics.median([r["pace"] for r in win]), 3) if win else None,
       "window_complete": bool(pairs) and pairs[-1][0] >= r0 + 1200 + 22,
       "last5": [round(r["pace"], 3) for r in rows[-5:]]}
print(json.dumps(out))
