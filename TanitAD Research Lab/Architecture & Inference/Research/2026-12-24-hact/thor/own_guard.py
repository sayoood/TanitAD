"""own_guard.py METRICS.jsonl: the stop line of card H-HACT2-17. From step 1,000 on, mean of the last 10 log lines: a level whose numbers spread less than SD_MIN, or that foresees worse than "nothing changes", is named with ZZGUARD_STOP; otherwise ZZGUARD_OK."""
import json
import math
import sys

FIRST, LINES, SD_MIN = 1000, 10, 0.5


def look(rows):
    if not rows or rows[-1]["step"] < FIRST or len(rows) < LINES:
        return []
    mean = lambda k: sum(r[k] for r in rows[-LINES:]) / LINES
    bad = []
    for q in "OTS":
        s, f = mean(f"m_spread_{q}"), mean(f"m_see_skill_{q}")
        if not s >= SD_MIN or not math.isfinite(s):
            bad.append(f"{q} spreads {s:.3f}, less than {SD_MIN}")
        if not f > 0:
            bad.append(f"{q} foresees {100 * f:.1f} % better than nothing changes")
    return bad


if __name__ == "__main__":
    try:
        rows = [json.loads(x) for x in open(sys.argv[1], encoding="utf-8") if x.endswith("}\n")]
    except FileNotFoundError:
        rows = []
    bad = look(rows)
    print(f"{'ZZGUARD_STOP' if bad else 'ZZGUARD_OK'} step {rows[-1]['step'] if rows else 0} {'; '.join(bad)}")
