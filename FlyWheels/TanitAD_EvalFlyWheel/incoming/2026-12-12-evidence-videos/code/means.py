"""Full-navtest means per arm and sub-score from the per-token CSVs the video quotes (MM 4a3d05 2026-12-12). Writes ../data/means.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms as A  # noqa: E402

B = A.load_bars()
out = {}
for k, a in A.ARMS.items():
    r = {}
    for s, p in (("s0", a["csv"]), ("s1", a.get("csv_s1"))):
        if not p:
            continue
        d = B.read_scores_csv(p)
        r[s] = {"n": int(len(d)), **{c: round(100 * float(d[c].mean()), 4) for c in ("PDMS", "NC", "DAC", "TTC", "EP", "C")}}
    r["mean_PDMS"] = round(sum(r[s]["PDMS"] for s in r if s in ("s0", "s1")) / len([s for s in r if s in ("s0", "s1")]), 4)
    out[k] = r
    print(k, json.dumps(r))
p = Path(__file__).resolve().parent.parent / "data" / "means.json"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
