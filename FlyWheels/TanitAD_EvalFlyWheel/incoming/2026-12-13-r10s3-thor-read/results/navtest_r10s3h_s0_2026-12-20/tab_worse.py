"""MM 4a3d05 2026-12-20: tabulate R10-H s0 minus A1X-C (Thor navtest, EMA 21,837): every separated-worse row and the four families."""
import json
import os
import sys

D = sys.argv[1]
v = json.load(open(os.path.join(D, "R10_R10S3H_S0_VERDICT.json"), encoding="utf-8"))
out = ["## pi_list_every_separated_worse_row (%d rows)" % len(v["pi_list_every_separated_worse_row"])]
for r in v["pi_list_every_separated_worse_row"]:
    out.append("  " + json.dumps(r, sort_keys=True)[:260])
fam = v["families"]
out.append("")
out.append("## families (complete %s)" % fam.get("complete"))
for sd, blk in sorted(fam.items()):
    if not isinstance(blk, dict) or "paired" not in blk:
        continue
    out.append("# %s  status %s n_tokens %s" % (sd, blk.get("status"), blk.get("n_tokens")))
    for f, mets in blk["paired"].items():
        for m, r in mets.items():
            hb = m.startswith("TAC_")
            d = r["delta"]
            w = (d < 0) if hb else (d > 0)
            tag = ("SEPARATED-WORSE" if w else "SEPARATED-BETTER") if r.get("separated") else ""
            out.append("  %-12s %-30s %+9.4f [%+.4f, %+.4f] n %5d %s" % (f, m, d, r["lo"], r["hi"], r["n_windows"], tag))
    for k, u in blk.get("unavailable", {}).items():
        out.append("  %-12s UNAVAILABLE n=%s: %s" % (k, u.get("n"), str(u.get("reason"))[:120]))
open(os.path.join(D, "worse_rows_and_families.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
