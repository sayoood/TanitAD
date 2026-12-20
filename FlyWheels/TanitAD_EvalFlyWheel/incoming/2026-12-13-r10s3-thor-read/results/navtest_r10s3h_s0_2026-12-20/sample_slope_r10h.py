"""MM 4a3d05 2026-12-20: R10-H s0 navtrain-sample means at EMA 18,717 and 21,837 (PREREG_R10S3 sec. 3.2 inputs). Prints aggregates only (no tokens)."""
import csv
import json
import os
import re
import sys

D = sys.argv[1]
TOK = re.compile(r"^[0-9a-f]{16}$")
res = {}
for step in ("18717", "21837"):
    for arm, sd in (("R8_LEGAL", "s0"), ("R8_LEGAL_s1", "s1")):
        lbl = "r8sel_r3h_%s_%s" % (step, arm)
        rows = list(csv.DictReader(open(os.path.join(D, lbl, lbl + ".csv"), encoding="utf-8")))
        sc = [float(r["score"]) for r in rows if TOK.match(r["token"] or "")]
        cnt = json.load(open(os.path.join(D, lbl, lbl + ".counts.json"), encoding="utf-8"))
        res["%s_%s" % (step, sd)] = {"n": len(sc), "mean_pdms_x100": round(100.0 * sum(sc) / len(sc), 4), "counts_status": cnt.get("status"), "log_failed": cnt.get("log_failed")}
m = lambda k: res[k]["mean_pdms_x100"]
out = {
    "arm": "nt-r10s3h-s0", "sample": "navtrain sample 2,089 tokens (never a navtest number)", "means": res,
    "slope_x100": {"s0": round(m("21837_s0") - m("18717_s0"), 4), "s1": round(m("21837_s1") - m("18717_s1"), 4)},
    "slope_mean_of_seeds_x100": round(((m("21837_s0") + m("21837_s1")) - (m("18717_s0") + m("18717_s1"))) / 2, 4),
    "F_inf_sample_A1XC_definition": round((abs(m("18717_s0") - m("18717_s1")) + abs(m("21837_s0") - m("21837_s1"))) / 2, 4),
    "note": "PREREG_R10S3 sec. 3.2: the guard compares R10-F's slope with R10-H's, per training-seed pair, against the max sample F_inf over the four runs; it cannot be judged until R10-F s0 exists.",
}
print(json.dumps(out, indent=1))
