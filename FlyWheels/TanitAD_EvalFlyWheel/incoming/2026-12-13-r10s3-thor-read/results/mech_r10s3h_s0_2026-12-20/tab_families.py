"""MM 4a3d05 2026-12-20: tabulate R10S3-MECH families (every arm minus OWN, both inference seeds) and list every separated-worse row."""
import json
import os
import sys

D = sys.argv[1]
v = json.load(open(os.path.join(D, "XTAC_VERDICT.json"), encoding="utf-8"))
F = v["families"]["families"]
HIGHER_BETTER = ("TAC_",)  # rates of correct decisions; every other metric is an error (lower is better)
out = []
worse = []
for arm in ("K-SHUF", "O-TGP4"):
    for sd in ("s0", "s1"):
        blk = F[arm][sd]
        out.append("## %s minus OWN, %s  (status %s, n_tokens %s, n_logs %s, controls all_pass %s)" % (
            arm, sd, blk["status"], blk["n_tokens"], blk["n_log_clusters"], blk["controls"]["all_pass"]))
        for fam, mets in blk["paired"].items():
            for m, r in mets.items():
                hb = m.startswith(HIGHER_BETTER)
                d = r["delta"]
                is_worse = (d < 0) if hb else (d > 0)
                tag = ""
                if r["separated"]:
                    tag = "SEPARATED-WORSE" if is_worse else "SEPARATED-BETTER"
                    if is_worse:
                        worse.append((arm, sd, fam, m, d, r["lo"], r["hi"], r["n_windows"]))
                out.append("  %-12s %-32s delta %+9.4f  CI [%+.4f, %+.4f]  n_win %4d  %s" % (fam, m, d, r["lo"], r["hi"], r["n_windows"], tag))
        for k, u in blk.get("unavailable", {}).items():
            out.append("  %-12s UNAVAILABLE n=%s: %s" % (k, u["n"], u["reason"]))
out.append("")
out.append("## every separated-worse row (arm minus OWN)")
for w in worse:
    out.append("  %s %s %s %s delta %+.4f CI [%+.4f, %+.4f] n %d" % w)
out.append("## count separated-worse: %d" % len(worse))
txt = "\n".join(out)
open(os.path.join(D, "families_table.txt"), "w", encoding="utf-8").write(txt + "\n")
