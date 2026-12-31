"""MM 2026-12-10: render the R10-SCR verdict's PI list (every separated-worse row) and the four families as markdown.
Usage: python -I render_rows.py <verdict.json> <out.md>"""
import json
import sys

d = json.load(open(sys.argv[1], encoding="utf-8"))
o = []
o.append("# R10-SCR navtest read: every separated-worse row, and the four metric families (MM, 2026-12-10)\n")
o.append(f"Outcome **{d['outcome']}** (status {d['status']}). Tier: {d['tier']}. Estimator: {d['estimator'] if isinstance(d['estimator'], str) else json.dumps(d['estimator'])[:300]}.\n")
o.append("One training seed: a separated CI here answers 'another draw of LOGS / DRIVES', not 'another training run' (H-ESTIM-SEED-1). "
         f"The inference-seed floor F_inf = {d['lever_pass']['F_inf']} PDMS points (A1X-C's two reads).\n")
o.append("\n## A. Every separated-worse row (`pi_list_every_separated_worse_row`, verbatim from the verdict)\n")
o.append("| row | n | delta x100 | CI (log) | CI (drive) | deciding |\n|---|---|---|---|---|---|")
for r in d["pi_list_every_separated_worse_row"]:
    cd = r.get("ci_drive") or {}
    o.append(f"| {r['row']} | {r.get('n', '')} | {r['delta_x100']:+.4f} | [{r['ci_log'][0]:+.4f}, {r['ci_log'][1]:+.4f}] | "
             f"[{cd.get('lo', float('nan')):+.4f}, {cd.get('hi', float('nan')):+.4f}] | {'yes' if r.get('deciding') else 'beside'} |")
o.append(f"\n{len(d['pi_list_every_separated_worse_row'])} rows.\n")
o.append("\n## B. The four metric families (R10-SCR minus A1X-C; paired episode-cluster bootstrap over 136 logs; positive error delta = worse)\n")
fam = d["families"]["per_seed"]
for s, blk in fam.items():
    o.append(f"\n### inference seed {s} (n tokens {blk.get('n_tokens')}, controls all_pass {blk.get('controls', {}).get('all_pass')})\n")
    o.append("| family | metric | delta | 95 % CI | separated |\n|---|---|---|---|---|")
    for famname, mets in blk.get("paired", {}).items():
        if not isinstance(mets, dict):
            continue
        for m, v in mets.items():
            if isinstance(v, dict) and "delta" in v:
                o.append(f"| {famname} | {m} | {v['delta']:+.4f} | [{v['lo']:+.4f}, {v['hi']:+.4f}] | {v.get('separated')} |")
    for k, v in blk.items():
        if k not in ("paired", "controls", "status", "n_tokens", "n_log_clusters"):
            o.append(f"\n{k}: {json.dumps(v)[:600]}")
for k, v in d["families"].items():
    if k not in ("per_seed", "complete", "estimator"):
        o.append(f"\n{k}: {json.dumps(v)[:800]}")
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write("\n".join(o) + "\n")
print("rows", len(d["pi_list_every_separated_worse_row"]))
