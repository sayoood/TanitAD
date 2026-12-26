"""MM 2026-12-10: render the R10-SCR attribution read for the PI (every separated-worse row) and the four-family cells. Read-only on its inputs."""
import json
import sys
from pathlib import Path

WA = Path(sys.argv[1])
OUT = Path(sys.argv[2])
v = json.load(open(WA / "R10_R10SCR_ATTR_VERDICT.json", encoding="utf-8"))
L = []
a = v["attribution"]
r = v["reads_x100"]
L.append("# R10-SCR attribution read: selector vs decoder (navtest, EMA 21,837, 2 inference seeds)\n")
L.append("MEASURED. NAVSIM v1.1 PDMS (x100), non-reactive, open loop, model-own plan; estimator: paired episode-cluster bootstrap (log_name 136 clusters, "
         "nuplan_drive 44). Sealed card `PREREG_R10SCR_ATTR.md` (sha256 f4b19453...). Verdict file `R10_R10SCR_ATTR_VERDICT.json`.\n")
L.append(f"**Outcome: {a['outcome']}.** R = {a['R_x100']:+.4f} (threshold +{a['threshold']}); recovered fraction of the heads' loss "
         f"{a['recovered_fraction_of_heads_loss']:.3f}; R above threshold: {a['clause_R_ge_threshold']}; separated above 0 at both seeds, log and drive: "
         f"{a['clause_separated_above_0_both_seeds_log_and_drive']}. Named next arm: {a['named_next_arm']}.\n")
L.append("| read | s0 | s1 |\n|---|---|---|")
for k, n in (("attr", "attr (R10-SCR EMA, ranked by A1X-C's blended key)"), ("heads", "heads (R10-SCR as trained: ranked by its heads)"), ("a1xc", "A1X-C (control)")):
    L.append(f"| {n} | {r[k]['s0']:.4f} | {r[k]['s1']:.4f} |")
L.append("")
ctl = v["controls"]
L.append(f"Controls: {sum(1 for x in ctl.values() if x.get('pass'))}/{len(ctl)} pass; failed: {v.get('failed_controls') or 'none'}.\n")


def sub(block, title):
    L.append(f"## {title}\n")
    L.append("| score | seed | delta x100 | CI log | CI drive | W/T/L |\n|---|---|---|---|---|---|")
    for sc, per in block.items():
        for s, x in per.items():
            if not isinstance(x, dict) or "delta_x100" not in x:
                continue
            lg, dr = x.get("log", {}), x.get("drive", {})
            L.append(f"| {sc} | {s} | {x['delta_x100']:+.4f} | [{lg.get('lo', float('nan')):+.4f}, {lg.get('hi', float('nan')):+.4f}] | "
                     f"[{dr.get('lo', float('nan')):+.4f}, {dr.get('hi', float('nan')):+.4f}] | {x.get('wins')}/{x.get('ties')}/{x.get('losses')} |")
    L.append("")


sub(v["attr_vs_heads"]["paired_all_tokens"], "attr minus heads (the selector's effect), all 12,146 tokens")
sub(v["attr_vs_a1xc"]["paired_all_tokens"], "attr minus A1X-C (R10-SCR's decoder under A1X-C's key), all 12,146 tokens")
b = v["beside_deciding_nothing"]
pl = b["selected_plan_length"]
L.append("## Beside, deciding nothing\n")
L.append(f"* EP attr minus heads x100: s0 {b['EP_delta_attr_minus_heads_x100']['s0']:+.4f}, s1 {b['EP_delta_attr_minus_heads_x100']['s1']:+.4f}.")
L.append(f"* Selected-plan path length mean (m): attr {pl['attr']['path_len_mean_m']:.3f}, heads {pl['heads']['path_len_mean_m']:.3f}, A1X-C {pl['a1xc']['path_len_mean_m']:.3f}; "
         f"plans under 1 m: attr {pl['attr']['frac_path_lt_1m']:.4f}, heads {pl['heads']['frac_path_lt_1m']:.4f}, A1X-C {pl['a1xc']['frac_path_lt_1m']:.4f}.")
L.append(f"* The R10-SCR card's own outcome row for attr vs A1X-C (decides nothing here): {v['attr_vs_a1xc']['outcome']}; metric guard "
         f"{json.dumps(v['attr_vs_a1xc']['metric_guard'])}; CAP guard holds: {v['attr_vs_a1xc']['cap_guard']['holds']}.\n")

L.append("## Four metric families, attr minus A1X-C (paired episode-cluster bootstrap, T1 minus T1)\n")
for s in ("R8_LEGAL", "R8_LEGAL_s1"):
    f = json.load(open(WA / "families" / f"families_R10SCR_minus_A1XC_{s}.json", encoding="utf-8"))
    fam = f["paired"]["families"]
    sep = []
    n = 0
    for fname, cells in fam.items():
        for cname, c in cells.items():
            if isinstance(c, dict) and "separated" in c:
                n += 1
                if c["separated"]:
                    sep.append(f"{fname}.{cname} {c['delta']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]")
    L.append(f"* {s}: {n} cells, separated: {len(sep)}" + (": " + "; ".join(sep) if sep else "") + ".")
    if f.get("unavailable"):
        L.append(f"  unavailable (per family, with reason): {json.dumps(f['unavailable'])[:600]}")
L.append("* STRATEGIC: refc runs with the strategic layer off (`strategic_off`); the family has no prediction to score on this arm (see `unavailable`).\n")

L.append("## Every separated-worse row (CLAUDE.md: every failing row goes to the PI)\n")
L.append("### attr minus heads\n")
for x in v.get("pi_list_attr_vs_heads_every_separated_worse_row") or []:
    L.append(f"* {x['row']}: {x['delta_x100']:+.4f}, CI log {x.get('ci_log')}, n {x.get('n')}")
L.append("\n### attr minus A1X-C\n")
for x in v["attr_vs_a1xc"].get("pi_list_every_separated_worse_row") or []:
    L.append(f"* {x['row']}: {x['delta_x100']:+.4f}, CI log {x.get('ci_log')}, n {x.get('n')}, deciding {x.get('deciding')}" + (f" ({x['note']})" if x.get("note") else ""))
OUT.write_bytes(("\n".join(L) + "\n").encode("utf-8"))
print("wrote", OUT, len(L), "lines")
