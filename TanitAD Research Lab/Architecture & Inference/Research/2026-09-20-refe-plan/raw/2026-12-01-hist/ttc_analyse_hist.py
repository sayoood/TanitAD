"""ttc_analyse_hist.py -- PREREG_HIST analyser (ttcveto/hist/PREREG_HIST.md, frozen sha256 ed0c7918...5249). numpy only.
Usage: python ttc_analyse_hist.py <hist_dump_dir> <out_dir> [--keep-comb]
  <hist_dump_dir> : ttc_*of*_part*.npz written by ttc_dump_hist.py (smoke or full). <out_dir>: HIST_RESULTS.md / HIST_RESULTS.json (+ f2out/, the F2 analyser's own side outputs).
It IMPORTS ttcveto/mft/ttc_analyse_f2.py unmodified (running it on a combined dump = banked F2 merged rows for the dumped tokens + the h variants) and uses its
Boot, agg32, prog, bits, pick_from and CHK (the checker x ranking rules). Estimator: paired log-cluster bootstrap, 10,000 draws, seed 20260927, 136 logs (it answers
"another draw of logs", not "another training run"). Every number is [M.T1] and an ORACLE ceiling, never a head result.
Rankings: dac_nc_ttc -> agg32, prog ; nc_ttc -> agg32, pdac*prog (f2's rule for nc_ttc, where 'prog' keeps C1's own DAC probability in the rank).
The PREREG s4 decision rule is applied mechanically to dac_nc_ttc under BOTH rankings and the outcome name is printed."""
import glob, importlib.util, json, os, shutil, sys
import numpy as np

A = "E:/Projects/TanitAD-artifacts/"
MERGED = A + "ttcveto/mft/merged/"
F2PATH = A + "ttcveto/mft/ttc_analyse_f2.py"
KEEP = "--keep-comb" in sys.argv
args = [x for x in sys.argv[1:] if not x.startswith("--")]
HD = args[0].rstrip("/\\") + "/"
OUT = args[1].rstrip("/\\") + "/"
os.makedirs(OUT, exist_ok=True)
COMB = OUT + "comb/"; F2OUT = OUT + "f2out/"
os.makedirs(COMB, exist_ok=True); os.makedirs(F2OUT, exist_ok=True)

# ---------------- load my dump
H = {}
for f in sorted(glob.glob(HD + "ttc_*of*_part*.npz")):
    if f.endswith(".tmp.npz"): continue
    d = np.load(f, allow_pickle=True)
    for k in d.files: H.setdefault(k, []).append(d[k])
H = {k: np.concatenate(v) for k, v in H.items()}
htok = [str(t) for t in H["token"]]
assert len(set(htok)) == len(htok), "duplicate tokens in the hist dump"
N = len(htok)

# ---------------- banked F2 merged rows for those tokens -> combined dump for the f2 analyser
M = {}
for f in sorted(glob.glob(MERGED + "ttc_*of*_part*.npz")):
    if f.endswith(".tmp.npz"): continue
    d = np.load(f, allow_pickle=True)
    for k in d.files: M.setdefault(k, []).append(d[k])
M = {k: np.concatenate(v) for k, v in M.items()}
mpos = {str(t): i for i, t in enumerate(M["token"])}
sel = np.array([mpos[t] for t in htok])
comb = {k: v[sel] for k, v in M.items()}
for v in ("h1m", "h2m", "h1sh"):
    for m in ("nc", "ttc"): comb[m + "_" + v] = H[m + "_" + v]
np.savez(COMB + "ttc_0of1_part0000.npz", **comb)
del M

# ---------------- import the F2 analyser UNMODIFIED (it runs on the combined dump and writes only into F2OUT)
sys.argv = ["ttc_analyse_f2.py", COMB, F2OUT]
spec = importlib.util.spec_from_file_location("ttc_analyse_f2", F2PATH)
F2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(F2)
sys.argv = ["ttc_analyse_hist.py"] + args
assert list(F2.dtok) == htok
B, T, ar, kship, pd_ship, CHK, bits, pick_from, dac_o = F2.B, F2.T, F2.ar, F2.kship, F2.pd_ship, F2.CHK, F2.bits, F2.pick_from, F2.dac_o
D = F2.D

# ---------------- controls (PREREG s3)
ctl = {}
n64 = N * 64
ctl["CTRL-H-C"] = {"nc_equal": int((H["nc_c"] == T["nc"]).sum()), "ttc_equal": int((H["ttc_c"] == T["ttc"]).sum()), "of": n64}
ctl["CTRL-H-C"]["PASS"] = ctl["CTRL-H-C"]["nc_equal"] == n64 and ctl["CTRL-H-C"]["ttc_equal"] == n64
ref = {}
for v in ("a0m", "d0m"):
    for m in ("nc", "ttc"):
        ref[f"{m}_{v}_equal"] = int((H[f"{m}_{v}"] == comb[f"{m}_{v}"]).sum())
ref["of_each"] = n64
ctl["CTRL-H-REF"] = dict(ref, PASS=all(ref[k] == n64 for k in ref if k.endswith("_equal")))
al_n, al_ok = int(H["al_n"].sum()), int(H["al_ok"].sum())
ctl["CTRL-H-ALIGN"] = {"matched_agent_tracks": al_n, "aligned_within_0.05m": al_ok, "rate": al_ok / max(al_n, 1), "max_err_m": float(H["al_max"].max()),
                       "all_object_types": f"{int(H['alall_ok'].sum())}/{int(H['alall_n'].sum())}",
                       "cache_t0_agents": int(H["n_ag_cache"].sum()), "match_rate_t0real_over_cache_agents": al_n / max(int(H["n_ag_cache"].sum()), 1),
                       "PASS": al_n > 0 and al_ok / al_n >= 0.99}
e1 = int((H["nc_h1m_id1"] != H["nc_a0m"]).sum() + (H["ttc_h1m_id1"] != H["ttc_a0m"]).sum())
e2 = int((H["nc_h2m_id2"] != H["nc_h1m"]).sum() + (H["ttc_h2m_id2"] != H["ttc_h1m"]).sum())
ctl["CTRL-H-ID1"] = {"mismatched_scores_h1m_id1_vs_a0m": e1, "PASS": e1 == 0}
ctl["CTRL-H-ID2"] = {"mismatched_scores_h2m_id2_vs_h1m": e2, "PASS": e2 == 0}
nsd = int(((H["nc_h1sh"] != H["nc_h1m"]).reshape(N, -1).any(1) | (H["ttc_h1sh"] != H["ttc_h1m"]).reshape(N, -1).any(1)).sum())

# ---------------- fallback shares (agent-track instances)
nag = int(H["n_ag"].sum())
FB = {"h1m": {"fallback": int(H["fb1"].sum()), "of": nag}, "h2m": {"fallback": int(H["fb2"].sum()), "of": nag}}
for v in FB:
    FB[v]["share"] = FB[v]["fallback"] / max(nag, 1); FB[v]["FALLBACK_HEAVY"] = FB[v]["share"] > 0.10
FB["dt_bad_history_frames"] = int(H["dtbad"].sum())

# ---------------- cells
VN = ("a0m", "h1m", "h2m", "d0m", "h1sh")
CELLS_SPEC = (("dac_nc_ttc", "agg32"), ("dac_nc_ttc", "prog"), ("nc_ttc", "agg32"), ("nc_ttc", "pdac*prog"))
METRICS = ("pdms", "ep", "ttc", "nc", "dac")
cells, picks, gains = {}, {}, {}
for cn, rn in CELLS_SPEC:
    fn, RK = CHK[cn]; sc = RK[rn]
    for v in VN:
        ok = fn(bits(v)); k = pick_from(ok, sc); sw = k != kship
        picks[(cn, rn, v)] = k
        g = (T["pdms"][ar, k] - pd_ship) * 100
        gains[(cn, rn, v)] = g
        r = {m: B.ci((T[m][ar, k] - T[m][ar, kship]) * 100) for m in METRICS}
        r.update({"n_switched": int(sw.sum()), "n_switched_better": int((sw & (T["pdms"][ar, k] > pd_ship)).sum()),
                  "n_switched_worse": int((sw & (T["pdms"][ar, k] < pd_ship)).sum())})
        cells[f"{cn}|{rn}|{v}"] = r
paired, closure, worse = {}, {}, []
for cn, rn in CELLS_SPEC:
    key = f"{cn}|{rn}"
    ga, g1, g2, gd, gs = (gains[(cn, rn, v)] for v in ("a0m", "h1m", "h2m", "d0m", "h1sh"))
    for nm, (x, y) in {"h1m-a0m": ("h1m", "a0m"), "h2m-a0m": ("h2m", "a0m"), "h2m-h1m": ("h2m", "h1m"), "h1sh-h1m": ("h1sh", "h1m")}.items():
        pdiff = {"pdms": B.ci(gains[(cn, rn, x)] - gains[(cn, rn, y)])}
        for m in METRICS[1:]:
            pdiff[m] = B.ci((T[m][ar, picks[(cn, rn, x)]] - T[m][ar, picks[(cn, rn, y)]]) * 100)
        paired[f"{key}|{nm}"] = pdiff
        for m, c in pdiff.items():
            if c["hi"] < 0: worse.append(f"{key}|{nm}|{m} {c['point']:+.3f} [{c['lo']:+.3f},{c['hi']:+.3f}]")
    den = gd - ga
    for h, g in (("h1m", g1), ("h2m", g2)):
        closure[f"{key}|{h}"] = dict(B.ratio(g - ga, den), denominator_mean=float(den.mean()))
for key, r in cells.items():
    for m in METRICS:
        if r[m]["hi"] < 0: worse.append(f"{key}|vs C1|{m} {r[m]['point']:+.3f} [{r[m]['lo']:+.3f},{r[m]['hi']:+.3f}]")

# deliberate-regression arm (operationalised: dPDMS(h1sh) < dPDMS(h1m) for dac_nc_ttc under both rankings, and the shuffle changes bits on >= 1 token)
sh = {rn: {"h1sh": cells[f"dac_nc_ttc|{rn}|h1sh"]["pdms"]["point"], "h1m": cells[f"dac_nc_ttc|{rn}|h1m"]["pdms"]["point"]} for rn in ("agg32", "prog")}
ctl["CTRL-H-SHUFFLE"] = {"dPDMS_x100": sh, "tokens_where_shuffle_changes_bits": nsd, "of": N,
                         "PASS": nsd > 0 and all(v["h1sh"] < v["h1m"] for v in sh.values())}
ctl_all = all(c["PASS"] for c in ctl.values())

# ---------------- decision (PREREG s4)
rho = {rn: {h: closure[f"dac_nc_ttc|{rn}|{h}"]["point"] for h in ("h1m", "h2m")} for rn in ("agg32", "prog")}
lo21 = {rn: paired[f"dac_nc_ttc|{rn}|h2m-h1m"]["pdms"]["lo"] for rn in ("agg32", "prog")}
c1 = all(lo21[r_] > 0 for r_ in lo21) and all(rho[r_]["h2m"] >= 0.25 for r_ in rho)
c2 = all(rho[r_]["h1m"] >= -0.10 for r_ in rho)
c3 = any(rho[r_]["h1m"] < -0.10 for r_ in rho)
if not ctl_all: outcome = "INVALID"
elif c1: outcome = "H2-WORTH"
elif c2: outcome = "H1-ONLY"
else: outcome = "HISTORY-WEAK"
assert c3 == (not c2)
res = {"n": N, "full": N == 12146, "outcome": outcome, "controls": ctl, "controls_pass": ctl_all, "fallback": FB, "closure_rho": closure, "paired": paired, "cells": cells,
       "decision_inputs": {"rho_dac_nc_ttc": rho, "h2m_minus_h1m_ci_lo": lo21, "cond_H2_WORTH": bool(c1), "cond_H1_ONLY": bool(c2), "cond_HISTORY_WEAK": bool(c3)},
       "separated_worse_rows": worse, "tier": "[M.T1] ORACLE ceiling, never a head result", "estimator": F2.res["estimator"],
       "f2_controls_pass(info; its control 4 needs the full set)": F2.res["controls_pass"]}
json.dump(res, open(OUT + "HIST_RESULTS.json", "w"), indent=1)


def f3(c): return "%+.3f [%+.3f, %+.3f]" % (c["point"], c["lo"], c["hi"])


L = [f"# HIST_RESULTS (ttc_analyse_hist.py; n = {N} tokens{'' if N == 12146 else ' -- PARTIAL / SMOKE, numbers meaningless'}; {F2.res['estimator']})", "",
     f"## OUTCOME: **{outcome}**", "",
     "Evidence class: every number is [M.T1], an ORACLE ceiling, never a head result.", "",
     "## Controls (any FAIL => INVALID)", ""]
for k, v in ctl.items(): L.append(f"- **{k}: {'PASS' if v['PASS'] else 'FAIL'}** {json.dumps({a_: b_ for a_, b_ in v.items() if a_ != 'PASS'})}")
L += ["", "## Fallback shares (agent-track instances falling back to the a0m forecast)", ""]
for v in ("h1m", "h2m"):
    L.append(f"- {v}: {FB[v]['fallback']}/{FB[v]['of']} = {100 * FB[v]['share']:.2f} %" + ("  **FALLBACK-HEAVY**" if FB[v]["FALLBACK_HEAVY"] else ""))
L.append(f"- history frames rejected for spacing != 0.5 s: {FB['dt_bad_history_frames']}")
L += ["", "## Cells: delta vs C1 x100 (T1), paired log-cluster bootstrap", "",
      "| checker | ranking | variant | switched (b/w) | dPDMS | dEP | dTTC | dNC | dDAC |", "|---|---|---|---|---|---|---|---|---|"]
for key, r in cells.items():
    cn, rn, v = key.split("|")
    fbn = " FALLBACK-HEAVY" if (v in ("h1m", "h2m") and FB[v]["FALLBACK_HEAVY"]) else ""
    L.append(f"| {cn} | {rn} | {v}{fbn} | {r['n_switched']} ({r['n_switched_better']}/{r['n_switched_worse']}) | {f3(r['pdms'])} | {f3(r['ep'])} | {f3(r['ttc'])} | {f3(r['nc'])} | {f3(r['dac'])} |")
L += ["", "## Paired differences (x100 PDMS; CI)", "", "| checker|ranking|contrast | dPDMS | dEP | dTTC | dNC | dDAC |", "|---|---|---|---|---|---|"]
for key, r in paired.items():
    L.append(f"| {key} | {f3(r['pdms'])} | {f3(r['ep'])} | {f3(r['ttc'])} | {f3(r['nc'])} | {f3(r['dac'])} |")
L += ["", "## Closure rho(h) = (h - a0m) / (d0m - a0m)  (ratio of paired means, bootstrap CI)", ""]
for key, r in closure.items(): L.append(f"- {key}: rho {r['point']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] (mean d0m-a0m = {r['denominator_mean']:+.3f})")
L += ["", "## Decision inputs (dac_nc_ttc, BOTH rankings)", "",
      f"- rho(h1m): agg32 {rho['agg32']['h1m']:+.3f}, prog {rho['prog']['h1m']:+.3f}; rho(h2m): agg32 {rho['agg32']['h2m']:+.3f}, prog {rho['prog']['h2m']:+.3f}",
      f"- (h2m - h1m) paired CI-lo: agg32 {lo21['agg32']:+.3f}, prog {lo21['prog']:+.3f}",
      f"- H2-WORTH condition {c1}; H1-ONLY condition {c2}; HISTORY-WEAK condition {c3}; controls pass {ctl_all} => **{outcome}**", "",
      "## Every separated-worse sub-score row (CI-hi < 0)", ""]
L += ["- " + w for w in worse] if worse else ["- none"]
open(OUT + "HIST_RESULTS.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L[:12]))
print("OUTCOME", outcome)
if not KEEP:
    try: F2.d.close()
    except Exception: pass
    import gc; gc.collect()
    try: shutil.rmtree(COMB.rstrip("/"))      # own regenerable temp (combined dump), deleted by its literal path
    except OSError as e: print('WARN: could not delete', COMB, e)
