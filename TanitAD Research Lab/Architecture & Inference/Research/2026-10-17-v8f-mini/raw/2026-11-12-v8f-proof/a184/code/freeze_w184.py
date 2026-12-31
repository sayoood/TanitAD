#!/usr/bin/env python3
"""freeze_w184.py -- the coordinator's W freeze for ADD184 (card section 2.1). Reads a184/calib/RHO_A184.json (rho184.py), applies the card's rule, writes:
  code/PROBES_ADD184.json   (the three @@FILL fields filled: w for both arms, w_rule, rho_json_sha256)
  code/RHO_A184.json        (a copy of the calibration, sha256 bound in PROBES_ADD184.json; the chain checks it on the pod)
  dry/                      (the 2 argv with pod paths + RENDER_ADD184.json, through a184_chain.render_arm itself)
and refuses when rho is outside the gate [0.25, 4], when the card's argv-diff controls fail on the render, or when the chain's own w_problems finds anything.
  python -I freeze_w184.py --rho ../calib/RHO_A184.json --rule rho          (W_V = 5.55723e-06 / median rho, 6 significant figures; the card's proposed rule)
  python -I freeze_w184.py --rho ../calib/RHO_A184.json --rule u2d30_exact  (W_V = 5.55723e-06 exactly; card Q3's alternative)
Run it, then: python -m pytest test_a184_chain.py; then ship184.sh. The coordinator also sets BUDGET_S in a184_chain.py (the PI's line) by editing make_a184.py's BUDGET_S line and re-running it."""
import argparse, hashlib, importlib.util, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--rho", required=True)
ap.add_argument("--rule", required=True, choices=("rho", "u2d30_exact"))
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("a184_chain", os.path.join(HERE, "a184_chain.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
rho = json.load(open(a.rho))
med = rho["median_rho"]
if not (rho.get("gate_pass") is True and 0.25 <= med <= 4.0):
    sys.exit(f"REFUSED: rho {med} outside the gate [0.25, 4]: back to the coordinator before freeze")
W = f"{float(C.U2D30_W) / med:.6g}" if a.rule == "rho" else C.U2D30_W
PJ = json.load(open(os.path.join(HERE, "PROBES_ADD184.json")))
shutil.copyfile(a.rho, os.path.join(HERE, "RHO_A184.json"))
rsha = hashlib.sha256(open(os.path.join(HERE, "RHO_A184.json"), "rb").read()).hexdigest()
PJ["w"] = {r: W for r in C.NAMES}
PJ["w_rule"], PJ["rho_json_sha256"] = a.rule, rsha
bad = C.w_problems(PJ["w"], PJ["w_rule"], rho, True)
if bad:
    sys.exit(f"REFUSED: {bad}")
json.dump(PJ, open(os.path.join(HERE, "PROBES_ADD184.json"), "w", newline="\n"), indent=1)
C.PROBE, C.WSTR, C.PPATH = PJ["probes"], PJ["w"], PJ["probe_path"]
src = json.load(open(os.path.join(HERE, "fixtures", "CTL_s0.argv.json")))["argv"]
av = {r: C.render_arm(r, src) for r in C.NAMES}
u2 = json.load(open(os.path.join(HERE, "fixtures", "U2D30_s0.argv.json")))["argv"]
cd = C.card_diff_problems(av["V2T_s0"], av["V2Tb_s0"], u2)
if cd:
    sys.exit(f"REFUSED: card argv-diff controls: {cd}")
out = os.path.join(HERE, "dry")
os.makedirs(out, exist_ok=True)
rec = {}
for r in C.NAMES:
    json.dump({"run": r, "arm": C.SPEC[r]["arm"], "base": f"RH_s{C.SPEC[r]['base']}", "argv": av[r]}, open(os.path.join(out, f"{r}.argv.json"), "w"), indent=1)
    rec[r] = {"tokens": len(av[r]), "argv_sha256": C.argv_sha(av[r]), "added_tokens_vs_CTL_s0": sorted(set(av[r]) - set(src)), "dropped_tokens_vs_CTL_s0": sorted(set(src) - set(av[r]))}
json.dump(rec, open(os.path.join(out, "RENDER_ADD184.json"), "w"), indent=1)
print(json.dumps({"W": W, "rule": a.rule, "median_rho": med, "rho_json_sha256": rsha, "argv_sha256": {r: rec[r]["argv_sha256"] for r in C.NAMES}}, indent=1))
