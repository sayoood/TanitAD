"""K0-POD check (AMENDMENT_ACK_X2X3_ADDENDUM2_POD.txt P4, landed 11b0ba9c, written before any pod number).

Bar: A0's B_POD PDMS on the registered navtrain sample lies within +-1.36 of Thor's banked value at EACH inference seed
(76.36 at s0, 75.68 at s1).  Inclusive band (ADDENDUM1 R10).  Per-token agreement with Thor's banked rows is reported beside, no bar.

Reader = x2_read.read_arm (navsim_bars8.read_scores_csv + the scorer's counts guard), the same reader the X2 verdict uses.
CONTROL (must pass before the pod rows are judged): the same reader on Thor's banked A0 CSVs reproduces 76.36 / 75.68 to 2 dp.

usage: python k0pod_check.py <thor_a0_dir> <pod_scores_dir> --out K0_POD.json
  thor_a0_dir   holds r8sel_wmod2_DEC_R8_LEGAL{,_s1}.csv + .counts.json (Thor, navtrain_sel/wiseft/scores)
  pod_scores_dir holds r8sel_a0pod_R8_LEGAL{,_s1}.csv + .counts.json (pod, nt/x2x3/sample/scores/<label>/)
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_REL_KIT = os.path.join("FlyWheels", "TanitAD_EvalFlyWheel", "incoming", "2026-12-02-nt-a1-navtest-read", "code")
# repo layout: <kit>/pod/k0pod_check.py next to <kit>/code/x2_read.py; dev-box export layout: <dir>/k0pod_check.py + <dir>/tree/<repo>
KIT = next((k for k in (os.path.join(os.path.dirname(HERE), "code"), os.path.join(HERE, "tree", _REL_KIT))
            if os.path.exists(os.path.join(k, "x2_read.py"))), None)
if KIT is None:
    raise SystemExit("x2_read.py not found (repo layout <kit>/code or export layout ./tree/<repo>)")
_ROOT = os.path.abspath(os.path.join(KIT, *([os.pardir] * 5)))
sys.path.insert(0, KIT)
sys.path.insert(0, os.path.join(_ROOT, "taniteval"))
import x2_read as X  # noqa: E402

BAND = 1.36
SEEDS = (("s0", "R8_LEGAL", 0), ("s1", "R8_LEGAL_s1", 1))


def _find(d, lbl):
    for p in (os.path.join(d, lbl + ".csv"), os.path.join(d, lbl, lbl + ".csv")):
        if os.path.exists(p):
            return p
    raise SystemExit(f"missing {lbl}.csv under {d}")


def main(argv):
    out = argv[argv.index("--out") + 1] if "--out" in argv else None
    thor_dir, pod_dir = argv[0], argv[1]
    B = X.load_bars8()
    res = {"rule": "AMENDMENT_ACK_X2X3_ADDENDUM2_POD P4 K0-POD", "band": BAND, "thor_known": list(X.K0_SAMPLE),
           "tier": "NAVSIM v1.1 PDMS, T1-family open loop, navtrain registered sample (2,089 tokens); pod = backend B_POD",
           "estimator": "point mean of the per-token PDMS column (100 x mean); no interval -- the bar is a point agreement band",
           "seeds": {}}
    guards = {}
    control_ok, bar_ok = True, True
    for name, arm, i in SEEDS:
        tl, pl = f"r8sel_wmod2_DEC_{arm}", f"r8sel_a0pod_{arm}"
        dt = X.read_arm(B, _find(thor_dir, tl), tl, None, require_counts=True, guards=guards)
        dp = X.read_arm(B, _find(pod_dir, pl), pl, set(dt.index), require_counts=True, guards=guards)
        pt, pp = X._pdms(dt), X._pdms(dp)
        known = X.K0_SAMPLE[i]
        ctrl = round(pt, 2) == round(known, 2)
        within = abs(pp - known) <= BAND + 1e-12
        same = (dt["PDMS"] - dp.loc[dt.index, "PDMS"]).abs() <= 1e-6
        res["seeds"][name] = {"arm": arm, "n_tokens": int(len(dt)), "thor_pdms": round(pt, 4), "control_thor_reproduces_known": ctrl,
                              "pod_pdms": round(pp, 4), "pod_minus_thor_known": round(pp - known, 4), "within_band": bool(within),
                              "per_token_agreement_frac_beside": round(float(same.mean()), 4)}
        control_ok &= ctrl
        bar_ok &= within
    res["count_guards"] = guards
    res["control_pass"] = bool(control_ok)
    res["K0_POD"] = ("PASS" if bar_ok else "FAIL") if control_ok else "NO_RULING_reader_control_failed"
    txt = json.dumps(res, indent=1)
    print(txt)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
    return 0 if res["K0_POD"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
