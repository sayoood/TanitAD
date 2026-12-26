import json, sys
W = "C:/Users/Admin/l7ns4_work"
K = W + "/stageA_ea8d3043ac2f/export/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-02-nt-a1-navtest-read/l7ns4/build/code"
sys.path.insert(0, K)
import l7ns4_data as D
reach, why = True, {}
for a in ("a-s0", "a-s1", "a-red", "a-pdms-s0", "a-pdms-s1"):
    e = json.load(open(f"{W}/stageA_ea8d3043ac2f/gate/evidence_l7ns4-{a}.json"))
    bad = [k for k, v in e.items() if (v["status"] != "FAIL") == k.endswith("/regression")]
    why[a] = {"n_checks": len(e), "wrong_status": bad}
    reach &= not bad
leak, errs = True, []
for f in ("l7ns4_data.py", "l7ns4_head.py", "l7ns4_train_a.py"):
    try:
        D.assert_no_scorer_imports(f"{K}/{f}")
    except AssertionError as x:
        leak = False; errs.append(str(x))
json.dump({"C-REACH": {"pass": reach, "source": "gate evidence_*.json: every check PASS, every /regression arm FAIL", "per_profile": why},
           "C-LEAKIN": {"pass": leak, "scope": "STATIC import check only (assert_no_scorer_imports on data/head/train_a); dynamic part (metric-cache path unreadable, features bit-identical) NOT run", "errors": errs}},
          open(W + "/read/control.json", "w"), indent=1)
print(open(W + "/read/control.json").read())
