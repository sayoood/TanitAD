"""PREREG_L2SWAP (H-REFE-L2SWAP-1): row-swap hybrids of Level 2's OOF logits on C1's step-0 logits, judged by l2_cv.cv_select_from_oof IMPORTED unchanged.
CPU, numpy; read-only on F:/l2_run; writes l2swap_result.json beside this script.  Never reads a navtest token."""
import json
import sys
from pathlib import Path

import numpy as np

REFE = Path("F:/l2_run/tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/refe")
sys.path.insert(0, str(REFE))
import l2_common as C  # noqa: E402
import l2_cv  # noqa: E402

IDX = "E:/Projects/TanitAD-artifacts/level2/build/index_l2/index_l2.csv"
OOF = "F:/l2_run/oof"
RUN = Path("F:/l2_run")
STEPS = (250, 500, 1000, 2000)
OUT = Path(__file__).resolve().parent / "l2swap_result.json"

pool = C.Pool(IDX, verify_sha=True)


def hyb(arm, rows):
    oof = l2_cv.load_oof(OOF, arm, pool)
    base = np.asarray(oof[0], np.float32)
    out = {}
    for s in STEPS:
        h = base.copy()
        if rows:
            h[..., list(rows)] = np.asarray(oof[s], np.float32)[..., list(rows)]
        out[s] = h
    return out, base


def judge(arm, rows):
    o, base = hyb(arm, rows)
    sel = l2_cv.cv_select_from_oof(pool, o)
    ps = sel["margin"]
    return {"rows": list(rows), "eligible": sel["eligible_steps"], "chosen": sel["chosen_step"],
            "steps": {str(s): {"gain": ps[str(s)]["gain"], "guard_violations": ps[str(s)]["guard_violations"],
                               "delta": ps[str(s)]["delta"]} for s in STEPS}}, sel, base


res = {"prereg": "PREREG_L2SWAP.md", "controls": {}, "confirmatory": {}, "exploratory": {}}
# CTRL-ALL: all rows from L2 reproduce the recorded cv_select gains
ok_all = True
for arm in ("s0", "s1", "red"):
    j, sel, base = judge(arm, (0, 1, 2, 3, 4, 5))
    rec = json.load(open(RUN / f"cv_select_{arm}.json", encoding="utf-8"))["margin"]
    for s in map(str, STEPS):
        d = abs(j["steps"][s]["gain"]["point"] - rec[s]["gain"]["point"])
        ok_all &= d <= 1e-9
res["controls"]["CTRL-ALL"] = {"pass": bool(ok_all)}
# CTRL-NONE: all rows from C1
from safehead_data import select  # noqa: E402
ok_none, worst = True, 0.0
for arm in ("s0", "s1"):
    j, sel, base = judge(arm, ())
    agree = float((select(base) == pool.pick).mean())
    g = max(abs(j["steps"][s]["gain"]["point"]) for s in map(str, STEPS))
    worst = max(worst, g)
    ok_none &= agree >= 0.99 and g <= 0.02
res["controls"]["CTRL-NONE"] = {"pass": bool(ok_none), "max_abs_gain": worst}
# Confirmatory HYB-SAFE
SAFE = (0, 1, 3)
for arm in ("s0", "s1", "red"):
    j, sel, base = judge(arm, SAFE)
    res["confirmatory"][arm] = j
res["controls"]["CTRL-RED"] = {"pass": res["confirmatory"]["red"]["chosen"] == 0}
c = res["confirmatory"]["s0"]["chosen"]
if c:
    g0 = res["confirmatory"]["s0"]["steps"][str(c)]["gain"]["point"]
    s1 = res["confirmatory"]["s1"]["steps"][str(c)]
    F = abs(g0 - s1["gain"]["point"])
    P2 = g0 >= 2 * max(F, 0.1158)
    R = s1["gain"]["point"] > 0 and not s1["guard_violations"]
else:
    P2 = R = False
P1 = bool(c)
ctrl = all(v["pass"] for v in res["controls"].values())
res["verdict"] = {"P1": P1, "P2": bool(P2), "R": bool(R), "controls_pass": ctrl,
                  "outcome": "INVALID" if not ctrl else ("NULL-CV" if not P1 else ("CANDIDATE" if (P2 and R) else "SEPARATED-SMALL"))}
OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
print("ZZL2SWAP", json.dumps(res["verdict"]), json.dumps(res["controls"]))
for arm in ("s0", "s1"):
    print(arm, "HYB-SAFE", {s: round(v["gain"]["point"], 3) for s, v in res["confirmatory"][arm]["steps"].items()})
# Exploratory (descriptive only)
for arm in ("s0", "s1"):
    for name, rows in (("NC", (0,)), ("DAC", (1,)), ("EP", (2,)), ("TTC", (3,)), ("DDC", (5,))):
        j, sel, base = judge(arm, rows)
        res["exploratory"][f"{arm}_{name}"] = j
        print("explor", arm, name, {s: (round(v["gain"]["point"], 3), round(v["delta"]["ep"]["point"], 2)) for s, v in j["steps"].items()})
OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
print("wrote", OUT)
