"""hierx_extract.py -- MM 4a3d05 2026-12-21: check the diagnostic R10-H hierarchy re-roll (276 clip scenes, Thor) against the SEALED navtest roll, then
extract the per-scene hierarchy outputs the HIER reel draws.

Checks (both inference seeds): every clip scene present once; plan knots and poses EQUAL to the sealed roll's rows (max abs diff reported, bar 1e-5 m);
the goal point (diag r10_tgp_mu) equal; the three hx_ fields present with their shapes; each tactical posterior sums to 1.
Outputs: ../data/hierx_check.json (aggregates only, no scene ids: may be landed) and ../data/hierx_local.json (per scene: stays on the dev box).
Strategic decode (refcv10_str.py): g_str = (cos b, sin b, tanh(d / 100 m)) for the ego position 10 s ahead -> d = 100 atanh(g2), xy = d (cos b, sin b).
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms as A  # noqa: E402

HX = Path("C:/Users/Admin/r10hread_1220/hierx/pull")
SEALED = Path(A.ARMS["R10H"]["seam"]).parent
LAT3 = ("LANE_KEEP", "TURN_L", "TURN_R")
LON6 = ("FOLLOW", "CRUISE", "BRAKE_TO", "CREEP", "HOLD", "ACCELERATE")
DIST_SCALE_M = 100.0
WANT = json.load(open("C:/Users/Admin/r10hread_1220/hierx/clip_tokens.json"))["tokens"]


def rows(p, keep):
    out = {}
    with open(p, encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            if r["token"] in keep:
                assert r["token"] not in out, "duplicate row"
                out[r["token"]] = r
    return out


chk, loc = {"n_scenes": len(WANT)}, {}
keep = set(WANT)
for arm in ("R8_LEGAL", "R8_LEGAL_s1"):
    hx, se = rows(HX / f"rows_{arm}.jsonl", keep), rows(SEALED / f"rows_{arm}.jsonl", keep)
    assert set(hx) == keep and set(se) == keep, (arm, len(hx), len(se))
    dk = max(float(np.max(np.abs(np.asarray(hx[t]["knots"]) - np.asarray(se[t]["knots"])))) for t in WANT)
    dp = max(float(np.max(np.abs(np.asarray(hx[t]["poses"]) - np.asarray(se[t]["poses"])))) for t in WANT)
    dg = max(float(np.max(np.abs(np.asarray(hx[t]["diag"]["r10_tgp_mu"]) - np.asarray(se[t]["diag"]["r10_tgp_mu"])))) for t in WANT)
    ps = []
    lat_top, lon_top, d10 = Counter(), Counter(), []
    for t in WANT:
        dg_ = hx[t]["diag"]
        g = dg_["hx_g_str"]
        pl, po = np.exp(dg_["hx_r8_logp_lat3"]), np.exp(dg_["hx_r8_logp_lon6"])
        assert len(g) == 3 and len(pl) == 3 and len(po) == 6
        ps.append(max(abs(pl.sum() - 1), abs(po.sum() - 1)))
        nb = math.hypot(g[0], g[1])
        d = DIST_SCALE_M * math.atanh(min(max(g[2], -0.999999), 0.999999))
        xy = (d * g[0] / nb, d * g[1] / nb)
        d10.append(d)
        lat_top[LAT3[int(np.argmax(pl))]] += 1
        lon_top[LON6[int(np.argmax(po))]] += 1
        if arm == "R8_LEGAL":
            loc[t] = {"str_xy10": [round(xy[0], 3), round(xy[1], 3)], "str_dist10": round(d, 3), "g_str": [round(x, 5) for x in g],
                      "lat3": [round(float(x), 5) for x in pl], "lon6": [round(float(x), 5) for x in po]}
    chk[arm] = {"max_abs_diff_knots_m": dk, "max_abs_diff_poses": dp, "max_abs_diff_tgp_m": dg, "plans_equal_1e-5": bool(dk <= 1e-5 and dp <= 1e-5 and dg <= 1e-5),
                "max_posterior_sum_err": float(max(ps)), "lat3_argmax_counts": dict(lat_top), "lon6_argmax_counts": dict(lon_top),
                "strategic_dist10_m": {"median": round(float(np.median(d10)), 2), "min": round(float(np.min(d10)), 2), "max": round(float(np.max(d10)), 2)}}
chk["lat3_classes"], chk["lon6_classes"] = LAT3, LON6
chk["strategic_decode"] = "g_str = (cos b, sin b, tanh(d / 100 m)), the ego position 10 s ahead (refcv10_str.py); d = 100 atanh(g2)"
chk["source"] = "diagnostic re-roll of R10-H s0 EMA 21,837 on Thor (r10h_hierx.py), same bridge argv as the sealed roll, 276 clip scenes, 2026-12-21"
D = Path(__file__).resolve().parent.parent / "data"
(D / "hierx_check.json").write_text(json.dumps(chk, indent=1), encoding="utf-8")
(D / "hierx_local.json").write_text(json.dumps(loc), encoding="utf-8")
print(json.dumps(chk, indent=1))
