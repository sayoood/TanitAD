"""CTRL-FRAME + coverage sweep over ALL 12,146 navtest tokens (CPU, read-only).  Writes NAVTEST_SWEEP.json next to this file.
Reports: READY / MISSING counts (control: 12,134 / 12 = NTPREV10_RESULT.md), the 12 missing tokens' slots (control: the table there), the distribution of |image ts - slot target|
per slot (CTRL-FRAME's 60 ms bound; the extractors paired at <= 120 ms), check_plan over every READY token, a recomputation of the predecessor maps from the DBs
(control: equals tokens_prev.json / tokens_prev10.json, basenames), swapped-slot regression (must FAIL on every READY token), and repeat-mode identity.
  python navtest_sweep.py"""
import collections
import dataclasses
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import hist_frames as H

EXPECT_MISSING = {  # NTPREV10_RESULT.md
    "2021.06.03.12.02.06_veh-35_00233_00609": ({"10290037", "210a1c9c"}, {"8615a4df", "8d90099a"}),
    "2021.06.03.17.06.58_veh-35_02943_03220": ({"da01de71"}, {"d65373ac"}),
    "2021.06.28.15.02.02_veh-38_02398_02848": ({"0536ffc8", "ea789512"}, {"09779eb4", "f4e2ec6e"}),
    "2021.06.28.16.29.11_veh-38_03263_03766": ({"e7d6dc36"}, {"e343f38a"}),
}


def main():
    nx = H.NavtestHistIndex()
    toks = nx.tokens()
    out = {"tokens": len(toks), "ready": 0, "missing": [], "dt_ms": {1: [], 2: []}, "plan_fail": 0, "swap_not_caught": 0, "rep_fail": 0, "check_fail_non_dt": 0,
           "map_recompute_mismatch": {1: 0, 2: 0}, "ego_x": {1: [], 2: []}}
    for n, (lg, t) in enumerate(toks):
        r = nx.resolve(lg, t)
        if r.status != "READY":
            out["missing"].append({"log": lg, "token": t, "slots": list(r.missing), "reason": [repr(s) for s in r.slots if isinstance(s, H.Missing)]})
            continue
        out["ready"] += 1
        for s in (1, 2):
            out["dt_ms"][s].append(r.slots[s].max_dt_us() / 1000.0)
            out["ego_x"][s].append(r.ego[s][0])
        c = H.check_frame_record(r, tol_us=H.NAVTEST_PAIR_TOL_US)          # the extractors' own bound (120 ms) must hold exactly
        out["check_fail_non_dt"] += (not c["ok"])
        out["plan_fail"] += (not nx.check_plan(r)["ok"])
        out["swap_not_caught"] += H.check_frame_record(H.swap_history_slots(r), tol_us=H.TOL_US)["ok"]
        out["rep_fail"] += (not H.check_repeat_identity(r, nx.resolve(lg, t, "repeat"))["ok"])
        # the predecessor maps, recomputed from the DB (independent of the files): basenames at +/-120 ms
        nl = nx._nl(lg)
        t0 = nl.lidar[t][0]
        for s, m in ((1, nx.m05), (2, nx.m10)):
            got = nl.nearest_images(t0 - H.OFFSETS_US[s])
            if got != [b for _, b in m[f"{lg}/{t}"]]:
                out["map_recompute_mismatch"][s] += 1
        if (n + 1) % 2000 == 0:
            print(n + 1, "tokens", flush=True)
    for s in (1, 2):
        a = np.array(out["dt_ms"][s])
        out[f"dt_ms_slot{s}"] = {"n": int(a.size), "max": float(a.max()), "p50": float(np.percentile(a, 50)), "p99": float(np.percentile(a, 99)),
                                 "n_over_60ms": int((a > 60).sum()), "n_over_50ms": int((a > 50).sum())}
        ex = np.array(out["ego_x"][s])
        out[f"ego_dx_slot{s}"] = {"median": float(np.median(ex)), "min": float(ex.min()), "max": float(ex.max())}
    del out["dt_ms"], out["ego_x"]
    got = collections.defaultdict(lambda: [set(), set()])
    for m in out["missing"]:
        for s in m["slots"]:
            got[m["log"]][s - 1].add(m["token"][:8])
    out["missing_table_matches_NTPREV10"] = {lg: [sorted(v[0]), sorted(v[1])] for lg, v in got.items()} == {lg: [sorted(a), sorted(b)] for lg, (a, b) in EXPECT_MISSING.items()}
    out["controls"] = {"ready==12134": out["ready"] == 12134, "missing==12": len(out["missing"]) == 12, "table": out["missing_table_matches_NTPREV10"],
                       "plan_fail==0": out["plan_fail"] == 0, "swap_caught_all": out["swap_not_caught"] == 0, "rep_ok": out["rep_fail"] == 0,
                       "maps_recomputed_equal": out["map_recompute_mismatch"] == {1: 0, 2: 0}, "frame_check_at_120ms": out["check_fail_non_dt"] == 0}
    out["PASS"] = all(out["controls"].values())
    json.dump(out, open(Path(__file__).with_name("NAVTEST_SWEEP.json"), "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "missing"}, indent=1, default=str))
    return 0 if out["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
