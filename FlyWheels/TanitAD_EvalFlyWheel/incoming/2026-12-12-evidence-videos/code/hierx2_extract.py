"""hierx2_extract.py -- MM 4a3d05 2026-12-21: check the second diagnostic R10-H export (fan, objects, BEV map, goal tokens, behaviours; seed 0,
276 clip scenes) against the SEALED navtest roll, test the map orientation on data, then index the per-scene outputs for the reel.

Checks: (1) the re-rolled plan knots and goal point EQUAL the sealed roll's rows (seed 0); (2) the emitted plan IS the fan candidate at sel_idx
(anchor_traj[0, sel_idx] == knots); (3) MAP ORIENTATION, decided on data, not assumed: the share of the logged human path (0.5..4 s) that lands on a
drivable code {1 drivable, 2 lane, 3 crosswalk, 4 arrow, 6 hatched} under col j -> y = -30 + (j + .5) * .1 (col 0 = right, the spec's INFERRED
reading) vs the mirrored reading; restricted to lift-valid cells.
Outputs: ../data/hierx2_check.json (aggregates, no scene ids: may be landed), ../data/hierx2_local.json (token -> side index + small outputs; dev box only).
"""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms as A  # noqa: E402

HX = Path("C:/Users/Admin/r10hread_1220/hierx/pull2")
SEALED = Path(A.ARMS["R10H"]["seam"]).parent
WANT = json.load(open("C:/Users/Admin/r10hread_1220/hierx/clip_tokens.json"))["tokens"]
GOALS22 = ("FOLLOW_LANE", "TURN_L", "TURN_R", "YIELD_FOR_TURN_L", "YIELD_FOR_TURN_R", "YIELD", "STOP_POINT", "SPEED_BAND", "CORRIDOR_OFFSET",
           "EVADE_IN_CORRIDOR", "OVERTAKE_VEHICLE", "MERGE", "GAP_TARGET", "REACT_ON_ONCOMING", "TAKE_EXIT_L", "TAKE_EXIT_R", "TRAFFIC_LIGHT_REACT",
           "TRAFFIC_LIGHT_REACT_RED", "TRAFFIC_LIGHT_REACT_GREEN", "TRAFFIC_LIGHT_REACT_YELLOW", "LANE_CHANGE_L", "LANE_CHANGE_R")
LAT8 = ("LANE_KEEP", "LANE_CHANGE_L", "LANE_CHANGE_R", "ABORT_LC", "NUDGE_L", "NUDGE_R", "TURN_L", "TURN_R")
LON8 = ("FOLLOW", "CRUISE", "YIELD_MERGE", "BRAKE_TO", "CREEP", "HOLD", "ADAPT_SPEED_FOR_CURVE", "ACCELERATE")
DRIVABLE = (1, 2, 3, 4, 6)


def lift_fine(lv):
    """0.25 m lift-valid [400, 240] -> 0.1 m [1000, 600], exactly as map_head_hires.lift_valid_to_fine (nearest-exact, factor 2.5)."""
    assert lv.shape == (400, 240), lv.shape
    ir = np.floor((np.arange(1000) + 0.5) * 0.4).astype(int)
    ic = np.floor((np.arange(600) + 0.5) * 0.4).astype(int)
    return lv[ir][:, ic]


def rows(p, keep):
    out = {}
    with open(p, encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            if r["token"] in keep:
                out[r["token"]] = r
    return out


keep = set(WANT)
hx, se = rows(HX / "rows_R8_LEGAL.jsonl", keep), rows(SEALED / "rows_R8_LEGAL.jsonl", keep)
assert set(hx) == keep and set(se) == keep
inp = json.load(gzip.open(A.INP, "rt", encoding="utf-8"))["tokens"]
dk = dg = dfan = 0.0
on = {"spec": [0, 0], "mirror": [0, 0]}
on_all = [0, 0]
ndet, nagent, cls_c, goal_pos, lat_c, lon_c, map_frac = [], [], Counter(), Counter(), Counter(), Counter(), Counter()
loc = {}
sel_c, sel_kind, sel_lat, sel_lon = Counter(), Counter(), Counter(), Counter()
for t in WANT:
    r, s = hx[t], se[t]
    dk = max(dk, float(np.max(np.abs(np.asarray(r["knots"]) - np.asarray(s["knots"])))))
    dg = max(dg, float(np.max(np.abs(np.asarray(r["diag"]["r10_tgp_mu"]) - np.asarray(s["diag"]["r10_tgp_mu"])))))
    i = int(r["diag"]["hx_idx"])
    z = np.load(HX / "hx_side" / f"hx_{i:05d}.npz")
    fan, sel = z["anchor_traj"][0], int(z["sel_idx"][0])
    dfan = max(dfan, float(np.max(np.abs(fan[sel] - np.asarray(r["knots"])))))
    sel_c[sel] += 1
    sel_kind[("base", "allocated")[int(z["r8_kind"].reshape(-1)[sel])]] += 1
    sel_lat[("LANE_KEEP", "TURN_L", "TURN_R")[int(z["r8_lat3"][0][sel])]] += 1
    sel_lon[("FOLLOW", "CRUISE", "BRAKE_TO", "CREEP", "HOLD", "ACCELERATE")[int(z["r8_lon6"][0][sel])]] += 1
    code, lv = z["map_code"], z["map_lift_valid"]
    lvf = lift_fine(lv)
    h = np.asarray(inp[t]["human_future_poses"], np.float64)[:, :2]
    for x, y in h:
        a0, j0 = int(x / 0.1), int((y + 30.0) / 0.1)
        if 0 <= a0 < 1000 and 0 <= j0 < 600:
            on_all[1] += 1
            on_all[0] += int(code[a0, j0] in DRIVABLE)
        a = int(x / 0.1)
        for nm, j in (("spec", int((y + 30.0) / 0.1)), ("mirror", int((30.0 - y) / 0.1))):
            if 0 <= a < 1000 and 0 <= j < 600 and lvf[a, j]:
                on[nm][1] += 1
                on[nm][0] += int(code[a, j] in DRIVABLE)
    m = z["box_presence"] >= 0.5
    ndet.append(int(m.sum()))
    nagent.append(int((z["agent_presence"] >= 0.5).sum()))
    cls_c.update(int(c) for c in z["box_cls"][m])
    gl = 1 / (1 + np.exp(-np.asarray(r["diag"]["hx_tacv6_goal_logits"])))
    goal_pos.update(GOALS22[k] for k in np.where(gl >= 0.5)[0])
    lat_c[LAT8[int(np.argmax(r["diag"]["hx_tacv6_lat_logits"]))]] += 1
    lon_c[LON8[int(np.argmax(r["diag"]["hx_tacv6_lon_logits"]))]] += 1
    vals, cnt = np.unique(code[lvf], return_counts=True)
    map_frac.update({int(v): int(c) for v, c in zip(vals, cnt)})
    loc[t] = {"hx_idx": i, **{k: r["diag"][k] for k in r["diag"] if k.startswith("hx_")}}
tot = sum(map_frac.values())
chk = {"n_scenes": len(WANT), "seed": 0,
       "plans_equal_sealed": {"max_abs_diff_knots_m": dk, "max_abs_diff_tgp_m": dg},
       "plan_is_fan_candidate_at_sel_idx": {"max_abs_diff_m": dfan},
       "map_orientation_test": {k: {"human_points_on_drivable": v[0], "human_points_scored": v[1], "share": round(v[0] / max(v[1], 1), 4)} for k, v in on.items()},
       "map_orientation_spec_all_cells_no_mask": {"human_points_on_drivable": on_all[0], "human_points_scored": on_all[1], "share": round(on_all[0] / max(on_all[1], 1), 4)},
       "detections_per_scene_box3d_presence_ge_0.5": {"median": float(np.median(ndet)), "max": int(np.max(ndet))},
       "detections_per_scene_agent2d_presence_ge_0.5": {"median": float(np.median(nagent)), "max": int(np.max(nagent))},
       "box3d_class_counts": {str(k): v for k, v in sorted(cls_c.items())},
       "goal_tokens_on_sigmoid_ge_0.5_scene_counts": dict(goal_pos),
       "tacv6_lat_argmax_counts": dict(lat_c), "tacv6_lon_argmax_counts": dict(lon_c),
       "selected_candidate": {"kind": dict(sel_kind), "n_distinct_fan_indices": len(sel_c), "top2_share": round(sum(v for _, v in sel_c.most_common(2)) / len(WANT), 4),
                              "lat3_tag": dict(sel_lat), "lon6_tag": dict(sel_lon),
                              "note": "fan indices are per-scene slots whose behaviour tags change from scene to scene; a repeated index is not a repeated trajectory"},
       "map_code_share_in_lift_valid": {str(k): round(v / tot, 4) for k, v in sorted(map_frac.items())},
       "map_code_cells_in_lift_valid": {str(k): int(v) for k, v in sorted(map_frac.items())}, "lift_valid_cells": int(tot),
       "lift_valid_upsample": "map_head_hires.lift_valid_to_fine rule (nearest-exact x2.5); the reel before 2026-12-21 evening used x5 + crop (wrong)",
       "source": "diagnostic re-roll 2 of R10-H s0 EMA 21,837 on Thor (r10h_hierx2.py), sealed bridge argv, 276 clip scenes, seed 0, 2026-12-21"}
D = Path(__file__).resolve().parent.parent / "data"
(D / "hierx2_check.json").write_text(json.dumps(chk, indent=1), encoding="utf-8")
(D / "hierx2_local.json").write_text(json.dumps(loc), encoding="utf-8")
print(json.dumps(chk, indent=1))
