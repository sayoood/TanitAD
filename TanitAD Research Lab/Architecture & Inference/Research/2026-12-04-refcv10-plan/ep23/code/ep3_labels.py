#!/usr/bin/env python3
"""ep3_labels -- E-P3 labels (CPU, NAVSIM v1.1 venv): per-waypoint drivable / agent-occupied labels from NAVSIM's own PDM metric cache.

Candidate waypoints per token: the HUMAN future pose knots (8 poses, 0.5..4 s, NAVSIM ego frame) shifted laterally by S = {-4.5,-3,-1.5,0,1.5,3,4.5} m
(a rigid shift of each pose along its heading normal) -> 7 candidate paths x 8 waypoints = 56 queries per token.  Labels use NAVSIM's OWN scorer internals
on the 0.1 s state grid of each candidate (waypoint j <-> grid index 5(j+1)):
  drivable[q] = NOT EgoAreaIndex.NON_DRIVABLE_AREA   (the DAC rule: all 4 footprint corners inside ROADBLOCK/INTERSECTION/DRIVABLE_AREA/CARPARK polygons)
  occupied[q] = the ego footprint intersects any tracked object of the (non-reactive) observation at that time (red-light stop geometry excluded)
"""
import argparse, glob, gzip, io, json, lzma, os, pathlib, pickle, sys, time
import numpy as np
class _Unp(pickle.Unpickler):
    """navtest metric caches were pickled on Windows (pathlib.WindowsPath inside): map it to PosixPath (paths inside are never opened here)."""
    def find_class(self, module, name):
        if module == "pathlib" and name == "WindowsPath":
            return pathlib.PosixPath
        return super().find_class(module, name)
SHIFTS = np.array([-4.5, -3.0, -1.5, 0.0, 1.5, 3.0, 4.5])
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True); ap.add_argument("--tokens-file", required=True); ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--refe-dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.refe_dir)
    import navsim_pdm_targets as PT
    S = PT._setup()
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import EgoAreaIndex
    toks = json.load(open(a.tokens_file))["tokens"]
    doc = json.load(gzip.open(a.inputs, "rt", encoding="utf-8"))["tokens"]
    idx = {}
    for p in glob.glob(os.path.join(a.cache_dir, "**", "metric_cache.pkl"), recursive=True):
        idx[os.path.basename(os.path.dirname(p))] = p
    U = len(toks); NQ = 8 * len(SHIFTS)
    qxy = np.zeros((U, NQ, 2), np.float32); qh = np.zeros((U, NQ), np.float32); qt = np.zeros((U, NQ), np.float32)
    ydrv = np.zeros((U, NQ), np.uint8); yocc = np.zeros((U, NQ), np.uint8); ok = np.zeros(U, bool)
    sc = S["scorer"]; t0 = time.time(); nfail = 0
    for u, t in enumerate(toks):
        try:
            data = open(idx[t], "rb").read()
            if data[:6] == b"\xfd7zXZ\x00":
                data = lzma.decompress(data)
            mc = _Unp(io.BytesIO(data)).load()
            ego, obs, cl, lanes, dam = mc.ego_state, mc.observation, mc.centerline, list(mc.route_lane_ids), mc.drivable_area_map
            hum = np.asarray(doc[t]["human_future_poses"], np.float64)            # [8,3] x,y,heading (NAVSIM ego frame)
            assert hum.shape == (8, 3), hum.shape
            plans = []
            for s in SHIFTS:
                p = hum.copy(); p[:, 0] += -np.sin(hum[:, 2]) * s; p[:, 1] += np.cos(hum[:, 2]) * s; plans.append(p)
            states = np.stack([get_trajectory_as_array(transform_trajectory(Trajectory(p.astype(np.float32), S["samp8"]), ego), S["samp"], ego.time_point) for p in plans], 0)
            sc._reset(states, obs, cl, lanes, dam)
            sc._calculate_ego_area()
            nd = sc._ego_areas[:, :, EgoAreaIndex.NON_DRIVABLE_AREA]               # [7,41]
            for k in range(len(SHIFTS)):
                for j in range(8):
                    q = k * 8 + j; ti = 5 * (j + 1)
                    qxy[u, q] = plans[k][j, :2]; qh[u, q] = plans[k][j, 2]; qt[u, q] = 0.5 * (j + 1); ydrv[u, q] = 0 if nd[k, ti] else 1
            for ti in sorted({5 * (j + 1) for j in range(8)}):
                inter = obs[ti].query(sc._ego_polygons[:, ti], predicate="intersects")
                if len(inter) == 0 or len(inter[0]) == 0:
                    continue
                for pi, gi in zip(inter[0], inter[1]):
                    if obs.red_light_token in obs[ti].tokens[gi]:
                        continue
                    yocc[u, pi * 8 + (ti // 5 - 1)] = 1
            ok[u] = True
        except Exception as e:  # noqa: BLE001
            nfail += 1
            if nfail <= 5:
                print("ZZLABELFAIL", t, type(e).__name__, str(e)[:200], flush=True)
        if (u + 1) % 500 == 0:
            print(f"  {u+1}/{U} fail={nfail} {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(a.out, tokens=np.array(toks), qxy=qxy, qh=qh, qt=qt, y_drivable=ydrv, y_occupied=yocc, ok=ok, shifts=SHIFTS)
    print("ZZLABELS", json.dumps({"n_tokens": U, "n_ok": int(ok.sum()), "drivable_pos_rate": float(ydrv[ok].mean()), "occupied_pos_rate": float(yocc[ok].mean())}), flush=True)
main()
