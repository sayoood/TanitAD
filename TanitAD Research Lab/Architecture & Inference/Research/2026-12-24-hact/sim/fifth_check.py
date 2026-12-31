"""How much the added fifth second changes true scores: real scenes (which have the recorded one) scored twice with the same 149 plans, with the recorded frames and with sim_logs.fifth() in their place. fifth_check.py PART PARTS SCENES -> rows on stdout as JSON (navsim venv, CPU)"""
import json, os, pickle, sys
import numpy as np
k, K, NS = map(int, sys.argv[1:]); sys.path[:0] = ["/home/nvidia/hact/sim", "/home/nvidia/hact/tree_1b5ed2857ee7/stack/scripts", os.environ["R10RL_IN_PDM_CODE_DIR"], "/home/nvidia/navsim-thor/src/navsim-v11"]
os.environ.update(NUPLAN_MAP_VERSION="nuplan-maps-v1.0", NUPLAN_MAPS_ROOT="/home/nvidia/r8ns/navtrain/nsdata/maps")
import sim_logs as S, navsim_pdm_targets as T
from hact2_data import spline
from pathlib import Path
from navsim.common.dataclasses import Scene, SensorConfig
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
z = np.load("/home/nvidia/hact/work2/pack2_x.npz"); rng = np.random.default_rng(5); q = np.sort(rng.choice(len(z["token"]), NS, replace=False))[k::K]; M = spline()[:8]; fan, tok, log, ter = z["fan"][q], z["token"][q], z["log"][q], z["terms"][q]; R = "/home/nvidia/r8ns/navtrain/navsim_logs/trainval/"; C = {}
def plans(f):
    xy = M @ f.astype(float); d = np.diff(np.concatenate([np.zeros_like(xy[:, :1]), xy], 1), axis=1); h = np.arctan2(d[..., 1], d[..., 0]); go = np.hypot(d[..., 0], d[..., 1]) > 0.05
    for j in range(8): h[:, j] = np.where(go[:, j], h[:, j], h[:, j - 1] if j else 0.0)
    return np.concatenate([xy, h[..., None]], -1)
def score(fr, p):
    sc = Scene.from_scene_dict_list(fr, Path("/none"), num_history_frames=4, num_future_frames=10, sensor_config=SensorConfig.build_no_sensors()); r = T.score_plans(T.metric_cache_parts(NavSimScenario(sc, map_root=os.environ["NUPLAN_MAPS_ROOT"], map_version="nuplan-maps-v1.0")), p); return r
for i in range(len(q)):
    if log[i] not in C: C.clear(); C[log[i]] = pickle.load(open(R + str(log[i]) + ".pkl", "rb"))
    L = C[log[i]]; at = {f["token"]: n for n, f in enumerate(L)}[str(tok[i])]; w = L[at - 3:at + 11]; p = plans(fan[i])
    a, b = score(w, p), score(w[:12] + S.fifth(w[:12]), p)
    if i == 0 and k == 0: print("KEYS", {n: np.shape(v) for n, v in a.items()} if isinstance(a, dict) else type(a), file=sys.stderr)
    print(json.dumps({"tok": str(tok[i]), "A": {n: np.asarray(v, float).round(4).tolist() for n, v in a.items() if np.shape(v) == (149,)}, "B": {n: np.asarray(v, float).round(4).tolist() for n, v in b.items() if np.shape(v) == (149,)}, "old": ter[i].round(4).tolist()}), flush=True)
