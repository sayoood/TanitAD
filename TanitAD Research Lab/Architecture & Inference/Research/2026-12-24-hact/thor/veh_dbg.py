import sys, glob, os, numpy as np
sys.path[:0] = ["/home/nvidia/r8ns/nt/r10_code", "/home/nvidia/r8ns/nt/launch_tree_r10rl_b941030da7dc/stack"]
H = "/home/nvidia/hact"; q = np.load(f"{H}/work2/drive/sample_d.npz"); f = np.load(f"{H}/work2/pack2_d.npz"); I = q["row"]; MC = sys.argv[1]
from tanitad.refs import refcv10_labeller as L
L._pdm_init("/home/nvidia/r8ns/nt/r10_code"); import navsim_pdm_targets as T; S = T._setup()
from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array
import importlib.util, torch
sp = importlib.util.spec_from_file_location("vehicle", H + "/dev6/tanitad/models/vehicle.py"); V = importlib.util.module_from_spec(sp); sp.loader.exec_module(V)
K = torch.from_numpy(f["fan"][I]); n, k = K.shape[:2]; vx = np.repeat(q["start"][:, 3], k); D = V.drive(K.reshape(-1, 8, 2), torch.from_numpy(vx), torch.from_numpy(np.repeat(f["a0"][I], k))).reshape(n, k, 8, 4).numpy(); e = np.abs(D - q["drive"])[..., :2].max((-1, -2)); i, j = np.unravel_index(e.argmax(), e.shape); print("worst", i, j, e[i, j], "start", q["start"][i].round(3)); idx = {os.path.basename(os.path.dirname(p)): p for p in glob.iglob(MC + "/*/*/*/metric_cache.pkl")}
ego = L.load_parts(idx[str(f["token"][I[i]])])[1]; vp = ego.car_footprint.vehicle_parameters; print(vp); p8 = L._W["conv"](np.asarray(f["fan"][I[i], j], np.float64)).astype(np.float32)
st = get_trajectory_as_array(transform_trajectory(Trajectory(p8, S["samp8"]), ego), S["samp"], ego.time_point)[None]; print("steering at start", ego.tire_steering_angle, "state array", st.shape)
sim = S["sim"].simulate_proposals(st, ego); tr = S["sim"]._tracker; c, s = np.cos(ego.rear_axle.heading), np.sin(ego.rear_axle.heading); r = lambda a: np.stack([c * (a[..., 0] - ego.rear_axle.x) + s * (a[..., 1] - ego.rear_axle.y), -s * (a[..., 0] - ego.rear_axle.x) + c * (a[..., 1] - ego.rear_axle.y), np.angle(np.exp(1j * (a[..., 2] - ego.rear_axle.heading)))], -1)
p = V.plan_poses(torch.from_numpy(f["fan"][I[i], j])[None]); p = torch.cat([p.new_zeros(1, 1, 3), p], 1); g = torch.arange(41, dtype=torch.float64) * .1 / .5; u = g.floor().long().clamp_max(7); ref = p[:, u] + (g - u)[None, :, None] * (p[:, u + 1] - p[:, u])
a = r(st[0]); b = ref[0].numpy(); print("reference path difference by step", np.abs(a - b).max(1).round(5)); d, h = torch.diff(ref[..., :2], dim=1), ref[..., 2]; v = (d * torch.stack([h[:, :-1].cos(), h[:, :-1].sin()], -1)).sum(-1) @ V._speed_fit().T
print("speed fit diff", np.abs(v[0].numpy() - tr._velocity_profile[0]).max(), "curvature diff", np.abs(V._curvature(V._wrap(torch.diff(h, dim=1)), v)[0].numpy() - tr._curvature_profile[0]).max()); print(tr._velocity_profile[0][:12].round(3), tr._curvature_profile[0][:12].round(4))
m = V.drive(torch.from_numpy(f["fan"][I[i], j])[None], torch.tensor([sim[0, 0, 3]]), torch.tensor([sim[0, 0, 5]]), every=1)[0].numpy(); print("step by step x,y,h,v difference"); w = np.concatenate([r(sim[0, 1:]), sim[0, 1:, 3:4]], -1); print(np.abs(w - m).max(1).round(5)); print(sim[0, :14, 3:9].round(4))
import navsim, inspect; print("navsim", navsim.__file__)
from navsim.planning.simulation.planner.pdm_planner.simulation import batch_lqr_utils as Q
dd, hh = np.diff(st[:, :, :2], axis=1), st[:, :-1, 2]; v0_, a_ = Q._fit_initial_velocity_and_acceleration_profile(dd, hh, .1, 1e-4); A = Q._generate_profile_from_initial_condition_and_derivatives(v0_, a_, .1)[0]; print("theirs again", np.abs(A - tr._velocity_profile[0]).max())
T_ = np.tril(np.full((40, 40), .01)); T_[:, 0] = .1; R_ = np.zeros((38, 40)); R_[np.arange(38), np.arange(38) + 1] = -1; R_[np.arange(38), np.arange(38) + 2] = 1; s_ = np.cos(hh[0]) * dd[0, :, 0] + np.sin(hh[0]) * dd[0, :, 1]
for nm, inv in (("pinv", np.linalg.pinv(T_.T @ T_ + 1e-4 * R_.T @ R_)), ("inv", np.linalg.inv(T_.T @ T_ + 1e-4 * R_.T @ R_))): print(nm, np.abs(T_ / .1 @ inv @ T_.T @ s_ - A).max())
print("mine", v[0].numpy()[:12].round(3)); print("s", (s_ / .1)[:12].round(3)); print("matrix", np.abs(V._speed_fit().numpy() - T_ / .1 @ np.linalg.inv(T_.T @ T_ + 1e-4 * R_.T @ R_) @ T_.T).max()); print("global against local steps", np.abs(s_ - (d * torch.stack([h[:, :-1].cos(), h[:, :-1].sin()], -1)).sum(-1)[0].numpy()).max())
