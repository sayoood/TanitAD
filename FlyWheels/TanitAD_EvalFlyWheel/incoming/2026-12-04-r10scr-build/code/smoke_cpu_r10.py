"""R10-SCR CPU smoke (dev box, CUDA_VISIBLE_DEVICES=-1). NO NAVSIM v1.1 and NO navtrain tokens exist on this box (the dev-box navsim venv is v2:
WeightedMetricIndex has no COMFORTABLE), so the REAL PDM label cost is NOT measured here; it is INHERITED (1.17 cpu-s/token, pod, score_s0.out via the
L7-NS-4 card). What IS measured: the real model's forward/backward with the lever on, the real compute_losses_v3 term, the spline conversion the
labeller runs per candidate, the heads' cost at batch 16 x 149, and the worker-pool round trip with the synthetic control backend.
usage: python smoke_cpu_r10.py <stack_dir> <bridge.py>"""
import importlib.util, json, sys, time
from argparse import Namespace
import numpy as np, torch
stack, bridge_py = sys.argv[1], sys.argv[2]
for p in (stack, stack + "/scripts", stack + "/tests"):
    sys.path.insert(0, p)
import _refcv8_rig as R
from tanitad.refs import refcv10_scorer as S, refcv10_labeller as LAB
res = {"device": "cpu", "torch": torch.__version__, "threads": torch.get_num_threads()}
A2 = dict(n_alloc=32, alloc_top_k=4, alloc_min_each=2, alloc_emit=True, emit_start=1000, lat_prior_dropout=0.3, cond_dropout=0.15, w_cons=0.05,
          w_sat=0.1, w_alloc_l1=1.0, w_listwise=0.0, w_subscore=0.5, speed_input="label", v9_cons=True, w_v9_cons=0.05)
T = R.trainer()
cfg, m = R.build(T, True, seed=0, vmax=True, **A2)
m.core.decoder.r8_emit_live = True
args = Namespace(online_pdm_scorer=True, w_r10_scorer=1.0, r10_scorer_hidden=256, r10_label_backend="synthetic", seed=0, refcv8=True)
S.attach(m, args)
res["r10_params"] = sum(p.numel() for p in m.core.decoder.r10_scr.parameters())
# (1) the REAL compute_losses_v3 with the lever on, a real (synthetic-corpus) batch
eps = T._synth_episodes(2, cfg.core, seed=0)
ds = T.V3Dataset(eps, window=cfg.core.window, max_horizon=20, channels=cfg.core.encoder.in_channels)
batch = torch.utils.data.default_collate([ds[0], ds[1]])
ph = R.batch(cfg, b=2)["pose_hist"].clone()
v0 = batch["pose_last"][:, 3].reshape(-1).to(torch.float32)
ph[:, :, 3] = v0[:, None]; ph[:, :, 0] = v0[:, None] * 0.1 * torch.arange(ph.shape[1], dtype=torch.float32)[None]
batch.update(pose_hist=ph, nav_cmd=torch.tensor([1, 2]), nav_valid=torch.tensor([True, True]), v_max_ms=torch.tensor([13.9, 27.8]), v_max_valid=torch.ones(2))
m._w_goal_point = m._w_tac_goal = 0.0; m._tac_goal_pos_weight = m._tac_goal_class_mask = None
m._r10_labeller = LAB.OnlineLabeller(backend="synthetic", workers=2, n_cand=0)
m._r10_resolver = lambda sid: {"log_name": "l", "token": str(sid), "path": None}
m._w_r10 = 1.0
m.train()
try:
    L = T.compute_losses_v3(m, batch, "cpu", log_metrics=True)
    keys = {k: float(v) for k, v in L.items() if k.startswith("r10_") and np.ndim(v.detach().numpy() if torch.is_tensor(v) else v) == 0}
    res["compute_losses_v3"] = {"ok": True, "has_episode_id": "episode_id" in batch, "loss": float(L["loss"]), "r10_keys": keys}
    L["loss"].backward()
    g = {n: float(p.grad.abs().sum()) for n, p in m.named_parameters() if n.startswith("core.decoder.r10_scr") and p.grad is not None}
    res["compute_losses_v3"]["r10_grad_abs_sums"] = g
    res["compute_losses_v3"]["all_head_grads_nonzero"] = len(g) == 6 and all(v > 0 for v in g.values())
except BaseException as e:                                              # noqa: BLE001
    res["compute_losses_v3"] = {"ok": False, "note": "NOT RUN on this rig: the refcv8 rig builds tac_vocab v7.0 while the CI synthetic corpus labels are kin3, so compute_losses_v3 refuses before the r10 hook (a rig fact). The r10 hop is exercised by scorer_loss on the real model in tests/test_r10_scorer.py; compute_losses_v3 reaches it only in G-LIVE on Thor.", "err": f"{type(e).__name__}: {str(e)[:400]}"}
m._r10_labeller.close()
# (2) the per-candidate conversion the labeller runs (real knots_to_navsim, scipy CubicSpline), batch 16 x 149
spec = importlib.util.spec_from_file_location("bridge_fh", bridge_py); br = importlib.util.module_from_spec(spec); sys.modules["bridge_fh"] = br; spec.loader.exec_module(br)
rng = np.random.default_rng(0)
fan = np.cumsum(rng.normal(1.5, 0.3, (16, 149, 8, 2)), axis=2)
t0 = time.perf_counter(); c0 = time.process_time()
for b in range(16):
    for n in range(149):
        br.knots_to_navsim(fan[b, n])
res["conversion_16x149"] = {"wall_s": round(time.perf_counter() - t0, 3), "cpu_s": round(time.process_time() - c0, 3), "per_candidate_ms": round(1000 * (time.perf_counter() - t0) / (16 * 149), 4)}
# (3) heads fwd+bwd at batch 16 x 149 (d_q 256 stands in for A1's decoder width; CPU time is an UPPER bound for the GPU/Thor cost)
heads = S.PdmTermHeads(256, hidden=256)
q = torch.randn(16, 149, 256, requires_grad=True); phi = torch.randn(16, 149, 17); x = torch.randn(16, 149, 8, 2)
t0 = time.perf_counter()
for _ in range(3):
    lg = heads(q, phi, x); l, _t = S.scorer_bce(lg, torch.rand(16, 149, 5), torch.ones(16)); l.backward()
res["heads_fwd_bwd_16x149_cpu_s"] = round((time.perf_counter() - t0) / 3, 4)
# (4) the worker-pool round trip, synthetic control backend, 8 workers, batch 16 x 149
Lb = LAB.OnlineLabeller(backend="synthetic", workers=8, n_cand=0)
Lb.label([{}] * 16, fan)                                                 # warm
t0 = time.perf_counter()
for _ in range(5):
    Lb.label([{}] * 16, fan)
res["pool_roundtrip_synthetic_16x149_wall_s"] = round((time.perf_counter() - t0) / 5, 4)
Lb.close()
# (5) the Thor estimate (INHERITED label cost)
PDM_CPU_S_PER_TOKEN = 1.17                                                # INHERITED: pod, score_s0.out, via the L7-NS-4 card
conv_s = res["conversion_16x149"]["cpu_s"]
for workers in (8, 6, 12):
    lab_wall = (16 * PDM_CPU_S_PER_TOKEN + conv_s) / workers
    res[f"thor_estimate_workers{workers}"] = {"label_wall_s_per_step": round(lab_wall, 2), "s_per_step": round(9.146 + lab_wall, 2),
                                             "arm_hours_12478_steps": round((9.146 + lab_wall) * 12478 / 3600, 1)}
print(json.dumps(res, indent=1))
