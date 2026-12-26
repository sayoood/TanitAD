# ROUTE_PROBE (2026-12-03, build/diagnosis agent; MEASURED, RTX 4060, torch 2.7.1+cu128, driverl-eval venv, fp32, TF32 off unless stated)
Data: ROUTE_PROBE.json. Script that produced it: route_probe_v3_ran.py (current route_probe.py = same + two next-step rungs, NOT yet run). Tokens: "first" = first 20 parent tokens of the sorted pool (all in log 02079_02176); "spread" = 24 parent tokens round-robin over the 3 logs that hold the parent tokens of the first 300 (the first 300 contain only 3 parent logs).
Code identity: model.py / ckpt_io.py / calib_table.py sha-identical between the sh_dump tip, the L2 tip and _parent; planner and trainer state dicts identical (max diff 0.0).

| rung (median max|dlogit| vs cache, agg32 agreement) | first-20 | spread-24 |
|---|---|---|
| R0 planner full forward (yaw shim, cached ego/cmd, per-log calib), TF32 off | 0.0024, 1.00 | 0.0037, 1.00 |
| **R0 same, cudnn TF32 ON (torch default)** | **0.0000 (exact), 1.00** | **0.0000 (exact), 1.00** |
| R1 trainer route (l2_common.trunk_visual_ctx + score_trajectories), TF32 off, b1 | 0.0016 | 0.0025 |
| R2 R1 + planner calib / R3 + planner image / R4 + planner model instance / R4b frozen / R6 all planner inputs on planner instance | = R1 exactly | = R1 exactly |

Findings
1. The cache is reproduced BIT-EXACT (0.0) by the planner route only with cudnn TF32 on (the planner process default). With TF32 off the planner route itself is 0.0024-0.0037 off the cache. So the cache carries TF32 conv numerics, and any fp32/TF32-off route is a few 1e-3 away by construction.
2. Calibration (planner per-log from the nuPlan DB vs table): max abs diff 0.0 on all tokens; planner calib is per LOG (cached by log) and cannot vary within a log. Planner image tensor vs FrameReader tensor: max abs diff 0.0. Model instance (planner vs VT-style frozen load) and requires_grad: no effect (R4, R4b, R6 identical to R1). So calib, image, and model instance are NOT the cause.
3. My trainer-route R1 gives median 0.0016 / 0.0025 (agreement 1.0), NOT the 0.0122 that l2_repro measured on 300 tokens. I could not reproduce 0.0122 on these 44 tokens (3 logs). Either the l2_repro token set differs in behaviour from mine (later tokens/other conditions) or l2_repro's own path differs from my R1 in something not yet isolated. This is the open item; the swap ladder as specified found no closing swap among R2/R3/R4 (all identical to R1), because the gap is not on this token set.
4. R5 (trainer instance, full forward without the yaw shim) is 3.6 / 1.2 off: expected, the shim sets ego[4]; not a model-instance effect (R0 with the shim on the planner instance is ~0).

NEXT STEP (not run: MM commit window until 07:00Z; needs ~9.3 GB commit + GPU lock; run via cgate 9000 3600): `python route_probe.py --n 20 --n-spread 24 --out ...` now also records R1_tf32on (trainer route, TF32 on, same process as R0) and R7 = l2_repro.score_tokens verbatim (batch 4 TF32 on; batch 1 TF32 off) on the same tokens. If R7 ~0.002 -> l2_repro's 0.0122 comes from its token set (then rerun on its exact 300 and bisect by token); if R7 ~0.012 -> a difference inside l2_repro/make_get_inputs vs my R1 (bisect those lines). Expectation from finding 1: R1_tf32on should approach ~0.
