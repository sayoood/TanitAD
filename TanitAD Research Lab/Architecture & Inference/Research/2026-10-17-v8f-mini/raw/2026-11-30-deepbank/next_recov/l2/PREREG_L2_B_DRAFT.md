# PREREG DRAFT: L2 option B, a speed-change head after the prior (H-ST-L2B-1, MM, 2026-12-08)

DRAFT, NOT FROZEN. It freezes only after the PI answers `PI_CARD_L2.md` (B-h or B-v) and before any build output, training, rollout or
statistic. Until then nothing in it binds. The parts marked [INPUT] depend on that answer; everything else is shared.

## Why (MEASURED; registry rows H-ST-DOSE-1, H-ST-PRIORSPLIT-1, H-ST-L2PROBE-1, H-ST-L2ATTR-1)
* D1: DOSE-NO-EFFECT on the aged along excess (-0.542 m [-0.828, -0.285]); its trainfit secondary is UNRESOLVED (-2.549 m against
  E(T6) 12.48 m). Every committed meaning leads here.
* The plan's speed carry is the frozen prior's (beta_prior 0.954); O's residual corrects none of it (G_O -0.001 [-0.004, 0.001]).
* h, O's read, carries the logged 6 s speed change beyond own kinematics (dR2 0.308). The mean scene summary carries nothing linear
  (dR2 -0.033 [-0.105, 0.038]); the speed band carries the only separated unique share (+0.057).

## Mechanism
`plan[..., 0] += dv_hat[:, None] * t60[None]` in `V8FMini.run_o` after `upsample_prior(p30) + res`, t60 = 0.1 x (1 ... 60) s; `p30`
returned unchanged. dv_hat comes from a new head [INPUT]:
* **B-h:** a 2-layer MLP on h (`read_o(...).flatten(1)`, detached from nothing: the plan loss reaches read_o through it).
* **B-v:** the same MLP on the mean of the valid adapted scene tokens of frame `last_o` (the read of `_level`, v8f_mini.py:908-915),
  under the level head's vision-only static and dynamic guards.
The last Linear is zero-initialised and the head is built last, so the step-0 plan is bit-identical to the head-off model.
No new label and no new loss term.

## Reachability, before any arm (each must pass; any failure is a launch blocker)
R1 `grad_abs_sum` of the head's last weight > 0 after one step on a real batch, with a control on the same batch and loss mask
all false that reads exactly 0.0. R2 a mutant deleting the add line makes R1 and R3 go RED. R3 with the last bias set to 1.0 m/s the
plan's x at t = 6 s moves by 6.0 m (+-1e-4) relative to the head-off plan, and y does not move. R4 step-0 `traj60`, `traj30` and
`out["p10"]` are bit-identical to the head-off model on a fixed batch and seed. R5 `--along-head` (default off) is named in the argv
of record, and the launch gate's G-DVB refuses the head built but undeclared or declared but unbuilt, with a deliberate-regression
arm. R6 a launch-gate PASS token bound to the commit, argv and data manifests.

## Arms
`L2B_sK` (K = 0, 1): init T6_sK, 3,000 steps, `--along-head on`; `L2C_sK`: the same argv with the head off (matched continuation).
The rest of the argv of record [TO FIX FROM SOURCE AT FREEZE]: T6's deep bank, ticks 1, 2, 3, its labels as T6 trained them, its
dagger p, tree `tree_recov` plus the build commit. A comparison against T6 itself would mix the head with 3,000 extra steps.

## Primary
`D_B = mean_w (along_excess_w(L2B) - along_excess_w(L2C))`, aged P30, readout K, own-pose cells, paired by (seed, window), seeds pooled,
episode-cluster bootstrap over 141 episodes, B 2000, rng 0. Floor F = 0.248 m.

| name | condition |
|---|---|
| B-LOWERS | upper CI < -1.0 m, AND D_B < -F, AND both per-seed D below 0 |
| B-NO-EFFECT | the whole CI inside (-1.0, +1.0) m |
| B-RAISES | lower CI > +1.0 m |
| UNRESOLVED | otherwise |
| BLOCKED | a control fails |

## Blind reads (zero training; reported with every name; they decide what a B-LOWERS may be called)
* Camera-blind: L2B evaluated with the camera features shuffled across windows (rng 3), all else unchanged. `S_cam` = the share of
  D_B lost.
* Band-blind: L2B evaluated with the speed band shuffled across clips (rng 4). `S_band` = the share of D_B lost.
* A B-LOWERS is reported as camera-carried only if S_cam lower CI > 0.5; if S_band lower CI > 0.5 the card says the gain rides on
  the future-derived band (PI 2026-10-27), and it is never reported as vision.

## Controls, beside, guard
C1 L2C reproduces T6's aged along excess within F. C2 the head's added along term is exactly 0.0 on L2C. C3 the zero-init identity
R4 replayed on the trained tree. C4 the rollouts' window keys equal T6's. Beside: the four families L2B - L2C, aged and fresh,
STRATEGIC in full; the route read (v_own, v_cam, v_scene); beta on dv*t_k. Fresh guard: every separated-worse fresh cell is listed.

## Stated guess (HYPOTHESIS, written now)
B-h: D_B between -0.5 and -2.5 m, with S_band above S_cam. B-v: D_B between 0 and -1.0 m.

## Cost (ESTIMATED from T9: 1,320 s and 1,162 s per 3,000-step arm)
About 1.5 dev-box GPU-h for 4 arms plus 2 smokes; CPU: 8 rollouts, 4 replays, 4 blind replays and the read, about 6-10 h under the
memory gate.
