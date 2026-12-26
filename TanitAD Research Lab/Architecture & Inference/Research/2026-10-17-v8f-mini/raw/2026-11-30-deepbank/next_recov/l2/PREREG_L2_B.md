# PREREG: L2 option B-h, a speed-change head after the prior (H-ST-L2B-1, MM, frozen 2026-12-08)

Frozen before any L2B training, rollout or statistic. PI go 2026-12-08 ("Yes build L2") on `PI_CARD_L2.md`, option B-h (the head reads
h, O's read). Draft: `PREREG_L2_B_DRAFT.md`; every change from it is listed at the end.

## Why (MEASURED; registry rows H-ST-DOSE-1, H-ST-PRIORSPLIT-1, H-ST-L2PROBE-1, H-ST-L2ATTR-1)
* D1: DOSE-NO-EFFECT on the aged along excess (-0.542 m [-0.828, -0.285]); trainfit secondary UNRESOLVED (-2.549 m vs E(T6) 12.48 m).
* The plan's speed carry is the frozen prior's (beta_prior 0.954); O's residual corrects none of it (G_O -0.001 [-0.004, 0.001]).
* h carries the logged 6 s speed change beyond own kinematics (dR2 0.308). The scene mean carries nothing linear (dR2 -0.033
  [-0.105, 0.038]); the speed band carries the only separated unique share (+0.057). The band is future-derived (the ego's own max
  speed ahead); the PI kept it as an input on 2026-10-27 with a camera-blind control and an ego-only floor binding.

## Mechanism (built: tree `tree_l2b` = `tree_recov` + `kit10/patch_l2b.py`)
`V8FMini.run_o`: `plan = upsample_prior(p30) + res; plan = plan + (dv_hat * t, 0)` with `dv_hat = along_head(h)` (m/s), `along_head` =
MLP(fl, d, 1) on h = `read_o(cond, sc, pad).flatten(1)`, t = 0.1 ... 6.0 s; `p30` returned unchanged. The last Linear is
zero-initialised and the head is built last inside a forked CPU RNG (seed 20261208), so the step-0 plan and the global RNG stream equal
the head-off model's. No label and no loss term of its own: the plan loss trains it. The shift is linear in t through the origin, so its
second difference is 0 and `accel_term` (w_acc 49.7 in the argv) does not see it. No HACC map is set in the T1 rollouts, so the full
shift reaches the executed plan. Files: `stack/tanitad/models/v8f_mini.py` sha256 `976803ae...`, `stack/scripts/v8f_mini_train.py`
`1a815f22...`; flag `--along-head {off,on}`, default off.

## Reachability (each must pass before a launch; any failure is a launch blocker)
* R1 the BUILT loss gives the zero-init last layer a gradient > 0 on the real probe batch; controls (head woken): the y-axis plan sum
  gives the head exactly 0.0, the frozen prior exactly 0.0. In the trainer's selfcheck (`along_head_probe`, G-LIVE) and in
  `stack/tests/test_v8f_along_head.py`.
* R2 mutants go RED: run_o's add line deleted; the shift put on y; the last layer not zero-initialised.
* R3 a last bias of 1.0 m/s moves the plan's x by t (6.0 m at 6 s, to 1e-4), y and p10 by exactly 0.0.
* R4 head off builds nothing; head on at step 0 equals head off bit for bit (state dict, traj60, traj30, p10, loss terms); the global
  RNG stream after the build is unchanged.
* R5 G-DVB refuses a head declared and not built, built and not declared, and a non-zero last layer at a fresh start.
* R6 a launch-gate PASS token bound to the commit, argv and data manifests, minted by the kit's checker, never by hand; G-EVAL,
  G-CKPT and G-SUITE re-run on `tree_l2b` (the tree changed, so tree_recov's records do not carry over).
MEASURED at freeze (CPU, synthetic world): `test_v8f_along_head.py` 13 passed (R1-R5, end to end through `main` with `--init-ckpt`,
the checkpoint rebuilds the identical model through `V8FMiniConfig(**ck["cfg"])`).

## Arms (argv of record fixed from source)
`L2B_sK` (K = 0, 1) = `T6_sK`'s argv of record (`C:/Users/Admin/lever3/runs/T6_sK/argv.json`) with exactly two changes: `--out` ->
`C:/Users/Admin/lever3/runs/L2B_sK/train`, and `--along-head on` appended. So: init UE_sK, 3,000 steps, lr 1e-4, warmup 100, dagger p
0.1 on T6's deep bank (ticks 1, 2, 3, readout causal_g1x, kappa 0.2), w_acc 49.6969, the same seed, union and data. Tree `tree_l2b`.
Control: `T6_sK` itself (banked dumps `deepbank/read/out/t1`, replay records `next_recov/replay/REC_T6_s*.npz`), as in PREREG_DOSE.
T6 is UE + the same 3,000 steps, so L2B - T6 isolates the head. The draft's L2C arm (a continuation from T6) is not run.

## Primary
`D_B = mean_w (along_excess_w(L2B) - along_excess_w(T6))`, aged P30, readout K, own-pose cells, paired by (seed, window), seeds
pooled, episode-cluster bootstrap over the 141 episodes, B 2000, rng 0, 95 % percentile. Floor F = 0.248 m. Tier T1-kin/hb0.2. The
interval answers the episode question; F is the T6 training-seed spread.

| name | condition |
|---|---|
| B-LOWERS | upper CI < -1.0 m, AND D_B < -F, AND both per-seed D below 0 |
| B-NO-EFFECT | the whole CI inside (-1.0, +1.0) m |
| B-RAISES | lower CI > +1.0 m |
| UNRESOLVED | otherwise |
| BLOCKED | a control fails |

## Blind reads (zero training; reported with every name; they decide what a B-LOWERS may be called)
Both arms are re-rolled aged P30 under one rollout-tool mode each, all else unchanged; `D_B^X` = the primary's statistic under mode X;
`S_X = 1 - D_B^X / D_B` with its interval from the same resamples.
* Camera-frozen (`--scene frozen`: the camera features held at the window's first tick). `S_cam`.
* Band-causal (`--limit causal`: the speed band computed from the past 20 steps of own speed, the tool's strict mode). `S_band`.
* A B-LOWERS is reported as camera-carried only if S_cam lower CI > 0.5. If S_band lower CI > 0.5 the card says the gain rides on
  the future-derived band (PI 2026-10-27) and it is never reported as vision. If D_B^band keeps a separated gain (upper CI < -F), the
  card says the gain survives a causal band.
* If the rollout tool that made T6's banked dumps cannot take a mode, that blind read is BLOCKED and reported so; it is not replaced.

## Controls
C1 `tree_l2b` with the head off reproduces T6_s0's banked aged-P30 dump bit for bit on its first 64 windows (the off path is the tip's).
C2 each arm's GPU-smoke selfcheck carries `along_head_probe` pass on the real argv (identity 0.0, bias reach, loss gradient > 0,
controls 0.0). C3 after training each arm's `along_head.2.weight` is non-zero and every `along_head.*` parameter has optimiser state.
C4 the rollouts' window keys equal T6's. Any control failing makes every name BLOCKED.

## Beside (reported with every name, never decisive)
The four families L2B - T6, aged and fresh, STRATEGIC in full; the route read (v_own, v_cam, v_scene); beta on dv * t_k; the trained
head's dv_hat on the eval windows if the replay reads it. Fresh guard: every fresh four-family cell where L2B is separated worse than
T6 is listed with its value and interval.

## Meaning (committed)
| primary | next |
|---|---|
| B-LOWERS | the lever is found; wording per the blind reads; then the fresh guard and a camera-only head (B-v) as the admissibility check |
| B-NO-EFFECT | the head's linear speed offset does not move the excess: next a constant-acceleration form (0.5 a t^2) or a per-knot head |
| B-RAISES | report it; next the constant-acceleration form |
| UNRESOLVED | a third seed for both arms (needs a PI go) |

## Stated guess (HYPOTHESIS, written now)
D_B between -0.5 and -2.5 m; S_band above S_cam.

## Cost (ESTIMATED from T9: 1,320 s and 1,162 s per 3,000-step arm)
Dev-box GPU about 0.75 h for 2 smokes and 2 arms under the shared lock. CPU: 4 rollouts (aged and fresh x 2 seeds), 2 replays, 8 blind
rollouts (2 modes x 2 arms x 2 seeds), C1 (64 windows), the read; about 4-6 h under the memory gate.

## Changes from the draft (all before any data)
1. Arms: T6 is UE + 3,000 steps (read from `runs/T6_sK/argv.json`), so L2B starts from UE with T6's argv and T6 is the control; the
   draft's L2C (from T6) is dropped. Four arms became two; the GPU cost halves.
2. Blind reads use the rollout tool's existing modes (`--scene frozen`, `--limit causal`) instead of shuffling features across windows;
   both arms are re-rolled under each mode so `D_B^X` is a paired difference.
3. R1's control is the y-axis gradient (exactly 0.0 by construction) instead of an all-false loss mask; R2 adds two mutants.
4. C1-C4 rewritten for the T6 control (C1 = the off path reproduces T6's dump).
