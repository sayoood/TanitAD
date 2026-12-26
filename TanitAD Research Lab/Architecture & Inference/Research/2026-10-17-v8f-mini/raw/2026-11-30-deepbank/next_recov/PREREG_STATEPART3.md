# PREREG: does a speed-recovery DAgger label lower the aged along-track state part? (H-ST-STATEPART-3, MM, 2026-12-05)

Written after the PI's decision "B" (EVAL_DOCTRINE amendment 2026-12-05: aged levers aim at the state part) and before any rollout,
replay or statistic of the arms below exists. H-ST-STATEPART-2 found the aged state part of T6 ALONG-DOMINATED (+5.90 m
[5.01, 6.86]), half of it following the own-vs-logged speed gap at t0. The programme already trained speed-recovery labels on the
ROLLHIST banks, and they were read only at T0 and T1, before this aged instrument existed.

## Arms (ROLLHIST lineage, same RH banks, seeds 0 and 1, checkpoints `F:/TanitAD-scratch/rollhist/read/ckpts/<ARM>_s<k>/ckpt_last.pt`)
* `RH`: the reference (human label on swapped own states).
* `RL`: RH + `--dagger-label speed_v1` (card PREREG_V8F_RECLAB): the label starts at the OWN speed and joins the human speed under a rate limit. **Primary.**
* `RK`: `kin_v1` (KINLAB); `RA`: own states added to the batch instead of swapped in (ROLLADD). Beside; they name nothing.

## Data
All four arms are rolled on THIS box on CPU, in one environment: fresh `RR50E1` and aged `RR50E1P30` (reader TK16_sK, qmap q50,
grid_p30, readout causal_g, replan 10, deadreckon nav, executor of RH's box-2 argv of record with paths remapped), and a CPU replay
record per aged run (`next_recov/offset_replay.py`). RH's box-2 dumps (`F:/TanitAD-scratch/rollhist/lever3/read/rh_dumps/`) are
used only for a fidelity check that names nothing, so that no read mixes environments.

## Instrument (unchanged)
`statepart2.py`'s functions, imported: per window, `along_excess_w = REL_along_aged_w - F_along_fresh_w` (and cross), tactical band.

## Primary
`D_RL = mean_w (along_excess_w(RL) - along_excess_w(RH))`, paired by (seed, window), seeds pooled. Interval: episode-cluster bootstrap
over episodes, B 2000, rng seed 0, 95 % percentile. Floor `F = |S_along(RH_s0) - S_along(RH_s1)|`.

## Names (fixed now)
| name | condition | meaning |
|---|---|---|
| SPEEDLABEL-LOWERS | upper CI of D_RL < -1.0 m, AND D_RL < -F, AND both per-seed D below 0 | the speed label reaches the along state part: the next lever is speed_v1 on the T6 lineage (a training arm; it needs its own GPU go) |
| SPEEDLABEL-NO-EFFECT | the whole CI inside (-1.0, +1.0) m | the label route does not reach the along state part: the next lever is a longitudinal input or target design (a PI card) |
| SPEEDLABEL-RAISES | lower CI of D_RL > +1.0 m | the label makes the along state part worse |
| UNRESOLVED | otherwise | report D_RL, CI, F and n; no lever named |
| BLOCKED | a control fails | report it |

## Controls (each must pass)
* C1, instrument: on T6 the code reproduces H-ST-STATEPART-2's S_along exactly (`statepart2/RESULT_STATEPART2.json`).
* C2, build: each of the 8 checkpoints loads into the reader build with strict key matching (0 missing, 0 unexpected), recorded per arm.
* C3, replay fidelity per aged run (as read7): replay dpos against the run's own banked dpos, Pearson >= 0.99 and median |d| <= 0.01 m.
* C4, tangents: at most 2 % of windows excluded per arm (statepart2's rule).
* Beside, names nothing: RH CPU aged against RH box-2 aged, per-window tactical ADE Pearson and median |d|.

## Beside (names nothing)
D_RK, D_RA; the cross-track deltas; S_along and S_cross per arm; the speed-gap R2 per arm; the four families of each arm's aged
and fresh runs against RH (paired, as the read engine reports them), so the read is never ADE-only.

## Scope
T1-kin/hb0.2, logged frames; no T2 claim. ~16 rollouts + 8 replays on CPU, about 5 h (ESTIMATED from read7: 8-10 min per rollout,
~17 min per replay). No GPU, no training.
