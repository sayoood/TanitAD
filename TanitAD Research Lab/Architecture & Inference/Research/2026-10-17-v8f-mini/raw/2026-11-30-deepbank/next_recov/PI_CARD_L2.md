# PI card: L2, a speed-change head after the prior (MM, 2026-12-08)

## Why L2 now (MEASURED, T1-kin/hb0.2, aged P30, readout K; paired episode-cluster bootstrap over 141 episodes unless stated)
* **D1 named DOSE-NO-EFFECT** (H-ST-DOSE-1): T9 - T6 on the aged along excess -0.542 m [-0.828, -0.285], inside the +-1.0 m band. Its committed
  meaning is L2. On fresh frames T9 is worse: speed_mae +0.063 m/s [0.043, 0.083], ade_tac +0.264 m [0.176, 0.354].
* **The plan's speed carry is the frozen prior's** (H-ST-PRIORSPLIT-1, UNRESOLVED): beta_prior 0.954 [0.837, 1.048]. O's residual corrects none
  of it: G_O -0.001 [-0.004, 0.001].
* **O's input already carries the coming speed change** (H-ST-L2PROBE-1): the logged 6 s speed change is readable from h, O's whole read, beyond
  own kinematics, dR2 0.308 [0.202, 0.409] (ridge, episode-grouped, out of fold). O does not use it.
* **Which part of h carries it** (H-ST-L2ATTR-1, UNRESOLVED): the mean scene summary adds nothing linear, dR2 -0.033 [-0.105, 0.038]. Beside:
  the speed band +0.093, S's checkpoint +0.136, T's code +0.142, nav +0.073 (CI touches 0); all blocks together +0.228. The speed band is
  the only block with a separated unique share (+0.057 [0.024, 0.088]).

## Disclosure, read before deciding
The speed band O reads is the **future-derived band** you kept on 2026-10-27 (D-R9-SPEED-INPUT): the containing-window bucket of the ego's own
maximum speed ahead (`speed_union.jsonl`, `v_hi_ms`). On PhysicalAI, nav is also built from the ego's own future path, and S's checkpoint and
T's code are computed from both. So a head that reads h can turn future-derived inputs into speed changes. That is admissible under your
rulings, but optimistic here. Your 10-27 condition was that the model must react to the camera and not just read speed and ego dynamics.
This card therefore carries a **camera-blind** and a **band-blind** read.

## What B is (source survey `l2/L2_PRIOR_PATH_SURVEY.md`, MM-checked)
* A new head dv_hat on h, whose last Linear is zero-initialised and built last (so the step-0 plan is bit-identical to the head-off model).
* In `run_o`, after `upsample_prior(p30) + res`: `plan[..., 0] += dv_hat * t` (t = 0.1 ... 6.0 s), along x in the ego frame.
* `p30` is returned unchanged, so the prior floor and HACC stay as they are (HACC scales the added term by w; stated in the prereg).
* It is supervised by the existing plan loss only: no new label and no new loss term.
* It bypasses O's conditioning, which is where the level head was ignored (H-LEVELHEAD-1/2, O-INSENSITIVE).
* About 8 touch points: cfg field + head; `run_o`; trainable group + `built_levers`; flag `--along-head` (default off, so it is named in
  argv); a G-DVB clause + FLAG_CHECKS; `--init-ckpt` new-key prefix; a source guard; the gate's argv check.
* Reachability before any arm:
  * non-zero gradient on the head's last layer, with a control that reads exactly 0.0 (loss mask all false);
  * a mutant that deletes the add line must turn the check RED;
  * step-0 plan bit-identical to head-off;
  * a launch-gate PASS.

## Options
| | what | cost (ESTIMATED from T9: 1,320 s and 1,162 s per 3,000-step arm) | my view |
|---|---|---|---|
| **B-h** | B reads h (the prereg's committed meaning for UNRESOLVED). Arms from T6, 3,000 steps, 2 seeds: B on, and a matched head-off continuation. Reads: the aged along excess (D1's bar, floor 0.248 m), all four families aged and fresh, plus two zero-training reads of the B arms: camera features shuffled across windows, and the speed band shuffled across clips | build + tests on CPU; ~1.5 dev-box GPU-h for 4 arms; ~6-10 h CPU for rollouts, replays and reads (memory-gated) | **recommended**: follows the committed meaning, and the two blind reads say how much of any gain is the camera and how much is the band |
| B-v | B reads only the scene tokens (vision only, the survey's original form), same arms and reads | same | the linear read on the scene mean was inconclusive; a learned head on all scene tokens may still find it, but nothing measured points there |
| hold | no build | 0 | the longitudinal gap (+5.90 m aged along, 5.10 m of it reachable) stays open |

## Running now without a decision (CPU only)
The D1 trainfit re-read (secondary name, LABEL-LEARNED / NOT-LEARNED) waits at its memory gate. Nothing trains, mints or launches.

## The question
Build B-h and run its 4 arms (~1.5 dev-box GPU-h), with the camera-blind and band-blind reads?
