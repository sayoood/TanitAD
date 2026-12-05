# DEEPBANK-NO-GAIN branch: the named next lever, checked before any DEEPBANK number (MM, 2026-12-02 22:41Z)

Written blind: no T6 rollout or read exists yet. The DEEPBANK card (section 6) names `H-ST-RECOVERYLABEL-1` as the next lever if the
read is `DEEPBANK-NO-GAIN`. The census (`CENSUS.md`, Sonnet agent, MM spot-checked the three load-bearing facts below in source)
finds that this lever cannot run as named.

## Three facts (MEASURED in source, MM re-read)

1. **The T6 trainer has no label route.** The T6 arms run lever 3's `tree_cdb` (blob-equal to 97fe0a56). `--dagger-label`,
   `--dagger-label-cache` and the `speed_v1` / `kin_v1` tokens exist only on `agent/v8f-rollhist-cdb-20261120` after 97fe0a56
   (CENSUS.md headline 1). A recovery arm first needs that route ported: new trainer sha, golden tests, gate pins.
2. **The offset the label recovers reaches no input in training.** `swap_rows` re-anchors the own poses onto the logged pose at NOW
   (`C:/Users/Admin/deepbank/tree_db/stack/tanitad/data/v8f_dagger.py:564-567`); the camera features stay logged. The recovery module
   records an MM ruling of 2026-11-22 against exactly this label (`stack/tanitad/data/v8f_recovery.py` at 0ca6f49d, docstring lines 6-9).
3. **Nor at eval.** The T1-kin rollout replaces the kinematic and odometry inputs with the model's own motion and keeps the camera
   logged (`tree_db/stack/scripts/v8f_t1_eval.py:5-14`); the score takes the human future in the frame of the model's own carried pose
   (`:359-360`). The carried offset is in the score and in no input, except possibly as a mismatch between the own odometry history
   and the motion the logged frames imply.

⇒ The card's "pose part" (7.29 m of the aged tactical error at 6 s, INHERITED from the ROLLHIST card section 9) may be unreachable
by ANY label on this tier: a model cannot correct an offset it cannot sense. If so it is a property of T1-kin with logged frames
(re-perception is T2, not provisioned), not a model defect.

## The cheapest discriminating step (zero training, CPU, before any recovery build)

**Is the carried offset recoverable from what the model is given?** On banked aged dumps (lever 3's D3K and D9K, and T6's once rolled):
regress the carried lateral and heading offset at the start of scoring from the model's own inputs (own p10f / pose history and the
logged-frame features), with a non-linear regressor and a shuffled-offset control that must read chance.
* Recoverable (separated from the shuffled control): the recovery label is learnable in principle. Port the label route and pre-register
  `recov_v1` (off_lat / off_head with a feasible V1 label; `end_edge` cannot be labelled: no logged future). Kept fraction MEASURED on
  T6 bank s0 shard 0 (3,000 off-route records per tick, clip-restricted sample): tick 2 66.8 % -> about 69.7 %, tick 3 46.7 % -> about 52.8 %.
* Not recoverable: the recovery label is not run. The pose part is named a tier limit, and the levers go to the state part, or to T2.
* ⚠ A negative from a weak probe is not a negative about learnability (TRAPS): the probe must carry a positive control (an offset
  planted into an input it reads must come back).

## What this needs from the PI

Nothing yet: this is the plan for the NO-GAIN branch only. If the read is NO-GAIN, the probe above is CPU-only and runs at once;
porting the label route and training `recov_v1` needs a go (about 2 x 0.45 GPU-h on the dev box, as T6).
