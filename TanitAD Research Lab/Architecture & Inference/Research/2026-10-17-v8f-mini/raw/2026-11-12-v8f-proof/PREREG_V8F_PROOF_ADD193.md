# PREREG ADD193 (NIGHTOUT) — does the hierarchy keep its advantage at night when no night clip was trained on? (box 2, three seeds)

**Status: FROZEN 2026-12-15 by the coordinator, before any arm of this card was trained. PI go 2026-12-15 ("Yes", to: train both versions without night clips on box 2, at least 29 h, no cost, judged on steering and manoeuvre choice at night).**

## Why

* Card ADD192 (row 287) found the hierarchy's own-state advantage (DAG − FLATDAG) separated on cross-track, heading and lateral decision error in all five conditions, ADE6 in none. Every arm there was trained on all conditions, so that is not a generalisation result.
* ADD192's committed rule said: no run when the detectable ADE6 difference at three seeds is above 0.20 m (it was 0.22 m). This card is run on the PI's word instead, with the primary metric moved to the one three seeds can detect: heading error (detectable 1.37°, ADD192 night difference −1.70°). The rule of ADD192 is reported as it stood: the ADE6 question stays under-powered here.

## Design

* Recipe: card ADD11 (HIERREP) unchanged, commit `3e264bbf` (box-2 tree `D:/tanitad/stopperc/repo`, 69 members, sha256 list `stopperc/tree_manifest.json`; trainer 465a7f08, T1 61e140ed, queue tool a2b70d42, bank 893dd654). Per seed s: HIER and FLAT from scratch (`--arm M2b --grid pool4x10 --batch 64 --steps-mult 4 --kin-mode yaw`, FLAT adds `--o-interface cut`), own-state bank of each frozen parent, DAG and FLATDAG 3,000-step fine-tunes (`--lr 1e-4 --warmup 100 --p-gt 0.2 --ego-perturb-p 0 --dagger-p 0.1 --dagger-seed s`), a T1-kin dump after every arm. Seeds 0, 1, 2. Gate per arm: trainer `--selfcheck-only` plus `gate_token.py` (declared equals built, G-LIVE, frozen prior exactly 0.0), as in ADD11.
* **The one change: the training set.** The ADD11 set (4,512 clips: the train manifest minus clips 540:600 of the sha12 order) minus every clip whose `daynight_clock` is night (selection manifest with strata; a 07 to 19 h clock rule, not measured light). 2,412 clips remain, 2,100 are removed, 0 lack the field. Set sha256 `2d8b87b5bc9e1ea22d61a2c424eb737e6e63497204a7d0e5d0d336b3485b9d3f`; manifest sha256 `a7d7d3caae8064b9bb23e71b35db0988a314c51ec9882fc666d3f5e20a3a813f`. It sits in its own cache folder whose clip and eval folders are links to `D:/tanitad/cache_full`. `--exclude 540:600` is dropped from the argv because the 60 clips are already out of the manifest (an index range on the smaller manifest would drop other clips).
* Consequences, stated in advance: `--steps-mult 4` is kept, so the from-scratch arms see four passes over the smaller set, about half of ADD11's 19,164 steps (epochs matched, not steps). The fine-tunes keep 3,000 steps. Bank expectations (`--expect-clips`, `--expect-windows`) are the parent's own `summary.json` values.
* Eval: T1-kin (kinematic rollout on the model's own actions, logged frames; never driving performance), box-2 eval cache `cache_full/eval`, grid 659c3b65, 141 clips, 2,399 windows, `--replan-steps 10 --nav deadreckon --scene logged --schedule periodic --limit causal --dump-ticks --dump-heads`. Night 65 clips, day 76.

## Reads

Estimator: crossed bootstrap (`two_level` of ADD192 Amendment 1: one clip draw per replicate shared by all drawn seeds), B 2,000, rng 0, three seeds; one training run per arm and seed. Families: the ten rows of `hierrep_read.FAM_ROWS` plus ADE6, per condition (night, day, all), for DAG − FLATDAG and HIER − FLAT; headway and time gap and the stop-goal decision from `hierrep_gaps.py` on the tick dumps where it runs (else a named GAP with the reason). STRATEGIC: the two arms differ only in what O reads, so S's route read is not a contrast of this card; stated, not skipped.

**Primary:** night windows, DAG − FLATDAG, `heading_mae_deg`.

| name | rule |
|---|---|
| `NIGHTOUT-INVALID` | any control below fails |
| `NIGHTOUT-HOLDS` | primary upper bound below 0 and three of three seed differences negative |
| `NIGHTOUT-REVERSES` | primary lower bound above 0 |
| `NIGHTOUT-OPEN` | otherwise |

Named apart, never deciding: night `cross_mae_m`, `joint_err_rate`, `lat_err_rate`, ADE6 (ADE6 detectable about 0.22 m at three seeds: under-powered, reported as such); the same rows on day windows; the interaction night − day on heading; HIER − FLAT at night. Beside it, descriptive only (other machine, other training set): the ADD192 night differences of the all-condition arms.

## Controls

1. c1 (run before freezing, MEASURED): the 4,512-clip base set hashes to box-2 M2b_s0's `train_sha256` 37f4f9ee…; PASS.
2. c2: every from-scratch run's `summary.json` has `n_clips` 2,412 and `train_sha256` equal to the set sha256 above; every bank holds 2,412 clips.
3. c3: the box-2 tree's 69 members equal `tree_manifest.json`; the four key files equal their pins.
4. c4 harness (as ADD11 r1): the T1-kin dump of `stopbal_BAL-NULL_s0` on box 2 gives ADE6 over 2,399 windows within 0.005 m of 2.2310735 (`r1_reference.json`).
5. c5 deliberate regression (as ADD11 r2): an argv declaring the full interface on a model built with the cut one is REFUSED by the gate.
6. c6: all twelve dumps hold the same 2,399 windows (g, ws, eid, clip_index, v0 equal).

## Stop lines

Box-2 time at most 45 h for the chain; free space on D: below 1.0 GiB stops it. A seed's two banks are deleted (by literal path, logged) once both of its fine-tunes are trained and dumped: each is re-creatable from its frozen parent, and its `bank.json` sha256 and PROVENANCE stay. Finished arms are pulled to the dev box.

## Committed next step

* `NIGHTOUT-HOLDS`: the lateral advantage carries to an unseen condition; next, the price of the same test on the road-class split (highway and intersection out) and a pod-scale run of the hierarchy, both on their own cards.
* `NIGHTOUT-OPEN`: seeds 3 and 4 on box 2 under this card's argv (detectable about 1.06° at five seeds), read under this card's rules with n = 5.
* `NIGHTOUT-REVERSES`: the advantage depends on having seen the condition; next, HIER − FLAT at night without the fine-tune, and a card on what the hierarchy's O reads at night (route and decision errors per class).
* `NIGHTOUT-INVALID`: repair the failed control and re-run only the affected step.
