# PREREG ADD194 (ROADOUT) — does the hierarchy keep its advantage on highway and intersection clips when none was trained on? (box 2, three seeds)

**Status: FROZEN 2026-12-16 by the coordinator, before any arm of this card was trained. Committed next step of card ADD193 (row 289, `NIGHTOUT-HOLDS`): "the price of the same test on the road-class split (highway and intersection out)". Box 2 is free for this stream by standing PI ruling; no spend.**

## Why

* ADD193: trained on no night clip, the hierarchy with its own-state fine-tune kept its heading advantage at night (DAG − FLATDAG −1.755° [−2.829, −0.833], three of three seeds), the same size as arms trained with night (ADD192, −1.697°). Night changes what the camera sees; it does not change the road. A road class the model never drove changes the geometry and the decisions, which is where the hierarchy's split (T decides, O executes) should matter most, or fail.
* Power reference (MEASURED, ADD192 Amendment 1, six seeds, arms trained on all classes): heading DAG − FLATDAG on the same 49 clips −2.539° [−3.856, −1.383]; highway alone −0.676° [−1.057, −0.360]; intersection alone −4.194° [−6.373, −2.181]. At three seeds the interval on 49 clips is ESTIMATED about 1.5° half-width (ADD193's night interval was 1.23 times ADD192's at three against six seeds), so a held-out effect near ADD192's −2.5° is detectable and one below about 1.5° is not.

## Design

* Recipe: card ADD193 unchanged (ADD11 HIERREP at commit `3e264bbf`; box-2 tree `D:/tanitad/a193/tree`, 881 files, sha256 list `a193/kit/tree_a193.tar.sha256list`; trainer 465a7f08, T1 61e140ed, queue tool a2b70d42, bank 893dd654). Per seed s: HIER and FLAT from scratch (`--arm M2b --grid pool4x10 --batch 64 --steps-mult 4 --kin-mode yaw`, FLAT adds `--o-interface cut`), own-state bank of each frozen parent, DAG and FLATDAG 3,000-step fine-tunes (`--lr 1e-4 --warmup 100 --p-gt 0.2 --ego-perturb-p 0 --dagger-p 0.1 --dagger-seed s`), a T1-kin dump after every arm. Seeds 0, 1, 2. Gate per arm: trainer `--selfcheck-only` plus the gate token (declared equals built, G-LIVE, frozen prior exactly 0.0).
* **The one change against ADD11: the training set.** The ADD11 set (4,512 clips: the train manifest minus clips 540:600 of the sha12 order) minus every clip whose `road_class` is highway or intersection (selection manifest with strata). 2,927 urban clips remain (day and night), 1,585 are removed, 0 lack the field. Set sha256 `25f7e8af74e9251f1544fe14f39decd70656eb21ebc30102d80e1dd9fabae8c4`; manifest sha256 `a498c7199cb96c1411649790977655c719a15632fa825cbb1ae6a8c33066d3a8`. Own cache folder `D:/tanitad/a194/cache_urban`, clip and eval folders linked to `D:/tanitad/cache_full`. `--exclude 540:600` dropped as in ADD193.
* Consequences, stated in advance: `--steps-mult 4` kept, so the from-scratch arms run 4 × ceil(n_windows / 64) steps (epochs matched), read from each selfcheck; the fine-tunes keep 3,000 steps. Bank expectations are the parent's own `summary.json` values.
* **One change against the ADD193 chain, for disk only:** per seed the order is bank HIER → DAG → delete HIER's bank shards → bank FLAT → FLATDAG → delete FLAT's bank shards, so one bank sits on disk at a time (box-2 D: 2.75 GB free at freezing). Training, argv and seeds are untouched by the order.
* Eval: T1-kin (kinematic rollout on the model's own actions, logged frames; never driving performance), box-2 eval cache `cache_full/eval`, grid 659c3b65, 141 clips, 2,399 windows, `--replan-steps 10 --nav deadreckon --scene logged --schedule periodic --limit causal --dump-ticks --dump-heads`. Held out 49 clips (highway 23, intersection 26), seen 92 (urban).

## Reads

Estimator: crossed bootstrap (`two_level` of ADD192 Amendment 1: one clip draw per replicate shared by all drawn seeds), B 2,000, rng 0, three seeds; one training run per arm and seed. Families: the ten rows of `hierrep_read.FAM_ROWS` plus ADE6, per group (held out, seen, highway, intersection, all), for DAG − FLATDAG and HIER − FLAT; the interaction held out − seen. Headway, time gap and stop-goal decision from `hierrep_gaps.py` on the tick dumps, reported as EXPOSED while that tool draws clips per seed. STRATEGIC: the two arms differ only in what O reads, so S's route read is not a contrast of this card; stated, not skipped.

**Primary:** held-out windows (highway and intersection), DAG − FLATDAG, `heading_mae_deg`.

| name | rule |
|---|---|
| `ROADOUT-INVALID` | any control below fails |
| `ROADOUT-HOLDS` | primary upper bound below 0 and three of three seed differences negative |
| `ROADOUT-REVERSES` | primary lower bound above 0 |
| `ROADOUT-OPEN` | otherwise |

Named apart, never deciding: held-out `cross_mae_m`, `joint_err_rate`, `lat_err_rate`, `lon_err_rate`, ADE6; highway and intersection alone (23 and 26 clips: small, reported as such); the seen rows; the interaction held out − seen on heading; HIER − FLAT on the held-out clips; every separated-worse row in any group, listed. Beside it, descriptive only (other machine and training set): ADD192's rows on the same groups for arms trained on all classes.

## Controls

1. c1 (run before freezing, MEASURED): the 4,512-clip base set hashes to box-2 M2b_s0's `train_sha256` 37f4f9ee…; PASS.
2. c2: every from-scratch run's `summary.json` has `n_clips` 2,927, `train_sha256` equal to the set sha256 above and `done`; every bank holds 2,927 clips.
3. c3: the tree's 881 files equal the sha256 list; the four key files equal their pins.
4. c4 harness (as ADD11 r1): the T1-kin dump of `stopbal_BAL-NULL_s0` on box 2 gives ADE6 over 2,399 windows within 0.005 m of 2.2310735.
5. c5 deliberate regression (as ADD11 r2): an argv declaring the full interface on a model built with the cut one is REFUSED by the gate.
6. c6: all twelve dumps hold the same 2,399 windows (g, ws, eid, clip_index, v0 equal), and the clip groups count 49 held out, 92 seen, 23 highway, 26 intersection.

## Stop lines

Box-2 time at most 45 h for the chain; free space on D: below 1.0 GiB stops it. Bank shards deleted (by literal path, logged) as stated above; each is re-creatable from its frozen parent, and its `bank.json` sha256 and PROVENANCE stay. Finished arms are pulled to the dev box.

## Committed next step

* `ROADOUT-HOLDS`: the advantage carries to unseen road geometry as well as to unseen light; the generalisation claim for the design stands on two held-out splits. Next: the pod-scale run of the hierarchy (needs a PI go), and the paper section.
* `ROADOUT-OPEN`: seeds 3 and 4 on box 2 under this card's argv, read under this card's rules with n = 5; highway and intersection reported apart.
* `ROADOUT-REVERSES`: the advantage needs the road class in training; next, HIER − FLAT on the held-out clips without the fine-tune, and a card on T's decisions there (what T chose against the logged manoeuvre, per class).
* `ROADOUT-INVALID`: repair the failed control and re-run only the affected step.
