# PREREG ADD195 (LIMITCAP): is the never-trained 120 km/h class why the hierarchy loses its advantage on held-out highway?

Owner: v8proof coordinator fork. Frozen before any ADD195 number exists. Zero training: evaluation only, on the twelve ADD194 checkpoints already on box 2. Tier T1-kin (kinematic rollout on the model's own actions over logged frames), never driving performance.

## Why (MEASURED in ADD194, post-hoc, not card results)

* ADD194 `ROADOUT-HOLDS` (row 290): held-out DAG − FLATDAG heading −2.689° [−5.042, −0.369], carried by intersections; on held-out highway no row is separated, heading +0.894° [−1.034, +3.800].
* The urban training set holds speed-limit class 3 (120 km/h) on 0 of 2,927 clips (classes 0/1/2: 1,059 / 1,318 / 550). Its input embedding never received a gradient.
* By eval clip class (`diag/speedgap_by_bin.py`, 3 seeds, clip bootstrap): DAG − FLATDAG on highway class-3 clips (n 7) speed MAE +1.410 m/s [+0.368, +2.514], heading +3.956° [+0.643, +7.466]; on highway class-2 clips (n 14) ADE6 −2.108 m [−3.083, −1.270], heading −0.265° [−1.588, +1.080].
* Source (`diag/SPEED_PATH_DIAG.md`, commit 3e264bbf): the class is an input token read by S, T and O (`v8f_mini.py:838/849/872`); `--o-interface cut` leaves O's own read in place and removes the hierarchy's path through T's code and S. T's predicted end speed steps down at exactly 27.78 m/s, where the causal class becomes 3 (HIER 14.3 → 11.2 m/s).

## Lever

The evaluation's causal speed-limit class (`--limit causal`, `v8f_t1_eval.py:248-250`, past 20 steps) with one change: **class 3 is mapped to class 2** (`--limit causal_cap2`). Nothing else changes: same checkpoints, tree (a193 tree at 3e264bbf), windows (2,399), schedule (replan 10, nav deadreckon, scene logged, periodic), executor and seed. The change lives in a copy, `v8f_t1_eval_cap.py`, built by `mk_cap.py` with counted replacements; the pinned original is not edited.

Secondary lever, descriptive only: `--limit off` (class input zeroed and flagged missing). ⚠ Every training clip had a valid class, so `off` may itself be an untrained input; it is reported, never named.

## Arms (box 2, sequential)

DAG_s0..2 and FLATDAG_s0..2 under `causal_cap2` (6 dumps), the same under `off` (6 dumps), and control re-dump DAG_s0 under `causal` with the copy (1 dump). The `causal` baseline dumps are the ADD194 dumps (pulled copy, `F:/TanitAD-scratch/v8proof/a194/pull/t1`).

## Primary

Per seed s and window w: x = (DAG_cap2 − FLATDAG_cap2) − (DAG_causal − FLATDAG_causal), heading MAE (deg). Primary = mean over the **23 held-out highway clips**, crossed bootstrap (one clip draw shared by all seeds; ADD192 Amendment 1), B 2,000, rng 0, three seeds. Negative = mapping class 3 to 2 helps the hierarchy relative to the flat arm.

* `LIMITCAP-CONFIRMS`: upper bound < 0 and three of three seed means negative.
* `LIMITCAP-REVERSES`: lower bound > 0.
* `LIMITCAP-NULL`: otherwise.
* `LIMITCAP-INVALID`: any control fails.

Power reference: the class-3 effect measured above is +3.96° on 7 of 23 highway clips, about +1.2° spread over 23; an interval half-width near 1.5° is plausible, so NULL is a likely outcome even if the mechanism is real, and the class-3 subset is reported beside it.

## Reported beside the primary (all rows, never pooled)

Four families as in ADD194 (ADE6, speed, along, cross, heading, curvature, yaw rate, lon / lat / joint decision error, tactical ADE) for: x on highway, highway class-3 clips (n 7), highway class-2 clips (n 14), intersection, urban, all; DAG − FLATDAG under cap2 on the same groups; the same two tables under `off`. Every separated-worse row is listed. Gap rows (headway, stop decision) are not re-read (the dump schedule is unchanged and the bootstrap of that tool draws clips per seed). STRATEGIC: not a contrast of this card (stated, not skipped).

## Controls (must PASS before naming)

* c1 copy: the control re-dump of DAG_s0 under `causal` with the copy equals the ADD194 DAG_s0 dump: arrays g, ws, eid, clip_index, v0 equal, and max |cl difference| ≤ 1e-3 m over all windows.
* c2 scope: under `causal_cap2` the copy counts ticks remapped from 3 to 2 (> 0), and every window whose cap2 dump differs from its causal dump (any |cl difference| > 1e-6 m) lies on a clip with at least one window of logged initial speed ≥ 20 m/s.
* c3 windows: every dump holds the same 2,399 windows; clip counts highway 23, intersection 26, urban 92; per-clip speed-limit classes from `refcv6_speed_max_v8_eval.jsonl` give highway class 3 n 7, class 2 n 14.
* c4 checkpoints: each checkpoint's sha256 equals the one recorded before launch.

## Committed next steps

* CONFIRMS: an unseen input class, not road type, removes the hierarchy's highway advantage. Next: (a) a fine-tune card on box 2 that makes the class input safe for unseen classes (class dropout or ordinal encoding during the DAG / FLATDAG fine-tune), judged on the same held-out highway clips; (b) the pod-scale run (PI go) trains on every class; (c) a paper caveat.
* NULL or REVERSES: the class alone is not the lever. Next: the inference-only check of mechanism 2 (T's speed cells overridden by v0 in O's input, `forward_diag` with `code_override`) and of mechanism 3 (O's residual on out-of-range speed features), on the same checkpoints.
* INVALID: repair the failed control and re-run.

## Disk and ownership

Box 2 D: 2.1 GB free; 13 dumps × 26 MB ≈ 0.34 GB. Output under `D:/tanitad/a195/`. The dumps are pulled to `F:/TanitAD-scratch/v8proof/a195/pull/` and the box-2 copies deleted after the pull is verified.
