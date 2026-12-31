# PREREG ADD197 (TRAINCLAMP): fine-tuning with O's speed features bounded

Owner: v8proof coordinator fork. Frozen before any ADD197 number exists. Box 2 only, no spend. Tier T1-kin (kinematic rollout on the model's own actions over logged frames), never driving performance.

## Why (MEASURED)

* **ADD194 (row 290):** trained on urban clips only (start-speed p99 19.4 m/s). The fine-tuned hierarchy keeps its heading advantage on held-out intersections, but not on held-out highway (DAG − FLATDAG heading +0.894 [−1.034, +3.800]).
* **ADD196 (row 292), M3-CONFIRMS with note A1:** clamping, at inference only, the ego speed that enters O's ego-conditioning features at 19.4 m/s cuts highway ADE6 by −6.143 m [−8.582, −3.778]. The cut is in both arms; seeds −6.93, −6.08, −5.42. Urban is within ±0.01.
* **That clamp does not restore the hierarchy's edge.** The gap change on class-2 highway clips is +1.665 m ADE worse for the hierarchy. ADD196's committed next step is this card: the same bound during the fine-tune.

## Lever

`--o-speed-feat-clamp 19.4` (landed at cb0c0b65; `a197/BUILD_A197.md`).
* **What it does:** on every row with v > 19.4 m/s, O's ego features v, v², v·a, v·k, v²·k are recomputed from min(v, 19.4), inside `V8FMini.run_o`, at training and at inference. The checkpoint cfg records it, and the T1 tool builds it from that cfg; the tool is unchanged, sha256 61e140ed.
* **What it leaves:** P10's prior, S's and T's ego tokens and the executor read the true speed.
* **The value:** 19.4 is ADD194's urban training start-speed p99, a training-set statistic, as in ADD196. It is not tuned.
* **The run tree:**
  * the a193 tree at 3e264bbf, unchanged except two files, which are replaced by the three-way-merged versions in `a197/PATCH_3E.diff`;
  * sha256 `v8f_mini_train.py` 2f6ec80625d6fa89…, `v8f_mini.py` 72ace5a4d1693517…;
  * every other file is checked against `a193/kit/tree_a193.tar.sha256list`.

## Arms (box 2, sequential)

* **DAGC_s0..2 and FLATDAGC_s0..2:** ADD194's DAG_s / FLATDAG_s fine-tunes run again with the bound, and nothing else moved.
  * Shared argv: `--init-ckpt` the ADD194 parent HIER_s / FLAT_s, `--steps 3000 --lr 1e-4 --warmup 100 --p-gt-start 0.2 --p-gt-end 0.2 --ego-perturb-p 0`, FLATDAG's `--o-interface cut`, plus `--o-speed-feat-clamp 19.4`.
  * Each fine-tune is preceded by the parent's own-state bank, rebuilt by ADD194's builder. Its sha256 must equal ADD194's `bank_sha256.txt` for that parent.
* **CTRL_DAG_s0_OFF:** DAG_s0 on the patched tree **without** the flag. Its built model, loss trace and final checkpoint tensors must equal ADD194's DAG_s0. It reuses DAGC_s0's bank.
* **T1-kin dumps** of the seven fine-tunes, as ADD194: `--limit causal`, replan 10, nav deadreckon, scene logged, periodic, 2,399 windows.
* **Baselines:**
  * inference-clamp: ADD196's CLAMP dumps, DAG_s / FLATDAG_s under `--o-speed-feat-clamp 19.4`;
  * no-clamp: ADD194's dumps.

## Primaries

Two names, each at its own 95 %. Crossed bootstrap with one clip draw shared by all seeds, B 2,000, rng 0, three seeds, the 23 held-out highway clips.

**P1 (does training with the bound add to the inference clamp?):** ADE6 (m), the mean of (DAGC − DAG_CLAMP) and (FLATDAGC − FLATDAG_CLAMP), paired on the same windows.
* `TC-BETTER`: upper bound < 0, and three of three seed means negative.
* `TC-WORSE`: lower bound > 0.
* `TC-NULL`: otherwise.

**P2 (does the hierarchy win on highway once O's speed path is bounded in training?):** heading error (deg), DAGC − FLATDAGC, paired.
* `HWY-HIER-WINS`: upper bound < 0, and three of three seed means negative.
* `HWY-HIER-LOSES`: lower bound > 0.
* `HWY-NULL`: otherwise.

`TRAINCLAMP-INVALID` (neither name is read) if any control fails.

## Reported beside (never pooled)

* **Metrics:** all four families' rows as in ADD194: ADE6, speed, along, cross, heading, curvature, yaw rate, lon / lat / joint decision error, tactical ADE.
* **Groups:** highway, highway class 3 (n 7), highway class 2 (n 14), intersection, urban, all.
* **Contrasts:**
  * DAGC − DAG;
  * FLATDAGC − FLATDAG;
  * DAGC − DAG_CLAMP;
  * FLATDAGC − FLATDAG_CLAMP;
  * DAGC − FLATDAGC;
  * (DAGC − FLATDAGC) − (DAG − FLATDAG).
* **Every separated-worse row is listed.** Urban and intersection DAGC − DAG are read as a non-regression check: a separated-worse heading or ADE6 there is reported first, beside P2.
* **Not covered:**
  * gap rows (headway, stop decision) are not re-read;
  * STRATEGIC is not a contrast of this card (stated, not skipped).

## Controls (must PASS)

* **c1 off-identity:** for CTRL_DAG_s0_OFF against ADD194 DAG_s0:
  * every state_dict tensor of the final checkpoint is equal (`torch.equal`; never the file sha256, which is not portable);
  * the logged loss trace is equal.
* **c2 bank:** every rebuilt bank's sha256 equals ADD194's for its parent.
* **c3 reach:**
  * every DAGC / FLATDAGC run's `selfcheck.json` carries `o_speed_clamp_probe` (the trainer refuses without it);
  * its run totals report rows over 19.4 > 0;
  * its checkpoint cfg holds `o_speed_feat_clamp` = 19.4;
  * CTRL_DAG_s0_OFF's cfg has no such key.
* **c4 tree:**
  * the two replaced files have the sha256s above;
  * every other `tree_a193` entry matches its list;
  * every launch passes the trainer's built-in gate (G-DVB, G-LIVE).
* **c5:** every dump holds the same 2,399 windows; clip counts highway 23 (class 3 n 7, class 2 n 14), intersection 26, urban 92.
* **c6:** the parents' and ADD194 fine-tunes' checkpoint sha256s are equal before and after.

## Committed next steps

* **HWY-HIER-WINS** (any P1): the bound joins the hierarchy recipe at the training-set p99 of whatever corpus it trains on. The pod-scale hierarchy run on every road class is put to the PI with this card as its evidence.
* **HWY-NULL or HWY-HIER-LOSES, with TC-BETTER or TC-NULL:** O's speed path is not what holds the hierarchy back on highway. The next lever on box 2 is T's speed targets relative to the current speed (`v − v0`), on the same parents and judged the same way. High-speed training data stays the scaled run's lever (PI go).
* **TC-WORSE:** the inference clamp stays the zero-training fix, and the trained bound is not carried.
* **INVALID:** repair the failed control and re-run.

## Disk and placement

* Box 2 D: ~4.3 GB free.
  * one bank at a time, deleted after its fine-tunes (as ADD194);
  * 7 checkpoints;
  * 7 dumps × 26 MB.
  * All under `D:/tanitad/a197/`.
* Pull to `C:/Users/Admin/v8proof_a186_drive/a197/pull/` (F: is full). The box-2 dumps are deleted after the pull is verified.
* The checkpoints stay on box 2 beside ADD194's (BANK_PENDING; HF is full).
