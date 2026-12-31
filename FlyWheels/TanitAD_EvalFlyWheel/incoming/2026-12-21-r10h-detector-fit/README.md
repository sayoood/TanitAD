# R10-H detection operating point fitted on NAVTRAIN, read on navtest (MM 4a3d05, 2026-12-21; PI go "Do 1 and 2 and generate a new high quality video")

Lever 1 of the PI's two. Pre-registered in `PREREG_DETFIT.md` (sha256 55a84590..., sealed before any navtrain slot existed) and
`AMENDMENT1_DETFIT.md` (sha256 25ddff67..., sealed after the sealed rule's outcome and before any navtest number of the new point).
No training; the planner never reads NMS'd or re-gated presence (`stack/tanitad/eval/detection_nms.py` design rule), so no driving output
moves and the four driving families are NOT APPLICABLE. Tier: T0 perception, label level, one model (R10-H s0 EMA 21,837), inference seed 0.

* FIT set: the H-NT-DECIDE navtrain sample (2,089 scenes, 30 logs), exported on Thor with the unchanged hook `r10h_hierx2.py`
  (`code/r10h_detfit_roll.sh`, 458 s of GPU, 14:07-14:15Z; Thor idle after); labels from the same logs' NavSim `anns`
  (`code/det_labels2.py`, 108,138 boxes before the scope cut).
* READ sets: DETREAD's navtest 1,000 scenes (6,983 in-scope labels) and the 276 reel scenes. Same scope and greedy 2 m matcher as DETREAD.
* Rule (F4B / `detection_nms.fit_nms`, centre NMS with P_FLOOR 0.05; `code/det_fit.py`, vectorised NMS checked equal to the reference loop
  on 560 cases): radius by navtrain AP@2 m, gate = navtrain P = R point. Amendment 1 (`code/det_fit_am1.py`): radius = the smallest whose
  NAVTRAIN boxes per detected object is <= 1.20.

## Results (navtest 1,000, frozen point; CI = log-cluster bootstrap over 132 logs, 2,000 draws -- another draw of LOGS only)

| head | rule | radius / gate (navtrain) | AP@2m raw -> NMS | delta [95 % CI] | precision / recall at gate | boxes per object (raw at gate) | shuffle AP | outcome |
|---|---|---|---|---|---|---|---|---|
| 3-D box | sealed (max AP) | 1.5 m / 0.218 | 0.341 -> 0.424 | +0.083 [+0.074, +0.091] | 0.397 / 0.439 | 1.481 (2.722) | 0.024 | NOT ADMITTED (b) |
| agent (planner-facing) | sealed | 2.0 m / 0.182 | 0.217 -> 0.387 | +0.170 [+0.156, +0.184] | 0.383 / 0.421 | 1.348 (4.800) | 0.023 | NOT ADMITTED (b) |
| **3-D box** | **Amendment 1** | **2.5 m / 0.188** | **0.341 -> 0.432** [0.417, 0.449] | +0.091 [+0.075, +0.108] | **0.402 / 0.467** (F1 0.432) | **1.108** (3.024) | 0.028 | **ADMITTED** |
| **agent** | **Amendment 1** | **2.5 m / 0.170** | **0.217 -> 0.392** [0.380, 0.405] | +0.175 [+0.158, +0.191] | **0.381 / 0.435** (F1 0.406) | **1.156** (5.002) | 0.025 | **ADMITTED** |

conf_ratio (detections / labels) at the admitted gates 1.161 / 1.140 (band [0.5, 1.5]). The raw APs reproduce DETREAD exactly (0.3414 /
0.2172). The sealed rule failed only on duplicates, which the navtrain set already showed (1.584 / 1.399 boxes per object at its point);
its radius rule never looks at duplicates, which is why the amendment replaced it and not the gate. Reel 276 (secondary): box AP
0.178 -> 0.251 (P 0.25, R 0.37), agent 0.103 -> 0.243.

## What this does and does not show
* The display now draws one box per object in about 9 of 10 detected objects, at a cut-off chosen on training scenes only.
* It is NOT a better detector: the head's outputs are unchanged; NMS removes its duplicates and the gate sits where its scores are
  calibrated (focal loss: score 0.5 means match belief 0.75, `slot_presence.py`). The planner still reads the raw soft scores.
* It is NOT a driving lever: D-EP2B-SCALE-1 (A1, navtest) measured a PERFECT agent list at A1's own presence scale at +0.08 [-0.13, +0.29]
  PDMS through the same wiring. That retracts the earlier sentence that the agent head's quality limits the planner
  (RETR-2026-12-21-AGENTLIMIT).

Files: `results/det_fit_result.json` (sealed rule), `results/det_fit_am1_result.json` (Amendment 1; aggregates only, no tokens). Tokens,
labels and slot exports stay on the dev box (`C:/Users/Admin/r10hread_1220/detfit/pull/`) and Thor (`nt/thor_read/r10s3h_s0/detfit/`).
