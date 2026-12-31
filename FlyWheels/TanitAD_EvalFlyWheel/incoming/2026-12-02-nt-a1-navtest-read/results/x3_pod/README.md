# X3 -- the bev_wp gate knockout on backend B_POD: **LOAD-BEARING at both checkpoints (AGREE)**

MM 4a3d05, 2026-12-03 ~18:15Z. PREREG_X3.md (sha256 147f8abf..., frozen 2026-12-02 before any number). Reader `code/x3_read.py`
(landed 02f8139f BEFORE any knocked number existed; dry run reproduced X2's +13.26). Tier: **T1-family, NAVSIM v1.1 PDMS,
non-reactive OPEN loop**, navtest n 12,146; RunPod A5000 roll + pod CPU scorer (B_POD, K0-POD PASS). Estimator: paired
log-cluster bootstrap, B 2000, seed 0, 136 logs (sensitivity: 44 nuplan drives). It answers "another draw of LOGS"; inference
variance = F (below); training variance is NOT answered (one training seed per checkpoint, H-ESTIM-SEED-1).

## What was knocked out
All 4 `core.decoder.layers.{0..3}.bev_wp.gate` set to exactly 0.0 at load (inference only; nothing retrained). That removes the
grounded BEV (map_hires_pool) waypoint cross-attention branch from every decoder layer. Gates before: refcv8 EMA-48,852
0.0807 / -0.0526 / -0.0218 / 0.0541; A1 EMA-12,478 0.0742 / -0.0507 / -0.0238 / 0.0561 (`records/`).

## Result (MEASURED, `verdict/X3_VERDICT.json`)
| checkpoint | PDMS off (s0 / s1) | PDMS knocked (s0 / s1) | cost = off - knock (2-seed mean) | paired off - knock, log level [CI] s0 / s1 | drive level s0 / s1 | outcome |
|---|---|---|---|---|---|---|
| refcv8 EMA-48,852 | 57.82 / 57.86 | 43.70 / 43.94 | **+14.02** | +14.12 [12.05, 16.11] / +13.92 [11.77, 16.00] | [12.00, 16.32] / [11.66, 16.35] | **LOAD-BEARING** |
| A1 EMA-12,478 | 83.34 / 83.22 | 60.26 / 59.56 | **+23.37** | +23.09 [20.84, 25.43] / +23.66 [21.59, 25.94] | [19.86, 25.83] / [20.59, 26.35] | **LOAD-BEARING** |

F (inference floor, mean |s0 - s1| over the two OFF arms) = 0.0832 (refcv8 0.0369, A1 0.1296); T = max(2F, 0.5) = 0.5. Both costs
exceed T by > 28x and are separated at log AND drive level at BOTH seeds. Joint: **AGREE**. `nt_decide_rules.x3_outcome` (beside):
COST_SEPARATED_LOADBEARING for both. Per-checkpoint T (beside): LOAD-BEARING for both. Wins/ties/losses (off better / tie / knock
better): refcv8 6,397 / 3,790 / 1,959 (s0); A1 6,997 / 3,071 / 2,078 (s0).
Cross-backend check: the pod re-roll of refcv8 (57.82 / 57.86) matches refcv8's Thor navtest read 57.84 (A-R8-NS1).

Sub-scores (x100, beside; off -> knocked, s0): A1 **DAC 93.03 -> 71.44**, **EP 78.65 -> 56.93**, TTC 91.55 -> 83.48, NC 96.95 -> 92.58,
C 100 -> 99.99. refcv8 DAC 76.73 -> 64.97, EP 52.04 -> 30.50, NC 85.30 -> 84.11, TTC 77.16 -> 77.93, C 99.52 -> 99.88.

## Four families, knocked minus off (MEASURED, `families/`, paired, every interval excludes 0, both seeds)
| family | A1 (s0 / s1) | refcv8 (s0 / s1) |
|---|---|---|
| ADE | ade +0.375 / +0.379 m; fde +0.757 / +0.771 m | ade +1.465 / +1.482 m; fde +2.986 / +3.036 m |
| LONGITUDINAL | speed MAE +0.121 / +0.125 m/s; along-track +0.257 / +0.261 m; accel +0.129 / +0.132 m/s^2; **distance keeping UNAVAILABLE** (no lead-agent track on the bridge, n 0) | speed +0.691 / +0.700; along +1.337 / +1.350; accel +0.266 / +0.270 |
| LATERAL | cross-track +0.222 / +0.224 m; heading +1.92 / +1.93 deg; yaw rate (masked) +0.016 / +0.016 rad/s; curvature +0.0048 / +0.0048 1/m | cross +0.413 / +0.420; heading +3.06 / +3.04; yaw +0.048 / +0.048; curv +0.020 / +0.020 |
| TACTICAL | lat correct -5.1 / -5.2 pp; lon correct -2.5 / -2.9 pp | lat -19.3 / -19.3 pp; lon -11.2 / -11.7 pp |
| STRATEGIC | **UNAVAILABLE** (NavSim scores no strategic decision; the bridge emits no strategic output; n 0) | same |

## Controls (all PASS)
X3-C1 unit tests (kit, landed 80f30ed8); X3-C2 knockout records: knocked arms mode knockout / flag on / rc 0, all 4 gates exactly
0.0 after load AND at the end of the roll, gates before non-zero; off arm observe / unchanged; r8 knock and off on one checkpoint
(`records/`). X3-C3 identity: the wrapper with the flag OFF vs B_POD's plain roll, bit-identical on SMOKE20, mutation arm RED
(`identity/`). X3-C4 self-pair knock - knock = 0.0, CI [0, 0]. X3-C5 scorer count guards PASS on all 6 knocked/off CSVs (12,146 rows).

## What it means (and does not)
The grounded BEV branch carries a large share of both models' driving: removing it costs A1 a quarter of its PDMS, mostly through
drivable-area compliance and progress. Its gates are SMALL (|g| 0.02-0.08, weight-level reach 0.03-0.09 of the content
cross-attention, `D-REFC-DDGAP-1`), so **a small gate is not an unused branch**: the earlier "nearly shut" reading measured weight
magnitude, not function. A1 leans on it MORE than refcv8 (+23.4 vs +14.0). This is an ablation of a trained model, not a claim
that a stronger branch would score higher; that is the next lever's question. `bev_wp` IS refc's port of DD v1's waypoint-indexed BEV sampling (DD Table 3
ID-3: +32 PDMS over an ungrounded decoder in DD's own ablation, PUBLISHED, `dd1.pdf` p.7), here behind a zero-init gate;
the cheapest probe scales the 4 trained gates at inference. CORRECTED 2026-12-03 (R-X3-WPINDEX-1): this paragraph first
named refc's `--wp-index` as that mechanism; it is not -- it indexes the sparse AGENT tokens (`../../wpindex/WPINDEX_NOTE.md`).

Inputs: knocked arms re-rolled on the pod (P3/P4); the A1-off arm is X2's `a1` (same snapshot, same backend); refcv8-off re-rolled
on the pod (never paired with Thor rows). Pull: `pod/x3_pull_read.sh` (51 files, md5 equal pod vs dev box, `provenance/md5_pod_x3.txt`).
