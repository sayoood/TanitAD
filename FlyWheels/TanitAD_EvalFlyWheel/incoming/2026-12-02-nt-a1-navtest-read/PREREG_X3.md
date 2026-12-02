# PREREG_X3 (DRAFT): what does refc's grounded attention `bev_wp` contribute at inference? (`D-REFC-DDGAP-1`, gap G5)

**Status: FROZEN by the Master Mind (MM 4a3d05) on 2026-12-02, BEFORE any knocked-out number exists (none has been rolled; Thor is training E3).** Drafted the
same day by the EvalFlyWheel build agent; the MM's one pre-freeze change is the MARGINAL row in sec. 4. Binding with the PI's go ("Go, first free GPU",
2026-12-02, register D-REFC-DDGAP-1). The freezing commit and this file's sha256 are recorded in `AMENDMENT_ACK_X2X3.txt`.
Tier: NAVSIM v1.1 PDMS, non-reactive open loop (T1-family, not closed loop); Thor CUDA roll, Thor CPU scorer, one backend throughout.

## 1. Question
refc's decoder reads the BEV at each candidate's own waypoints (`refcv6 coupling (1)`, `refc_bev_coupling.BEVWaypointSampler`, `queries + gate * out`; DiffusionDrive's
`GridSampleCrossBEVAttention` analogue), behind a zero-init scalar `gate` per decoder layer. MEASURED 2026-12-02 (`Research/2026-12-02-refc-vs-diffusiondrive-gap/gates_all.json`):
|gate| = 0.016-0.081 in every checkpoint (refcv8 EMA-48,852: 0.0807 / -0.0526 / -0.0218 / 0.0541). **Does that branch carry any load at inference?**
Instrument: an inference-only knockout, every layer's `bev_wp.gate` forced to exactly 0.0 at load (`code/gate_knockout.py`; tests: 6 green, incl. the mutation that must go RED). Nothing is trained.
This measures the branch's contribution **in these weights**; it does NOT say what a retrained model with the branch removed, or with a better BEV, would score.

## 2. Arms (all: arm `R8_LEGAL`, inference seeds 0 and 1 = `R8_LEGAL`, `R8_LEGAL_s1`; the 12,146 navtest tokens / 136 logs)
| arm | weights | gate |
|---|---|---|
| R8-off | refcv8 EMA-48,852 (md5 `b4364029...`) | **unknocked: the banked A-R8-NS1 read** `r8nt_s48852e_R8_LEGAL{,_s1}`, valid only if control X3-0 passes (else re-rolled in the same wrapper) |
| R8-knock | same | forced 0.0 |
| A1-off | the A1 EMA snapshot chosen by PREREG_NT_DECIDE sec. 5 | unknocked: the X2 read |
| A1-knock | same | forced 0.0 |

## 3. Metric and estimator
**PRIMARY: navtest PDMS x100, mean over inference seeds 0 and 1; cost = PDMS(off) - PDMS(knock).**
Estimator: **paired log-cluster bootstrap** `navsim_bars8.pair_record` -> `taniteval.ci.paired_log_cluster_bootstrap`, single-stage, **B 2000, seed 0**, cluster `log_name`, sensitivity `nuplan_drive`,
>= 8 clusters, as in A-R8-NS1 and PREREG_NT_DECIDE sec. 7. "Separated" = the interval excludes 0 at `log_name` **and** at `nuplan_drive`, at **both** inference seeds.
Beside, never deciding: NC / DAC / TTC / EP / C sub-scores; straight / turn command cells; the four families paired (knock - off, per family, never pooled: LONGITUDINAL speed/along-track/accel
(distance keeping UNAVAILABLE, n = 0); LATERAL heading/cross-track/pair-masked yaw rate/curvature; TACTICAL lat/lon agreement; STRATEGIC UNAVAILABLE n = 0; ADE); the fraction of tokens whose selected candidate (`sel_idx`) changes.
**Three variances, each named:** the interval answers *another draw of LOGS*; the inference seeds answer *another inference run*; *another training run* is NOT answered (one training seed per arm).
**Inference floor** F = mean over the two arms-in-question of |PDMS_s0 - PDMS_s1| on navtest for the OFF arm (MEASURED from the same read; for refcv8 from the banked rows).
**Materiality threshold** T = max(2 F, 0.5) PDMS.

## 4. Committed outcomes (both fixed now; nothing is chosen after a read). Decided per checkpoint, then jointly.
| outcome | condition | meaning |
|---|---|---|
| **NOTHING** | cost not separated **and** \|cost\| < T | the grounded attention contributes nothing measurable at inference in these weights. Supports G5 (the decoder works in DiffusionDrive's Tab. 3 ID-2 regime, scene seen only through un-addressed trunk tokens). Next lever per RULE ZERO: make the branch matter (a BEV the planner can use, gate init / lr on the gate, DD's grounded query on a map that has signal), not "G5 refuted/confirmed" |
| **LOAD-BEARING** | cost >= T, separated | the branch carries load despite |gate| <= 0.081; "nearly shut" does NOT mean "unused". G5's mechanism (a gate the loss never opens) is wrong for this branch; the next lever is the BEV content / the DD component pricing instead |
| **MARGINAL** | separated, \|cost\| < T (sign stated) | real but below materiality: reported as MARGINAL with its sign, ranked as NOTHING when levers are chosen (MM amendment 2026-12-02, before freezing: a separated cost of a few tenths of a PDMS on 12,146 tokens must not be read as "load-bearing") |
| **HURTS** | cost <= -T, separated | the branch costs PDMS at inference: removing it is a free gain; the trained value is worse than 0. Report as a finding; the next arm is to retrain without it |
| **INCONCLUSIVE** | cost not separated but \|cost\| >= T | too noisy at 12,146 tokens x 2 seeds to say; the next lever is more inference seeds (floor), not more windows |
Joint reading: if refcv8 and A1 disagree in class, report both and do not pool. A1's gates are within 0.013 of theta_DEC's (MEASURED), so agreement is expected; disagreement would itself be a finding.
A separated cost is necessary, not sufficient, for "the grounded attention is worth X": X3 prices the branch **in these weights** only (`H-ESTIM-SEED-1`).

## 5. Controls (each must read its known value, or the arm is not read)
| # | control | known value |
|---|---|---|
| X3-C1 | knockout unit tests (tiny CPU decoder) | knocked output == `bev=None` output bit-for-bit; a non-zero gate differs; neutralising the zeroing line turns (a) RED; a checkpoint without `bev_wp` is refused |
| X3-C2 | load-time record | `x3_knockout_record.json`: 4 gates found, all exactly 0.0 before the first forward AND at the end of the roll |
| X3-C3 | identity (X3-0) | knockout wrapper with flag `off` reproduces the banked unknocked rows (smoke20, max abs delta <= 1e-3; mutation `--mutate` must FAIL) |
| X3-C4 | estimator | self-pair knock - knock = 0.0, CI [0, 0] (`nt_k6.py` form) |
| X3-C5 | post-gate | every seam: 12,146 rows, 0 missing, 0 stand-ins, KPR PASS, LEGAL feed (`r8_nav` all 0, `v_max_valid` 0) |

## 6. What this prereg forbids
* Changing T, the outcomes, the arms, the estimator after any knocked-out number exists; reading the knockout on any checkpoint not named here.
* Editing the trainer or the banked bridge; the knockout lives in `gate_knockout.py` and acts on the loaded model only.
* Quoting a knocked-out number without its OFF partner, tier stamp and artifact path.
* Calling the result a refc deliverable: it is a diagnostic arm.
