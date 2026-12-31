# PREREG R10-WPS — waypoint scene supervision on the `bev_wp` samples, NAVSIM labels (refcv10 P1)  ·  **SEALED 2026-12-06 by the MM (sec. 8; pre-data). The seal is this file's git blob in `launch_gate._R10W_PREREG_BLOB`.**

Drafted 2026-12-06 by the Architecture & Inference build agent for the Master Mind (MM). The MM seals it (writes its git blob into `launch_gate._R10W_PREREG_BLOB`, closing open item `R10W-PREREG`) before any launch. Nothing here has been trained, calibrated or read on NAVSIM; the label store is built and verified, the lever's code and tests are landed (b9ed1dce). Evidence classes: MEASURED (artifact named), INHERITED (plan / registry / another prereg, not re-verified here), ESTIMATED, HYPOTHESIS, PROPOSED (a choice for the MM to seal or overrule).
Structure and bars are `PREREG_R10BEV.md` (sealed 2026-12-05) sec. 1-7, restated for this lever. LEVER-PASS, CAP GUARD and the reporting rules are copied from its sec. 2 (the plan's S2 row, `REFCV10_PLAN.md` §4.1); no new bar is invented here.
Sources: `TanitAD Research Lab/Architecture & Inference/Research/2026-12-06-r10-wps/DESIGN.md` and `HANDOFF.md`; `stack/tanitad/refs/refcv10_wps.py`; the store record `.../navtrain_full/NAVTRAIN_FULL.md` + `r10_wps_navtrain.build.json`; `CAPABILITY_CRITERIA.md` §0.5 (GUARD), CAP-4 / CAP-9.

## 1. Question and the ONE lever
Does supervising **what a waypoint IS at the place the decoder's `bev_wp` samples it** (drivable / occupied / distance-to-agent, from NAVSIM scene labels) raise NAVSIM v1.1 navtest PDMS over A1X-C, through a better DAC (then NC, TTC)?

* Arm **R10-WPS** = `nt-a1x-cont-s0`'s argv + exactly ONE lever, expressed as four flags: `--r10-wps`, `--w-r10-wps <w_cal>`, `--r10-wps-labels <store path>`, `--r10-wps-labels-md5 ceb7b71efd25380668620c55f7fab147`. `stack/ops/runs.d/nt-r10wps-s0.argv.json` is A1X-C's argv with only `--out`, the run name and these four flags changed (the test `test_the_r10wps_argv_is_a1xc_plus_exactly_the_lever` pins it).
* **Control = A1X-C** (`nt-a1x-cont-s0`): same seed 0, same warm restart from A1's step-12,478 `ckpt.pt`, same schedule (24,956 steps, cosine re-spanned), same data, same EMA. R10-WPS trains the same number of steps from the same state.
* What the lever changes, and nothing else (DESIGN secs. 1-3, MEASURED code facts):
  1. one `WpsHead` per sampler layer on `model._perception.r10_wps`: `Linear(d_model, 64) + step embedding + ReLU + Linear(64, 3)` (17,155 parameters per head at d_model 256);
  2. one loss term, `--w-r10-wps` x mean over decoder layers of `BCE(drivable) + BCE(occupied) + L1(sigmoid(dist), min(d, 10 m)/10)`, sub-weights 1/1/1, no class weights, over the VALID waypoint cells of the `bev_wp` taps. The head is **not detached**: the loss reaches `value_proj`, the pooled BEV, the 0.25 m BEV encoder, the lift and the trunk;
  3. labels from the store (`tanitad.r10_wps/1`): the scene at t0, evaluated online at the candidate's own noised waypoints.
* The heads are **training-only** (called by `loss_term` and nowhere else); every eval forward is A1X-C's forward bit for bit (tested, `tests/test_r10_wps.py`). The sampled BEV is what changes, through the gradient.
* Inference inputs are vision + nav + measured ego motion. Labels use the map and future agent boxes (privileged), at label time only. No goal input, no situation-classifier output, no ego channel is added.

## 2. Bars (copied from `PREREG_R10BEV.md` sec. 2 = the plan's S2 row; the MM seals)
**LEVER-PASS** (`REFCV10_PLAN.md` §4.1 row S2):
* navtest paired Δ vs A1X-C, CI-lo > 0 at **log AND drive level**, at **both inference seeds** (refc samples); and
* mean Δ ≥ max(1.0, 2 × F_inf), F_inf defined as in `PREREG_R10SCR.md` §8 S1 (|mean PDMS(seed 0) − mean PDMS(seed 1)| of A1X-C's final checkpoint on the same 12,146 tokens, PDMS points ×100); and
* **guard:** none of NC, DAC, TTC, EP separated worse than A1X-C (paired CI-hi < 0).

**CAP GUARD** (`CAPABILITY_CRITERIA.md` §0.5, binding from S2): R10-WPS must not be **separated worse** than A1X-C on **any capability slice with n ≥ 50** (paired CI-hi < 0 at both inference seeds), CAP-1 … CAP-9. Slices with n < 50 are UNDERPOWERED and decide nothing.

**The capabilities this lever is expected to move, named in advance (reported per capability, never pooled; slice n, estimator, tier):**
1. **CAP-4 stay in road (DAC)** first: the head learns the PDM drivable-area layers (ROADBLOCK, ROADBLOCK_CONNECTOR, INTERSECTION, CARPARK_AREA) at the sampled address. A1 reads DAC 93.03 against a TARGET of 97.0 (CAP0, INHERITED from `PREREG_R10BEV.md` sec. 2). Expected sign: **DAC up**.
2. **NC and TTC** second, through the occupied label (`d ≤ 1.149 m` of an agent box at that waypoint's own time). Expected sign: up, weaker: one frame carries no velocity, so occupancy at 3-4 s of a moving agent is mostly the prior (DESIGN sec. 7 item 1: TTC is P3's second-frame dependency, not this lever's).
3. **CAP-9 driving in free space without road markings** (A1: PDMS 65.1, n 91, INHERITED from `PREREG_R10BEV.md` sec. 2): reported with its n = 91; it decides nothing below its own power.
* CAP-1 (keeping lane) and CAP-3 (turn DAC) are reported and guarded. ADE/FDE to the human are reported, never a bar.

**Two predictions registered before any data (HYPOTHESIS):**
1. **DAC rises**: R10-WPS's navtest DAC minus A1X-C's has paired CI-lo > 0 at **both** inference seeds. Part of the read, not a separate gate beyond LEVER-PASS's guard.
2. **The waypoint drivable AUROC clears the PERCEPTION_REFCV10 bar:** the val `r10_wps_drv_auroc` ≥ 0.90 **on the FINAL fan** (the last decoder layer's candidates after the sampler, not the noised training addresses). ⚠ This is a **perception read, NOT part of LEVER-PASS**: it says whether the head learned the label, not whether the plan improved. If the val read of the final fan is not run, the prediction is reported NOT TESTED; the training-batch `r10_wps_drv_auroc` is a LOG row and never stands in for it (DESIGN sec. 6 and 7 item 2: the training addresses are noised, the final fan's are not).

Reporting rules that travel with the read (CLAUDE.md): all four metric families per eval (longitudinal, lateral, tactical, strategic; STRATEGIC reported per its status at the read, never silently omitted); estimator named (paired log-cluster bootstrap, B 2000; it answers *another draw of tokens*, not *another training run*); tier stamped (NAVSIM v1.1 navtest, non-reactive open loop = T1-family); **every separated-worse row goes to the PI**. In-run, the head's `r10_wps_*` rows are LOG telemetry, never a bar.

**DOSE (PROPOSED for the MM, not sealed): a FIXED calibrated weight, the P4 generic controller OFF.**
* **Why fixed:** the open dead-beat controller chased one-batch reading noise (`H-R9-E2-DOSECTL` REFUTED, quoted in `PREREG_R10BEV.md` sec. 8 S2), and the generic P4 controller (`stack/tanitad/train/r10_dose_wire.py`, `--r10-dose-*`) has no lower clamp (`W_LO` = 0.01, `r10_dose_wire.py` line 180 message). A fixed weight cannot chase noise, and it is the dose the calibration actually measured.
* **Calibration (pre-launch, the minted argv and code, on real windows):**
  1. Start from A1's step-12,478 `ckpt.pt` (A1X-C's own start), the `r10_wps` term at the FIXED weight 1.0, the controller OFF.
  2. Take **6 `r10_wps` trunk-share readings on 6 different batches** with the K7 grad_share instrument (group `trunk`, fp32 replay, as the controllers read; `r10_wps` is already in `grad_share.TERMS`, `tanitad/train/grad_share.py:53`).
  3. `s_cal` = their MEAN. `w_cal` = `map_dose_ctl.solve(target=0.10, a1sq, a1b, B2, lo=0.01, hi=10)` (`stack/tanitad/train/map_dose_ctl.py:75`, bisection on `share_at`), called once on the mean of the recovered (a1sq, a1b, B2) triple, exactly as `scripts/r10bev_calibrate.py:123` does for R10-BEV (the same solve the K2DC / R10-BEV / P4 controllers run). Clipped to [0.01, 10]; any clip is reported.
  4. Report all 6 readings, their sd, `s_cal`, `w_cal` (3 significant digits), and the clip. The calibration needs an `r10_wps` analogue of `r10bev_calibrate.py` + a provider: **NOT BUILT here** (the build is a rename of the R10-BEV pair; UNVERIFIED how much of `r10bev_provider.py` is term-agnostic).
  5. `w_cal` is written into `launch_gate._R10W_DOSE_CAL = {"w": "<w_cal>"}` and the argv BEFORE the mint (a reviewed code change; re-run the launch-gate tests, a pin edit moves profile fingerprints). Until then `--w-r10-wps` is the literal `PENDING-CALIBRATION` and the `r10wps` profile REFUSES it.
* **In-run:** grad_share telemetry on `r10_wps`, every 500 steps. ⚠ **OPEN QUESTION OQ-1 (MM):** A1X-C's argv names `--grad-share-terms tac_v6,map_hires` and `--grad-share-at 18700,24950`, and the base profile pins `--grad-share-at` as the literal `18700,24950`. So today the arm's argv would take two readings (rows 18,700 and 24,950) and would not separate `r10_wps` (it would fold into `gs_*_rest`). A 500-step cadence is therefore an argv change beyond the one lever (an instrument, not a lever, but it changes the pinned literal and A1X-C's matched reading schedule). The profile deliberately does NOT force it. Cost: a reading separating 3 terms is len(terms)+2 backward passes (`refc_v3_train.py`, `--grad-share-terms` help); at 16 min per full reading on Thor (MEASURED 2026-10-11, quoted in the trainer help) a restricted reading is far cheaper, but this arm's own cost is UNMEASURED. Choices for the MM: (a) add `r10_wps` to `--grad-share-terms` and keep the two pinned rows (DOSE-MEAN then rests on 2 readings, see below); (b) add `r10_wps` and a 500-step schedule (needs a profile override of the pinned `--grad-share-at`).
* **DOSE-MEAN validity (sealed form, as `PREREG_R10BEV.md` S2.4):** over the logged `r10_wps` trunk-share readings after the first 1,000 steps, the MEAN share must lie in **[0.05, 0.15]**; outside it the arm is **INVALID-DOSE** (sec. 3). Reported beside it: the fraction of readings in band, and each reading. With choice (a) the two rows are 18,700 and 24,950, so the mean is of n = 2 and its power is low; this is stated, not hidden.
* **Alternative the MM may take instead:** the P4 controller ON (`--r10-dose-terms r10_wps`, band 0.05,0.15, damping 0.5, `--r10-dose-w-hi` 1.167 x w_cal, initial weight w_cal). It re-introduces a moving dose (the `H-R9-E2-DOSECTL` risk), costs readings in-run (`r10_dose_wire`), and the `r10wps` profile as built FORBIDS `--r10-dose-terms`; choosing it means editing the profile and this sec. 2.

## 3. Outcomes, all committed in advance
| outcome | rule | what follows |
|---|---|---|
| **PASS** | LEVER-PASS and the CAP GUARD both hold | the lever enters S3 (the refcv10 main run). The **claim** (H-R10-WPS-1) waits for a seed-1 replicate (H-ESTIM-SEED-1: a separated CI from one training seed is necessary, not sufficient). Prediction 2 (the val drivable AUROC) is read for the mechanism. |
| **NULL** | the guard holds but LEVER-PASS fails (Δ not separated, or Δ below the floor) | **not admitted. Named next arm (CHEAPEST, PROPOSED): the same lever with a four-corner ego-box drivable label** (the label becomes "all four corners of the oriented ego box at this waypoint are inside the drivable polygons", which is what PDM's DAC actually tests; the store's waypoint-centre label is deliberately weaker, DESIGN sec. 7 item 4), needing a heading per waypoint (from consecutive waypoints) and a store rebuild of ~7 min on the pod (MEASURED build wall 388 s) plus the arm. Alternatives, none run here: (i) a larger dose (weight ×3 of w_cal, the lever is capped by its trunk share); (ii) P3's second BEV frame, the dependency for occupancy / TTC (DESIGN sec. 7 item 1); (iii) the lift-valid mask or per-class weights if the head under-learns; (iv) subtract the head's `bev_wp` knockout cost read (X3) to see whether the sampled BEV is load-bearing for DAC. Before writing the verdict the agent answers Rule Zero 4: what is the cheapest experiment that could still make this work, and was it run. |
| **ADVERSE** | the guard fails: any of NC, DAC, TTC, EP, or any CAP slice with n ≥ 50, separated worse | not admitted; every failing row goes to the PI. **Named next arm: a lower dose (w_cal / 3)**, read against the refcv9 E2 lesson (an undosed map loss pulled the shared trunk and cost lateral; `H-R9-E2-ABL` / `-WISE`, INHERITED). The first rows to read are CAP-1 / lateral. |
| **FAIL-BUILD** | the run's G-LIVE reading shows `r10_wps_n_labelled` ≠ `r10_wps_n_windows` on any logged row, or `r10_wps_n_wp` = 0 over the smoke, or a head tensor, `value_proj` or the BEV branch at exactly 0.0 gradient from the term, or `r10_wps` absent / non-finite | the arm did not test the lever. A launch/ops failure, not a refutation; fix and relaunch. |
| **INVALID-DOSE** | the DOSE-MEAN validity check (sec. 2) is outside [0.05, 0.15] | the arm did not test the registered dose. A launch/ops outcome like FAIL-BUILD, never a refutation. Next arm: re-calibrate on 12 readings and relaunch (Rule Zero). More than half the readings on one side is reported as a finding about the weight, not a failure. |

Rule Zero applies in both directions: a miss is reported as written and the next arm runs in the same turn; a bar is never moved after the data.

## 4. Controls that must read as registered
`tests/test_r10_wps.py` (landed b9ed1dce) is the source for each; read every "tested" as "a test exists in the landed file", re-run by the launch gate's G-SUITE, not by this draft.
* **Reachability (CLAUDE.md "built, tested, unreachable"):** argv → `pin_args` → `attach` → `model._perception.r10_wps` → dataset `attach_dataset` / `item_fields` → forward sampler tap → `loss_term` → `loss + w·term` → backward. The term ALONE gives a non-zero gradient on the heads, each layer's `value_proj`, `bev_pool.proj`, the 0.25 m encoder and the trunk (DESIGN sec. 5).
* **Zero controls (EXACT 0.0):** dose 0 gives gradient exactly 0.0 on the heads; an unlabelled batch gives loss and head gradient exactly 0.0; an invalid waypoint carries exactly 0.0 gradient.
* **Deleted-emission mutations (RED):** per `mutlogs/` of the build (the build's own record).
* **Lever OFF is A1X-C:** no new state_dict key, no moved init (forked RNG), every eval forward bit-identical to the OFF build.
* **Default disables nothing silently:** `--w-r10-wps` defaults to 0.0; the `r10wps` profile names the switch, the weight, the labels and the md5, and `pin_args` refuses each orphan combination (both directions); the gate's `launch_gate` tests pin the profile (`tests/test_r10_wps_gate.py`).
* **Warm restart:** only the heads' tensors may be missing from A1's `ckpt.pt`; the optimiser is re-keyed by position; the EMA shadow gains the heads (`refcv10_wps_resume.py`).
* **Store identity:** the md5 `ceb7b71efd25380668620c55f7fab147` is a required VALUE of the profile (MEASURED: `r10_wps_navtrain.build.json`; re-read on Thor, match).
* **Label fidelity vs PDM's own drivable test:** a parity read is running in parallel (result path TBD by the MM). Until it is banked the drivable label is checked only against the human's own path (593,567 of 593,567 drivable, 0 occupied, MEASURED, `NAVTRAIN_FULL.md`), which shows agreement with the ego, not that the boxes or polygons equal PDM's. A parity disagreement above the MM's tolerance voids the DAC prediction's reading, not the arm.
* **Open items the MM must close before a token can PASS:** `R10W-PREREG` (this file) and `R10W-CALIBRATION` (sec. 2).

## 5. Reads and replicates
One navtest read of R10-WPS and A1X-C on the same 12,146 tokens, B_POD backend with its K0-POD identity control, both inference seeds. A1X-C's read is the matched control (the S1a read). The lever claim needs a training-seed replicate (S3). The val drivable-AUROC read (prediction 2) is a perception read on the val fan and names its own n.

## 6. What NOT to conclude
* A PASS says the lever moved navtest PDMS over A1X-C **at this one training seed**; it is not a lever claim before the replicate.
* A high `r10_wps_drv_auroc` says the head learned the **waypoint-centre** label. DAC is a four-corner test; the head can score well on the label and not move DAC (DESIGN sec. 7 item 4). The arm's DAC / NC / TTC read is the test.
* A NULL says this label set at this dose did not help the sampled BEV; it does not say scene supervision cannot. The lever is bounded at the DAC deficit, not at PDMS.
* Occupancy and distance at 3-4 s rest on a one-frame BEV with no velocity. A flat occupancy AUROC is expected (HYPOTHESIS), not a failure of the build.
* Slots 6-7 (5 s, 6 s) are never labelled, and waypoints outside the 60 m x ±16 m grid are not supervised: far slots at speed carry little (`r10_wps_inside_frac`).

## 7. Cost, the labels, and every choice the build fixed
**Cost.** The heads are 17,155 parameters per sampler layer at d_model 256 (DESIGN sec. 1; A1X-C's layer count is UNVERIFIED here, DESIGN names 2 for the smoke rig); the loss is a few `Linear` on `[B, d, N, S]`. ESTIMATED well under 1 % of A1's 9.146 s/step (INHERITED from `PREREG_R10BEV.md` sec. 7); `s/step` must be read at G-LIVE. The calibration costs 6 readings (restricted to `r10_wps` + rest, ESTIMATED minutes each, UNMEASURED). No labeller runs in training (offline store).
**The store (MEASURED, `NAVTRAIN_FULL.md`):** md5 `ceb7b71efd25380668620c55f7fab147`, 1,023,049,813 bytes, 99,400 of 99,400 trainer tokens, 0 failed, 29,461,191 agent boxes, k_max 278 per frame, 355 polygons with holes ignored; on Thor at `/home/nvidia/r8ns/nt/labels/r10_wps/r10_wps_navtrain.zip` (the argv's `--r10-wps-labels` path; the profile leaves the path free and pins the md5).
**Choices the build fixed (DESIGN secs. 2-3; each is a constant in `refcv10_wps*.py` the MM can overrule):**
1. **Frame:** the planner's 60 m x ±16 m at 0.25 m labels, the sampler's grid is the same extent at 0.5 m.
2. **Slots 6-7 unlabelled:** NAVSIM stores 8 future frames = PDM's 4 s horizon; slot s at 0.5, 1, 1.5, 2, 3, 4 s reads OpenScene frame 1, 2, 3, 4, 6, 8; 5 s and 6 s are never labelled.
3. **Occupied = `d ≤ 1.149 m` proxy:** an ego-width disc (NAVSIM ego half-width) at the waypoint touches an agent box at that waypoint's own time; PDM scores the oriented box (needs a heading), and the NAVSIM waypoint is the rear axle.
4. **Drivable:** the nearest cell at the waypoint centre; `drv` = the PDM drivable layers, not R10-BEV's `road` class.
5. **Sub-weights 1/1/1** (drivable BCE, occupied BCE, distance L1), sealed in the frozen config; no class weights (calibrated probabilities for a later veto).
6. **Multiple taps pooled:** a layer tapped more than once per forward (classifier pass, ctrl pass, `_r8_split` chunks) is pooled sample-weighted into that layer's mean; the loss is the mean over layers.
7. **`k_max` 278** on the real store (the pilot's 112 was a 25-token sample).
8. **Heads not detached; trunk-attached** (the E2 lesson: the ADVERSE row reads CAP-1 / lateral first).
9. **The SAM3 8-class map head and every other A1X-C term** are left exactly as A1X-C has them.
10. **Fixed dose, controller OFF** (sec. 2, PROPOSED); A1X-C's grad-share argv is unchanged (OQ-1).

## 8. MM seal amendments (MM 4a3d05, 2026-12-06, pre-data: no R10-WPS training step, calibration reading or read exists)
The MM seals this card with the amendments below. The seal is this file's git blob, written into `launch_gate._R10W_PREREG_BLOB` (open item `R10W-PREREG`). Where sec. 1-7 and this section disagree, this section wins.

**Since drafting (MEASURED, all landed on `agent/arch-inf-20260803`):**
* **The label store is v2** (`D-R10-WPS-STORE-2`, 61fe4a59): md5 `a47f58b5a04e81a23cb1480df5814daf`, 99,400 of 99,400 trainer tokens, 0 failed, ego audit 593,567 / 593,567 drivable. On Thor at `/home/nvidia/r8ns/nt/labels/r10_wps/r10_wps_navtrain_v2.zip`, md5 re-read on Thor. The v1 store (`ceb7b71e...`) quoted in sec. 7 is SUPERSEDED. The reader refuses it (no `drv_def`), and its Thor copy is deleted.
* **`drv` now equals DAC's own drivable predicate** (`drv_def` = `pdm_dac_cellcentre/2`). A cell is drivable iff its centre lies strictly inside a ROADBLOCK, INTERSECTION or CARPARK_AREA polygon, holes respected. DAC's drivable index set in v1.1 `pdm_scorer.py:251-259` is {ROADBLOCK, INTERSECTION, DRIVABLE_AREA, CARPARK_AREA}; LANE / LANE_CONNECTOR feed only the multiple-lanes / on-route checks. The pre-registered parity re-run PASSED: agreement 1.0 over 64,174,080 cells on 2,089 fresh tokens, 0 disagreements (`PDM_PARITY_V2.md`). Sec. 2's CAP-4 text ("ROADBLOCK, ROADBLOCK_CONNECTOR, ...") and sec. 7 choice 4 are superseded by this definition.
* **The calibration tool exists** (`D-R10-WPS-CAL-TOOL-1`, 00bd2254): `stack/scripts/r10wps_calibrate.py` + `r10wps_provider.py`. It uses the same `map_dose_ctl.solve` as every dose controller and never writes the argv. CPU-tested only.

**S1. Bars.**
* LEVER-PASS, the CAP GUARD, the five outcomes (PASS / NULL / ADVERSE / FAIL-BUILD / INVALID-DOSE) and the two predictions are sealed AS WRITTEN in sec. 2-3, with the definitions above.
* F_inf is as in `PREREG_R10SCR.md` sec. 8 S1, MEASURED from A1X-C's own read before R10-WPS's read is opened.
* Every separated-worse row, on any slice with any n, goes to the PI.
* The named next arms are ADOPTED: NULL -> the four-corner ego-box drivable label; ADVERSE -> w_cal / 3; INVALID-DOSE -> re-calibrate on 12 readings.

**S2. Dose: the FIXED calibrated weight, the P4 generic controller OFF (sec. 2's proposal, ADOPTED).**
1. Calibration as sec. 2 items 1-4, with `r10wps_calibrate.py` on the minted argv and the v2 store, from A1's step-12,478 `ckpt.pt`. The record: 6 readings, sd, s_cal, w_cal (3 sf), the clip. It is banked in the repo before `_R10W_DOSE_CAL` is written.
2. **OQ-1, decided: (b), with A1X-C's two rows kept.** Option (a) cannot work: with A1X-C's `--grad-share-terms tac_v6,map_hires` the `r10_wps` share is never separated (it folds into `gs_*_rest`), so the DOSE-MEAN check would have no reading at all. The arm's argv therefore names:
   - `--grad-share-terms tac_v6,map_hires,r10_wps`;
   - `--grad-share-at 13750,16250,18700,21250,23750,24950`. These are 6 rows after the first 1,000 steps of the warm restart from 12,478. They include A1X-C's 18,700 and 24,950, so those two stay paired with A1X-C's readings.
   This is an INSTRUMENT change, not a lever. It is admissible only with this control: a CPU test that N training steps with and without an extra grad-share reading give bit-identical parameters. If they are not bit-identical (e.g. the replay consumes RNG), that is REPORTED: the arm then differs from A1X-C by the reading schedule as well as the lever. That difference is training-run noise, which the replicate floor (`H-ESTIM-SEED-1`) is there to bound. It is never hidden.
   Cost: up to 4 readings more than A1X-C, ESTIMATED <= 500 s each (R10-BEV's figure), and READ at G-LIVE's cost row.
3. **DOSE-MEAN validity (sealed):** the MEAN of the 6 `r10_wps` trunk-share readings must lie in [0.05, 0.15]; outside it the arm is INVALID-DOSE. Reported beside it: each reading and the fraction in band.

**S3. Sec. 7 choices 1-3 and 5-9: ADOPTED as built.** Choice 4 is replaced by the v2 definition above. Choice 10 is replaced by S2.2.

**S4. The read.**
* One navtest read of R10-WPS beside A1X-C's matched read on the same 12,146 tokens, B_POD with its K0-POD identity control, both inference seeds, paired log-cluster bootstrap (B 2000, seed 0). It answers *another draw of tokens* only. The PASS claim waits for S3's training-seed replicate.
* Prediction 2 (val `r10_wps_drv_auroc` >= 0.90 on the FINAL fan) is a perception read; NOT TESTED if not run.
* **Mechanism read, registered now (from `D-EP3-P6-1`, before any R10-WPS data).** Re-run the landed E-P3 probe (`2026-12-04-refcv10-plan/ep23/code/`, same tokens, same probe, same seed) on R10-WPS's final trunk and on A1X-C's final trunk.
  - Prediction: the drivable AUROC of R10-WPS minus A1X-C has paired CI-lo > 0.
  - Secondary, reported, not a bar: how much of E-P3's +0.090 gap to frozen DINOv3 it closes.
  - It is a mechanism read, never part of LEVER-PASS. It needs its own pod GPU time (~0.5 GPU-h, ESTIMATED from E-P3).

**S5. Before a token can PASS, and the order.**
* Before PASS:
  - `R10W-PREREG` (this blob);
  - `R10W-CALIBRATION` (the banked record; w_cal in `_R10W_DOSE_CAL` and the argv);
  - the S2.2 profile and argv edit landed with its bit-identity test;
  - the v2 store md5 in the argv (done in 61fe4a59);
  - G-LIVE reads `r10_wps_n_labelled` == `r10_wps_n_windows` on every row, a non-zero gradient on the heads, `value_proj` and the BEV branch, and the term's `s/step`. The PI's cost approval is re-checked against that `s/step`.
* **Order (PI, 2026-12-06: "build now, train after the approved S2 arms").** R10-WPS trains after R10-SCR and R10-BEV on Thor. Its calibration may run earlier, on any GPU slot that does not delay them.
