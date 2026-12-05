# PREREG R10-BEV — a BEV semantic head on the planner's own BEV, NAVSIM labels (refcv10 L3)  ·  **DRAFT 2026-12-05 (pre-data; NOT sealed)**

Drafted 2026-12-05 by the Architecture & Inference build agent for the Master Mind (MM). The MM seals it (writes its git blob into `launch_gate._R10B_PREREG_BLOB`, closing open item `R10B-PREREG`) before any launch. Nothing here has been run on Thor, a pod, or NAVSIM-scale data, and the build's own tests have NOT been executed (`logs/STATUS.md`). Evidence classes: MEASURED (this build, `logs/`), INHERITED (plan / registry, not re-verified here), ESTIMATED, HYPOTHESIS.
Sources: `REFCV10_PLAN.md` §3 L3, §4.1 row S2, §4.2 branch F (05101748; E3 FAILED, `D-E3-VERDICT-1`, so branch F applies); `CAPABILITY_CRITERIA.md` §0.5 (GUARD) and CAP-4 / CAP-9; the NAVSIM devkit `transfuser_features.py` / `transfuser_config.py` / `transfuser_model.py` (read on the dev box, v2.0).
The pattern is `PREREG_R10SCR.md` (sealed 2026-12-05): §8 below is left empty for the MM's seal amendments.

## 1. Question and the ONE lever
Does supervising **the BEV that the decoder's `bev_wp` samples** (A1's own pooled `map_hires_pool` BEV, `[B, 96, 120, 64]`) with **NAVSIM BEV-semantic labels** raise NAVSIM v1.1 navtest PDMS over A1X-C, through a better DAC?

* Arm **R10-BEV** = `nt-a1x-cont-s0`'s argv + exactly ONE lever (`--r10-bev-sem`, with its INITIAL dose `--w-r10-bev-sem 1.0`, the dose controller's four flags `--r10-bev-share-*` / `--r10-bev-w-bounds` (sec. 7 item 5) and the lever's own plumbing flags `--r10-bev-labels` / `--r10-bev-labels-md5`). `ARGV_r10bev_s0.json` + `ARGV_DIFF_vs_A1XC.txt` show the whole difference (only `--out`, the run name and the lever's flags).
* **Control = A1X-C** (`nt-a1x-cont-s0`): same seed 0, same warm restart from A1's step-12,478 `ckpt.pt`, same schedule (24,956 steps, cosine re-spanned), same data, same EMA. R10-BEV trains the same number of steps from the same state.
* What the lever changes, and nothing else:
  1. one new head on `out['perception']['bev_feats']`: conv3x3 (96 to 64) + ReLU + conv1x1 (64 to 7) + bilinear x2 upsample = TransFuser's own BEV-semantic head recipe (`transfuser_model.py`), **55,815 parameters** (96·64·9 + 64 + 64·7 + 7). Output `[B, 7, 240, 128]`: x forward 0..60 m, y ±16 m, 0.25 m cells, the planner BEV's own extent at 2x its 0.5 m resolution;
  2. one new loss term: mean cross-entropy over the labelled windows, `ignore_index = 255`, no class weights (TransFuser's `F.cross_entropy`), x `--w-r10-bev-sem`. The head is **not detached**: the CE reaches the BEV projection, the 0.25 m BEV encoder, the lift and the trunk;
  3. **labels:** the 7 NAVSIM/TransFuser classes, one uint8 map per NAVSIM token at t0 (background, road, walkway, centerline, static objects, vehicles, pedestrians), built offline from the nuPlan map + the t0 annotations by TransFuser's own rasteriser logic in the planner's frame (`refcv10_bevsem_labels.py`; identical to the devkit's builder at the devkit's frame: test written, not yet run).
* The head is **training-only**: it is called by `loss_term` and nowhere else. Every eval forward, and every inference, is A1X-C's forward bit for bit (test written, not yet run). The pooled BEV is what changes, through the gradient.
* Inference inputs are vision + nav + measured ego motion. Labels use the map and the annotations (privileged), at label time only. No goal input, no situation-classifier output, no ego channel is added.
* Unavoidable cost the lever carries: an offline label build (§7) and a warm-restart route that admits the new head's four tensors (`refcv10_bev_resume.py`, narrow and tested).

## 2. Bars (copied from the plan; PROPOSED, the MM seals)
**LEVER-PASS** (`REFCV10_PLAN.md` §4.1 row S2):
* navtest paired Δ vs A1X-C, CI-lo > 0 at **log AND drive level**, at **both inference seeds** (refc samples); and
* mean Δ ≥ max(1.0, 2 × F_inf), F_inf defined as in `PREREG_R10SCR.md` §8 S1 (|mean PDMS(seed 0) − mean PDMS(seed 1)| of A1X-C's final checkpoint on the same 12,146 tokens, PDMS points ×100); and
* **guard:** none of NC, DAC, TTC, EP separated worse than A1X-C (paired CI-hi < 0).

**CAP GUARD** (`CAPABILITY_CRITERIA.md` §0.5, binding from S2): R10-BEV must not be **separated worse** than A1X-C on **any capability slice with n ≥ 50** (paired CI-hi < 0 at both inference seeds), CAP-1 … CAP-9. Slices with n < 50 are UNDERPOWERED and decide nothing.

**The capabilities this lever is expected to move, named in advance (reported per capability, never pooled; slice n, estimator, tier):**
* **CAP-4 stay in road** (DAC; off-road rate; max distance outside the drivable area). A1 reads DAC 93.03 and the TARGET is 97.0 (CAP0, MEASURED); the plan bounds the lever at the DAC deficit, ≤ 3.2 to DD v1 and 4.9 to P6 (MEASURED / PUBLISHED). Expected sign: **DAC up**.
* **CAP-9 driving in free space without road markings** (A1: PDMS 65.1, n 91, MEASURED, CAP0): a BEV that carries road / walkway / static-object content is the most direct candidate for it. Expected sign: up; n = 91, so it decides nothing below its own power and is reported with its n.
* CAP-1 (keeping lane) and CAP-3 (turn DAC) share the same BEV; they are reported and guarded.
* ADE/FDE to the human are reported, never a bar.

**Two predictions registered before any data (HYPOTHESIS, `REFCV10_PLAN.md` L3):**
1. **DAC rises**: R10-BEV's navtest DAC minus A1X-C's has paired CI-lo > 0 at both inference seeds.
2. **The `bev_wp` knockout cost rises.** Cost = PDMS(model) − PDMS(model with the `bev_wp` gates zeroed), the X3 instrument (A1: **+23.37**, `X3_VERDICT.json`, MEASURED; refcv8: 14.02). Prediction: cost(R10-BEV) − cost(A1X-C) has paired CI-lo > 0 on the same tokens. ⚠ This needs an X3-style read of BOTH arms (~4–8 A5000-h each, ESTIMATED from X2/X3) and **a separate PI go for any NAVSIM read** (plan §4.2 item 2). It is a mechanism read, not part of LEVER-PASS: if it is not run, LEVER-PASS and the CAP GUARD are still decided, and the prediction is reported as NOT TESTED.

Reporting rules that travel with the read (CLAUDE.md): all four metric families per eval (longitudinal, lateral, tactical, strategic: STRATEGIC reported per its status at the read, never silently omitted); estimator named (paired log-cluster bootstrap, B 2000, the question answered is *another draw of tokens*, not *another training run*); tier stamped (NAVSIM v1.1 navtest, non-reactive open loop = T1-family); **every separated-worse row goes to the PI**. In-run, the head's own `r10_bev_sem_miou` and per-class IoU on the training windows are LOG rows (telemetry that the head learns the labels), never a bar.

## 3. Outcomes, all four committed in advance
| outcome | rule | what follows |
|---|---|---|
| **PASS** | LEVER-PASS and the CAP GUARD both hold | the lever enters S3 (the refcv10 main run). The **claim** (H-R10-BEV-1) waits for a seed-1 replicate, which S3's two-seed design supplies (H-ESTIM-SEED-1: a separated CI from one training seed is necessary, not sufficient). Both registered predictions are then read for the mechanism (the knockout read needs its PI go). |
| **NULL** | the guard holds but LEVER-PASS fails (Δ not separated, or Δ below the floor) | **not admitted. Named next arm (plan §4.1 row S2, branch F: E3 failed so refcv9's map head is not available): the built, never-run WP-B agent-token index (`E-REFCV6-B`).** Before writing the verdict the agent answers Rule Zero 4: what is the cheapest experiment that could still make this work, and was it run. Candidates, none run here: a larger dose (§7), the lift-valid mask on the loss (§7), the NAVSIM-native 32 m x ±32 m label frame (§7), the 8-class SAM3 head's own cells as the label target. |
| **ADVERSE** | the guard fails: any of NC, DAC, TTC, EP, or any CAP slice with n ≥ 50, separated worse | not admitted; every failing row goes to the PI. **Named next arm: a lower BEV dose target** (the plan's own named response), read against the refcv9 E2 lesson: an undosed map loss pulled the shared trunk and cost lateral (`H-R9-E2-ABL` / `-WISE`, MEASURED). The first rows to read are CAP-1 / lateral. |
| **FAIL-BUILD** | the run's own G-LIVE reading shows `r10_bev_n_labelled` < the batch on any logged row, or a head tensor, or the BEV branch, at exactly 0.0 gradient from the term, or `r10_bev_sem` absent / non-finite | the arm did not test the lever. It is a launch/ops failure, not a refutation; fix and relaunch (Rule Zero: a refutation is a waypoint). |

Rule Zero applies in both directions: a miss is reported as written and the next arm runs in the same turn; a bar is never moved after the data.

## 4. Controls that must read as registered (all WRITTEN as tests; NONE EXECUTED yet — the memory gate never opened, `logs/STATUS.md`; read every "tested" below as "a test exists")
* **Reachability (CLAUDE.md "built, tested, unreachable"):** argparse (`add_arguments`) → `pin_args` → `attach` → `model._perception.r10_bev_sem` → dataset `attach_dataset` / `item_fields` → forward `out['perception']['bev_feats']` → `loss_term` → `loss + w·term` → backward. The term ALONE gives a non-zero gradient on the head, `bev_pool.proj`, the 0.25 m encoder and the trunk (`tests/test_r10_bevsem.py::test_GREEN_*`). Hop table with file and line in `README.md`.
* **Zero controls (EXACT 0.0):** dose 0 gives gradient exactly 0.0 on the head; an unlabelled batch gives loss exactly 0.0 and gradient exactly 0.0 on the head AND the BEV branch (attached zero, never an absent key); ignored cells carry exactly 0.0 gradient.
* **Deleted-emission mutations (RED):** (a) `loss_term` returning None makes the reachability check fail by name; (b) the trainer's call line deleted fails the needle check; (c) a detached `bev_feats` leaves the head trained and the BEV branch at exactly 0.0, and the check names `bev_pool.proj.0.weight`.
* **Lever OFF is A1X-C:** no new state_dict key, no moved init (the head's draws run in a forked RNG with a dedicated seed), the eval loss and the training forward at dose 0 are bit-identical to the OFF build (tests).
* **Label fidelity:** the rasteriser equals the devkit's TransFuser builder at the devkit's frame bit for bit — a transcription arm in the unit tests (SYNTHETIC) and `tools/bevsem_devkit_parity.py` on REAL navtest tokens (`logs/bevsem_devkit_parity.json`, §7). Orientation known value against `BEVGrid`'s own cell centres; a swapped-axis mutation goes RED.
* **Default disables nothing silently:** `--w-r10-bev-sem` defaults to 0.0 and the `r10bev` profile names the switch, the weight, the labels and the md5; the pin refuses each of the four without the others (tests, both directions).
* **Warm restart:** only `_perception.r10_bev_sem.*` (4 tensors) may be missing from A1's `ckpt.pt`; optimiser moments re-keyed by position; EMA shadow gains exactly the new tensors (tests).
* **Open items the MM must close before a token can PASS:** `R10B-PREREG` (this file) and `R10B-LABELS` (§7).

## 5. Reads and replicates
One navtest read of R10-BEV and A1X-C on the same 12,146 tokens, B_POD backend with its K0-POD identity control, both inference seeds. A1X-C's read is the matched control (it is already the S1a read). The lever claim needs a training-seed replicate (S3).

## 6. What NOT to conclude
* A PASS says the lever moved navtest PDMS over A1X-C **at this one training seed**; it is not a lever claim before the replicate.
* REFe's drivable-area auxiliary head did not help (P7: −0.12 [−0.51, +0.28] vs P6, MEASURED). That head fed nothing at inference; here the decoder **samples** this BEV at its waypoints, a measured load-bearing path (+23.37). A NULL here says this label set at this dose did not help the sampled BEV, not that BEV supervision cannot.
* A1's BEV already carries 23.37 PDMS UNLABELLED (MEASURED). What this lever adds is content, not a channel.
* The head is on the camera-lifted BEV (no LiDAR): TransFuser's own BEV is camera + LiDAR, so DD's +32.0 grounding value (PUBLISHED, ranking only) is an upper reference, not a forecast.

## 7. Cost, the labels, and every choice the plan does not fix
**Cost.** The head adds 55,815 parameters; one 3x3 conv and one 1x1 conv on `[16, 96, 120, 64]` plus a CE on `[16, 7, 240, 128]`. ESTIMATED < 1 % of A1's 9.146 s/step (MEASURED on Thor), i.e. the arm stays inside the plan's ≈ 34 Thor-h (A1 basis + 2 h bind). The cost estimate is ARITHMETIC, not a Thor measurement: `s/step` must be read at G-LIVE. No labeller runs during training (the labels are offline), so there is no CPU term of R10-SCR's kind.

**Labels: size and build cost.** See `README.md` "Label size and cost" and `logs/bevsem_devkit_parity.json` for the numbers and what class of evidence each is.

**Choices the plan does not fix (the build took the most literal reading; each is a flag-free constant in `refcv10_bevsem*.py` the MM can overrule; ALL are listed in the hand-back):**
1. **Label frame:** the planner's 60 m x ±16 m at 0.25 m (240 x 128), NOT TransFuser's 32 m x ±32 m (128 x 256). Reason: the head sits on the planner BEV, which is 60 x ±16. The 32 m frame would leave 28 m of the sampled BEV unsupervised and supervise 16 m of lateral extent the planner never samples.
2. **Label resolution / head upsample:** 0.25 m labels, head x2 bilinear upsample from the 0.5 m pooled BEV (TransFuser's `bev_upsample_factor = 2`, `bev_pixel_size = 0.25`).
3. **Head capacity:** TransFuser's head, hidden 64.
4. **Camera-unobserved cells are supervised** (the map is privileged and sees behind occluders), as TransFuser's LiDAR BEV is. The existing 10 cm map loss masks by `map_hires_lift_valid`; this one does not. A masked variant is the first NULL candidate.
5. **Dose (BUILT in package_v3, per the plan's L3 "under the existing map-share dose controller"):** the loss is dosed by a second instance of the K2DC controller design, `tanitad/train/bev_dose_ctl.py`, attached to the `r10_bev_sem` term (`map_dose_ctl.py` is untouched; `grad_share.TERMS` gains `r10_bev_sem` last). It holds the term's share of the `trunk` gradient by re-solving `model._w_r10_bev_sem` every `--r10-bev-share-every` steps; `--w-r10-bev-sem` is the INITIAL weight (1.0). Flags (default OFF): `--r10-bev-share-target` (None), `--r10-bev-share-every` (250), `--r10-bev-share-group` (trunk), `--r10-bev-w-bounds` (0.1,10); the argv names all four and the `r10bev` profile pins their values. **PROPOSED, NOT SEALED: target 0.10, bounds 0.1,10, every 250** (0.10 = K2DC's target; source and caveats in `K2DC_R10BEV_DESIGN.md` sec. 3-4: the dead-beat controller did not hold a 0.02 target in the refcv9 reads, and the reading costs ~500 s ESTIMATED, 50 firings on this warm restart). Rows: `dcbp_*` probe, `dcb_*` decision. Tests: `tests/test_r10_bev_dose_ctl.py` (reachability argv -> controller -> weight on the term -> loss, a non-zero update off target, an exact static-weight control with the controller off, mutations), results in `TESTS_K2DC.md`. The MM seals the target in sec. 8.
6. **Loss form:** unweighted mean CE (TransFuser). Class imbalance (background and road dominate) is not corrected.
7. **Gradient path:** attached to the trunk (the 2026-09-17 R3 precedent), the case the E2 lesson warns about (§3 ADVERSE).
8. **Coverage floor** 0.999 of windows (a gap refuses the launch; a masked window is a counted silent subset).
9. **Label build host and corpus:** the builder needs the OpenScene navtrain logs and the nuPlan maps on a NAVSIM build. Thor's v1.1 copy was not readable from here; the dev box has the v2.0 devkit and the maps and the navtest logs only. WHERE the navtrain logs live on Thor is UNVERIFIED (open item `R10B-LABELS`).
10. **The old 8-class SAM3 head** (`--map-hires on --w-map-hires 1.0`, zero supervised cells under `--map-min-coverage 0.0`) is left exactly as A1X-C has it, dead. Re-using its refine head for NAVSIM labels would change the class set to SAM3's, not TransFuser's; not done.

## 8. MM seal amendments
*(empty; the MM adds its pre-data amendments here, as for R10-SCR.)*
