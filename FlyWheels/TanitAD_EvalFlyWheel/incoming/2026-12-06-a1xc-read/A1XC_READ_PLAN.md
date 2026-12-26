# A1XC_READ_PLAN: the read of A1X-C (`nt-a1x-cont-s0`), prep only

Written 2026-12-06 by the EvalFlyWheel build agent. **Nothing here ran on a GPU; nothing was written to Thor or the pod.** Evidence classes: MEASURED (artifact named) / INHERITED / ESTIMATED.
Tier of every number the kit produces: **NAVSIM v1.1 PDMS, T1-family, non-reactive open loop, backend B_POD** (RTX A5000 roll + pod CPU scorer).
Sealed procedure: `TanitAD Research Lab/Architecture & Inference/Research/2026-10-21-nt-decide/PREREG_NT_DECIDE_AMENDMENT2.md` (A2) and `…AMENDMENT3.md` (A3), on `PREREG_NT_DECIDE.md` (P) + `AMENDMENT_ACK_NT.txt` (L_D 84.5).

## 0. Headline
* **State:** A1X-C FINISHED (MEASURED, Thor `/home/nvidia/r8ns/nt/runs/nt-a1x-cont-s0/summary.json`: `done true`, `final_step 24956`, zerograd `PASS`, `n_untrained 0`). All 8 registered snapshot files present (4 EMA + 4 RAW, 403 MB each). Extra `ckpt_{,ema_}15000` and `20000` exist and are **not** in the registered set: ignored.
* **Kit state:** reader + rules + pod scripts built, unit-tested (25 pass), dry-run on the dev-box CPU with real banked CSVs passes, every input path resolves (pod 0 missing, Thor 0 missing, dev 0 missing). `results/dry_run/`.
* **Not launchable until the MM decides 3 items (section 5):** placement, the R2 carry-over (the reader refuses without `--r2`), and the `AMENDMENT_ACK_A1XC.txt` go file (the navtest launcher refuses without it). Selection/sample reads need none of these but the placement.
* **Recommendation:** run on **B_POD**, not Thor. A1's sample reads, A0's and A1's navtest reads and the floors are all banked on B_POD; K0-POD showed per-token agreement across GPUs is only ~56 % (MEASURED, `results/k0pod/README.md`), so a Thor read cannot be paired with them (A1 ADDENDUM2 P3). Pod wall ≈ 6 h to the navtest verdict, ~3.8 GPU-h, ≈ 1.3 USD (ESTIMATED, section 6).

## 1. The sealed procedure (quoted with file:line)
| item | sealed text | file:line |
|---|---|---|
| arm | A1's final `ckpt.pt` (step 12,478) copied into a NEW `--out`, md5-verified; cosine to 24,956; LR factor 0.5328 at 12,478; tf ratio 0.25 -> 0.625; EMA 0.9998 carries over; seed 0, batch 16 | A2:17-28 |
| snapshots | EMA **and** RAW at 15,598 / 18,717 / 21,837 / 24,956 (2.5/3/3.5/4 epochs), each read after training on the registered navtrain sample (R8_LEGAL, inference seeds 0 and 1), "same bridge and scorer as A1's" | A2:32-34 |
| choice | EMA snapshot with the highest two-seed mean sample PDMS over the 4 new EMA **and A1's EMA-12,478 incumbent** (banked two-seed mean **89.5667**); exact tie -> earlier step; **RAW never chosen** | A2:35-36 |
| incumbent wins | **no navtest read**; outcome NO-SAMPLE-GAIN with every snapshot's numbers | A2:37-38 |
| F_inf,X | mean over the **four new EMA** snapshots of \|PDMS_s0 - PDMS_s1\| | A2:39 |
| plateau | EMA(24,956) - EMA(18,717) <= max(2 x F_inf,X, 1.0) PDMS on the sample | A2:40 |
| navtest read | **ONE** read of the chosen snapshot, 12,146 tokens, R8_LEGAL, seeds 0 and 1, **after every control passed**; no second read | A2:43-44 |
| outcome | P_X = navtest PDMS x100 (mean over inference seeds). P 4.1 re-applied unchanged with P := P_X and plateau := extension plateau: DATA (P_X >= 84.5 and paired A1X - A0 above 0 at log_name **and** nuplan_drive) / SENSORS-BACKBONE (P_X <= 75.0 and plateau) / BOTH (75 < P_X < 84.5 and plateau) / UNDERTRAINED (P_X < 84.5 and plateau fails) | A2:45-50; P:58-65 |
| beside, never deciding | paired A1X - A1 delta + interval; the 4.2 split with P_X (D, D_M, residual); the four metric families of A1X vs A1 (A2 text: "against the human log") | A2:51-53; P:67-84 |
| band | if \|P_X - 84.5\| <= 1.0 or \|P_X - 75.0\| <= 1.0: **BAND**, no verdict; an A1X-C training-seed replicate (~32 h) is a named PI compute item | A2:54-57 |
| controls | all P section 6 controls plus R1 staging, R2 resume, **R3 (restated by A3)**, R4 zero-grad gate, launch gate | A2:58-72 |
| R3 restated | R3-LR observed at the first row after 12,478 (step 12,500, 0.5313); R3-SCHED from `config.json` (0.5328); R3-TF derived (0.625) | A3:17-29 |
| estimator | `navsim_bars8.pair_record` -> `paired_log_cluster_bootstrap`, single-stage, B 2000, seed 0, cluster log_name, sensitivity nuplan_drive, >= 8 clusters; "separated" = excludes 0 at both | P:117-121 |
| forbidden | changing snapshots / selection / plateau / outcome map after any A1X-C read; reading navtest before controls; calling it a fresh 4-epoch run | A2:74-77; A3:46-47 |

**Controls, and where each stands**
| control | known value | status for this kit |
|---|---|---|
| R1 staging | staged md5 == A1's, A1 dir unchanged | MEASURED PASS: Thor `a1x_stage_record.json` `R1_PASS` (ckpt.pt md5 ab27768c..., before == after) |
| R2 resume at 12,478, EMA restored bit-exact | resume record | PARTIAL: `train.log` lines 45-46, 84 show resume at step 12,478 and EMA "resumed at 12478 updates"; the bit-exact EMA compare record was **not located** by me: UNVERIFIED, MM to point at it |
| R3 (A3) | LR 0.5313 / 0.5328 / tf 0.625 | MEASURED PASS: Thor `a1x_r3.json` `R3_PASS` (observed 0.531387; derived tf 0.62498) |
| R4 zero-grad | `n_untrained 0` | MEASURED PASS: `summary.json` (822 registered, 801 trained, allow-list used) |
| K8 launch gate | PASS token | `summary.json` `gate_token` .../gate_bde8fb192c0c_nt-a1x-cont-s0/PASS_bde8fb192c0c.json (path recorded; file not opened) |
| K0 warm-start identity, K1-K4 | A1's, pre-launch | K0 does not apply to a warm restart (R1/R2 replace it); K1-K4 ride on A1's `CONTROLS_B_final.json` (same data): INHERITED, MM to confirm this reading |
| K0-POD (backend) | A0 sample 76.52/75.75 within +-1.36 of Thor | MEASURED PASS 12-03, `results/k0pod/K0_POD.json`; **reused, not re-run** |
| K5 | BLIND < STOP; wrong-token turn cell < legal | **kit runs it** on the chosen snapshot (`pod_a1xc_ctrl.sh`); STOP re-score reused: 67.5714 (MEASURED, `results/controls_pod/README.md`) |
| K6 | self-pair 0.0 [0,0]; shuffle widens | kit: `nt_k6.py` on the chosen CSV, and again inside the reader on navtest |
| K7 | trunk drifted from theta_DEC; P-GRAD rows at 18,700 / 24,950 | kit: `nt_controls.py k7-trunk` (+ mutation arm must be RED); metrics rows exist (MEASURED: `gs_` rows present, 2 hits) |
| known values re-read | incumbent 89.5667; A1 navtest 83.3449/83.2153; A0 70.0815/70.2211 | kit reader refuses (`STOPPED_CONTROL_FAILED`) if any misses (MEASURED to pass on the banked CSVs in the dry run) |

## 2. What A1's own reads used (the kit mirrors it)
* **Backend:** the **RunPod A5000 pod, B_POD** (A1 ADDENDUM2/3 P1-P6, `AMENDMENT_ACK_X2X3_ADDENDUM{2,3}_POD.txt`). The original Thor plan (RUNBOOK_X2X3) was replaced before any number existed.
* **"Sample" set** = the registered navtrain selection sample: `/workspace/r8ns/navtrain/NAVTRAIN_SAMPLE_TOKENS.json`, **2,089 tokens / 30 log clusters**, inputs `navtrain_sample_inputs.json.gz`, frame bank `navtrain/frame_bank`, metric cache `navtrain/nsexp/r8sel_navtrain`. Held out of training.
* **Tools:** roll = `x2x3_roll_sample.sh` -> `r8ns_bridge_wrap.py` (`--split navtrain --arms R8_LEGAL,R8_LEGAL_s1`, cylinder 3-camera re-stitch, `$R/ckpt/config.json` as the bridge config); score = `x2x3_score_sample.sh` -> `navtrain_cache_score.py score --profile thor`; selection = `x2_read.py select` = `nt_decide_rules.select_snapshot`; run by `pod/pod_sel.sh` (EMA then RAW) and `pod/sel_chain.sh`.
* **Navtest:** `x2x3_navtest_read.sh` (arms R8_LEGAL + R8_LEGAL_s1, 12,146 tokens) -> `r8nt_score.py jobs` -> `thor_pool.py` (<= 3 scorers) -> `finalize`; reader `x2_read.py read`; families `paired_families_navsim.py`. Run by `pod/pod_nt.sh`, `x2_pull_read.sh`.
* **Where A1's incumbent sample PDMS lives (no re-run):**
  * repo: `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-02-nt-a1-navtest-read/results/selection_pod/{SELECTION.json,scores/r8sel_ema12478_R8_LEGAL{,_s1}/*.csv,*.counts.json}`; MEASURED **89.6729 (s0) / 89.4606 (s1), mean 89.56675**; the whole 5-snapshot table is in the same README.
  * pod: `/workspace/r8ns/nt/x2x3/sample/scores/r8sel_ema12478_R8_LEGAL{,_s1}/`; dev box: `E:/Projects/TanitAD-artifacts/mm/x2pod/SELECTION.json`.
  * A1 navtest partners (same 12,146 tokens, same backend): CSVs and seams in repo `results/x2_pod/` and `E:/Projects/TanitAD-artifacts/mm/x2pod/navtest/workspace/r8ns/nt/x2x3/navtest/{a1,a0,floors,prior}`. A1 83.3449 / 83.2153 (mean **83.2801**), A0 70.0815 / 70.2211, STOP 61.8202, PRIOR_ha0p 58.6613.
* **The four families in A1's read** (`results/x2_pod/README.md`, MEASURED): ADE; LONGITUDINAL speed MAE / along-track / accel (distance keeping UNAVAILABLE, no lead track, n 0); LATERAL cross-track / heading / pair-masked yaw rate / curvature; TACTICAL lat + lon decision agreement; STRATEGIC UNAVAILABLE n 0. Pairs A1 - A0 and A1 - PRIOR, both seeds, same 136-log bootstrap.

## 3. The four metric families (CLAUDE.md, STRATEGIC unpaused since 11-16)
| family | A1's read reported | this kit reports | gap / work item |
|---|---|---|---|
| LONGITUDINAL | speed, along-track, accel MAE | same, A1X-C vs A0, vs A1, vs PRIOR, both seeds (`paired_families_navsim.py`) | **distance keeping: instrument cannot compute.** NavSim bridge carries no lead track, n = 0. Work item: a lead-agent join from the navsim logs for the 12,146 tokens (not built; no owner yet) |
| LATERAL | cross-track, heading, masked yaw rate, curvature | same | none (unmasked yaw rate stays inadmissible on NavSim) |
| TACTICAL | lat / lon decision agreement | same | none |
| STRATEGIC | UNAVAILABLE n 0 | **UNAVAILABLE n 0, with the reason** | **work item, not a pass.** The bridge runs `strategic_off: true` (A1 seam manifest) and A1X-C's `core.strategic.gru`, `str_goal_head`, `nav_to_str`, `gstr_*` are on the zero-grad allow list (MEASURED, `summary.json`): the strategic head was never trained in A1X-C, so there is no output to score. Needs a strategic-trained arm and a bridge output; names the PI/MM item |
| (ADE) | 8 NavSim poses | same | none |
The families are computed **on navtest only** (A1 did the same); the sample reads are selection reads and are never quoted as driving. Controls P1/P2/P3 inside each file must pass or it reads INCOMPLETE.

## 4. What the kit produces
`code/a1xc_read.py select` -> `SELECTION_A1XC.json` (4 new EMA + the incumbent re-read from the banked CSVs, F_inf,X, plateau, chosen step, RAW beside, controls). `read` -> `A1XC_VERDICT.json`: P_X, outcome (BAND handled), paired A1X - A0 (both seeds, both cluster levels), A1X - A1 beside, D / D_M, sub-scores, cells, floors, S1a reading, controls. If the incumbent wins, `read` **refuses** (no navtest read exists) and the outcome is NO-SAMPLE-GAIN.
S1a reading (REFCV10_PLAN S1a, quoted): plateau holds -> length is saturated at this recipe, S3 trains ~4-epoch scale; plateau fails -> length still pays, S3 compute ask binding (>= 8 epochs). This read also fixes the **control row** every S2 arm (R10-BEV, R10-SCR) is paired against.

## 5. Ambiguities (MM decisions, not resolved here)
1. **R2 carry-over.** P 4.1 has no row for "P_X >= 84.5 but A1X - A0 not separated". A1 ruled it DATA NOT SHOWN (`AMENDMENT_ACK_X2X3.txt` R2). A2 says 4.1 is re-applied "unchanged" and is silent on R2. The reader needs `--r2 apply|raw` (no default). Options: apply (same as A1) / raw (report the rules' UNSPECIFIED string).
2. **Sample reference scale across time.** The incumbent's 89.5667 was banked 12-03 on this pod. Whether a re-roll of the same checkpoint on the pod today reproduces it is unmeasured (K0-POD showed the means agree across GPUs within Thor's own floor; same-GPU repeatability of the sampling planner is not recorded for the pod). Option: add the non-gating cross-check `a1xc_roll_sample.sh xcinc <A1 ckpt_ema_12478> R8_LEGAL` (+15 min GPU, score 13 min), reported beside. Not in the sealed text, so it cannot gate.
3. **Navtest read go.** A2:6-8 records the PI go as the compute approval of the arm; REFCV10_PLAN R1 says each NAVSIM read needs a go (~1.7 A5000-h). Confirm the go covers this read and the pod GPU-h, then write `AMENDMENT_ACK_A1XC.txt` (go text with date, blob shas of P, A2, A3, `AMENDMENT_ACK_NT.txt`, the R2 ruling). `a1xc_navtest_read.sh` refuses without it.
4. **RAW order.** A2 reads RAW; A1's ruling R3 ran EMA first and did not hold navtest for RAW. Recommend the same: RAW rolls after the navtest read, never chosen.
5. **K1-K4 / K0 reading** (section 1): confirm "covered by A1's CONTROLS_B_final + R1/R2" or order a re-run.

## 6. Compute placement
| | Option B: shared A5000 pod (recommended) | Option A: Thor slot |
|---|---|---|
| matches A1's backend | **yes** (incumbent, A0, A1, floors all banked B_POD) | **no**: pairing A1X(Thor) with banked B_POD rows breaks A1's P3; a Thor read would also need A1-incumbent, A1 and A0 re-rolled on Thor (+~3 GPU-h ESTIMATED) |
| checkpoints | copy 4 EMA now (1.6 GB, ~26 min, MEASURED rate 6.2 min/403 MB from `podxfer/run2/S2B.log`), RAW later (+26 min) | in place |
| GPU state now | `nvidia-smi`: 1 compute app (v8proof, 3.1 GB), no PRIORITY file; GPU flock `/workspace/locks/gpu.lock` (SHARING.md); load avg 17 on 7.65 cores (contended CPU) | MEASURED 98 % GPU util, a train process running; calibration and the V1 roll are about to take the lock |
| disk | pod `/` 213 GB free; A1's read left 384 MB sample + 171 MB navtest; kit ~3.2 GB ckpts + ~0.6 GB outputs | Thor `/` **25 GB free (98 %)**; the 15 GB launcher floor holds but is tight; ~0.7 GB outputs; kit would first need `x2x3` shipped (not on Thor today) |
| protocol | `PRIORITY_refcv9` file around GPU stages (done by the scripts), yield to it; read-only on others' folders | `thor_gpu.lock`, MM orders it |
**Wall times.** MEASURED on the pod from A1's logs: sample roll **15.3 min per snapshot** (2 seeds x 2,089; `pod_sel.out` + `sample/*/bridge.log` mtimes); sample score **13.4 min per seam** (`counts.json` wall_s 805.9) and ~6.8 min/seam when the pod was quiet; navtest FULL roll **85.3 min** (09:59:14 -> 11:24:33 on 12-03, `navtest/a1/{started,navtest_done}.txt`); navtest scoring A1+A0+floors ~68 min for the pool + ~15 min rescore (`pool_pod_nt.out` mtime); K5 stage ~35 min GPU+score. Thor: **no measured A1X-style read exists** (the A1 read was moved to the pod); RUNBOOK_X2X3 figures are ESTIMATED from 0.19 s/forward.
| stage (pod) | GPU h | wall (serial) | basis |
|---|---|---|---|
| copy 4 EMA Thor -> pod | 0 | 0.45 h | MEASURED rate |
| 4 EMA sample rolls + 8 scorings | 1.0 | 1.0 + 1.8 = **2.8 h** (A1: 3.5 h for 5) | MEASURED, scaled 4/5; scoring is CPU and ~1.5-2x slower on a loaded pod (ESTIMATED) |
| selection (dev box) | 0 | minutes | |
| controls K7/K6/K5 | 0.3 | **0.6 h** | MEASURED (A1: 06:47 -> 07:21Z) |
| navtest SMOKE20 + FULL roll | 1.45 | 1.5 h | MEASURED 85.3 min |
| navtest scoring (one checkpoint, 2 seeds x 4 shards) | 0 | ~0.6 h | ESTIMATED from the A1+A0+floors pool |
| reader + families (dev box) | 0 | 0.3 h | |
| **verdict path** | **~2.8 GPU-h** | **~6.2 h** | |
| RAW: copy 0.45 h, 4 rolls + 8 scorings | 1.0 | ~2 h (MEASURED 2.4 h for 5) | after the navtest read, not gating |
Cost: ~3.8 GPU-h x 0.34 USD/h = **~1.3 USD** (rate INHERITED from `/workspace/SHARING.md`; the PI tops up). Contention risk: REFe Level 3 and v8proof take the flock in <= 1 h units; PRIORITY file wins (SHARING.md). The pod CPU also hosts the MM's navtrain metric-cache build (4 nice-19 workers, `SHARING.md` 12-05): the scoring steps may take twice as long.
**Disk need:** pod 3.2 GB (8 ckpts) + ~0.6 GB. Thor option: ~0.7 GB plus the 15 GB floor, only 25 GB free.

## 7. Known gaps in this kit (honest)
* `pod_a1xc_*.sh`, `a1xc_*_sample.sh`, `a1xc_navtest_read.sh` are **bash -n checked and path-probed only**. `--dry` of the pod runners was not run (the pod is read-only for me and the kit is not on it). The three derived launchers differ from A1's only by the counted edits in `code/build_kit_scripts.py` (A1's scripts ran: md5 of the pod kit equals the repo copies, MEASURED).
* `dev/mk_a1xc_md5.sh --write` and the families phase (`paired_families_navsim.py` needs the stack/taniteval export) are not executed.
* The reader's `read` was run end to end only on stand-ins (A1 as A1X-C): A1X - A1 read exactly 0.0 [0, 0] (a built-in K6-style control) and the known-value controls passed on the real banked A1/A0 CSVs.
* Distance keeping and STRATEGIC are work items (section 3).
