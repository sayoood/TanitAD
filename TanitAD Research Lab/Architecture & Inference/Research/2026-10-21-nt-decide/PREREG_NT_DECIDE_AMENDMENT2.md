# PREREG_NT_DECIDE — Amendment 2 (pre-run): A1X-C, the PI's warm-restart continuation of A1 to 4 epochs

* **Written** 2026-12-03 ~20:45Z by the Master Mind. **Sealed** by the sha256 in `PREREG_NT_DECIDE_AMENDMENT2.sha256.txt` beside this file.
* **Applies to** `PREREG_NT_DECIDE.md` (blob `88abf03f…`) with `AMENDMENT_ACK_NT.txt` (L_D = 84.5) and `PREREG_NT_DECIDE_AMENDMENT1.md`.
* **Written BEFORE the run.** A1X-C has not been staged, gated or launched. No A1X-C snapshot exists and none has been read on any set.
* **PI go (verbatim, in chat, 2026-12-03 ~20:40Z):** *"Warm-restart continue"*. It answered the Master Mind's question about which A1
  extension to run on Thor after E3, warm-restart continue (~32 h) versus fresh 4-epoch (~63 h). That answer is the compute
  approval for this arm. The 9.8 s/step cap of `PI_COST_APPROVAL_NT-A1_2026-10-25.json` applies unchanged.

## Why (the prereg's own next lever)
X2 (MEASURED, `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-02-nt-a1-navtest-read/results/x2_pod/verdict/X2_VERDICT.json`):
A1's navtest PDMS is 83.28, below L_D 84.5, and the plateau rule failed. So the verdict was **UNDERTRAINED**, whose committed
next lever is "extending to 4 epochs (PI compute)" (§4.1). §8 forbids changing the snapshot set, the selection or the plateau rule
after an A1 read, so a 4-epoch arm needs its own registration. This amendment is that registration.

## The arm: A1X-C (named exactly; never called "the 4-epoch A1")
* **Start:** A1's final `nt-a1-s0/ckpt.pt` (step 12,478: model, optimiser, EMA, data position) is copied into a NEW `--out`
  (`/home/nvidia/r8ns/nt/runs/nt-a1x-cont-s0`) and md5-verified. It is NOT resumed in place, because that would overwrite A1's
  `model_ema.pt` and `ckpt.pt`.
* **Argv:** `a1ext/a1ext_continue.argv.json` (landed 25c20292). It is A1's argv with `--steps 24956`, the new `--out`,
  `--snapshot-steps 15598,18717,21837,24956` and `--grad-share-at 18700,24950`. Every other token equals A1's (test-pinned).
* **Schedule, which this amendment registers as what the PI chose:** the trainer resumes at step 12,478 under cosine to step 24,956.
  * The LR factor is **0.5328 at step 12,478**, a warm restart from A1's annealed ~0 to 5.3e-5, decaying to 0 at 24,956
    (`lr_schedule.py:55`, measured by calling it).
  * The teacher-forcing ratio steps from **0.25 to 0.625** and decays linearly to 0.25 (`refcv8_train.py:353`).
  * The EMA (0.9998) carries over. The data sampler continues into epoch 2.
  * This is a different trajectory from a fresh 4-epoch run, and is reported as such.
* Same seed (0), batch 16, model, corpus, exclusions (K3) and recipe as A1 otherwise.

## Selection and plateau (A1X-C)
* **Snapshots:** EMA and RAW at 15,598 / 18,717 / 21,837 / 24,956 (2.5 / 3 / 3.5 / 4 epochs). Each is read after training
  ends on the registered navtrain sample (R8_LEGAL, inference seeds 0 and 1), through the same bridge and scorer as A1's.
* **Choice:** the EMA snapshot with the highest two-seed mean sample PDMS, chosen from the four new EMA snapshots **and A1's
  EMA-12,478 as the incumbent** (its banked sample scores, two-seed mean 89.5667). An exact tie goes to the earlier step.
  RAW is reported and never chosen. If the incumbent wins, there is **no navtest read**: the extension gave no sample gain, and
  the reported outcome is NO-SAMPLE-GAIN with every snapshot's numbers.
* **Inference floor:** F_inf,X = the mean over the four new EMA snapshots of |PDMS_s0 − PDMS_s1|.
* **Plateau rule (extension):** EMA(24,956) − EMA(18,717) ≤ max(2 × F_inf,X, 1.0) PDMS on the sample.

## Navtest read and outcome
* **One navtest read** of the chosen A1X-C snapshot (12,146 tokens, R8_LEGAL, inference seeds 0 and 1). It runs after every
  control below has passed. There is no second read.
* **Primary:** P_X = its navtest PDMS ×100, the mean over inference seeds. §4.1 is re-applied **unchanged** with P := P_X and the
  plateau rule := the extension plateau above:
  * DATA (P_X ≥ 84.5 and the paired A1X − A0 interval above 0 at log_name and nuplan_drive);
  * SENSORS/BACKBONE;
  * BOTH;
  * UNDERTRAINED (P_X < 84.5 and the extension plateau fails; the next lever is more training, a PI compute item).
* **Beside, reported, never deciding the verdict:** the paired A1X − A1 delta (estimator §7) and its interval; the §4.2 split
  with P_X; and the four metric families of A1X vs A1 against the human log (distance keeping and STRATEGIC UNAVAILABLE with
  their reasons on the NAVSIM bridge).
* **Boundary band (§4.3, H-ESTIM-SEED-1):** if |P_X − 84.5| ≤ 1.0 or |P_X − 75.0| ≤ 1.0, no verdict is drawn. The outcome is
  BAND, and a training-seed replicate of A1X-C (~32 h) is a named PI compute item. One A1X-C training seed is a necessary,
  not sufficient, basis for a lever claim.

## Controls (each must read its known value, or the run stops and no verdict is written)
All §6 controls of the prereg, plus:
* **R1 staging:** the copied `ckpt.pt` md5 equals A1's `nt-a1-s0/ckpt.pt`. A1's run directory is unchanged after staging
  (md5 of `ckpt.pt`, `model_ema.pt` and `ckpt_ema_12478.pt` before and after).
* **R2 resume:** the trainer logs the resume at step 12,478 with `--init-from` not applied. The EMA state it restores equals A1's
  `model_ema.pt` bit-exact (checked by a CPU state-dict compare before the first optimiser step is consumed, or from the
  resume record).
* **R3 schedule:** at the first logged step after the resume, LR / peak = 0.5328 ± 1e-3 and the teacher-forcing ratio
  = 0.625 ± 1e-3. Any other value means a different arm from the one registered here, and the run stops.
* **R4 reachability:** the post-run zero-grad gate with the NT allow list (`…/2026-10-26-nt-a1-zerograd/zg_allow_nt.json`).
* **Launch gate:** no launch without a PASS token on profile `refcv8-nt-x4c` (`a1ext/launch_gate_a1ext.patch`). Its open item
  `NT-X4-AMENDMENT` is cleared by THIS file's blob.

## What stays forbidden (§8, unchanged in spirit)
* Changing the snapshot set, the selection, the extension plateau rule or the outcome mapping after any A1X-C read.
* Reading navtest before the controls pass.
* Calling A1X-C a fresh 4-epoch run.
