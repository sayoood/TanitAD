# PREREG_NT_DECIDE — Amendment 3 (pre-run): A1X-C control R3 read at the logged step; the A1X-C disk floor; x4f stays closed

* **Written** 2026-12-03 ~22:00Z by the Master Mind. **Sealed** by the sha256 in `PREREG_NT_DECIDE_AMENDMENT3.sha256.txt` beside this file.
* **Applies to** `PREREG_NT_DECIDE_AMENDMENT2.md` (git blob `981a1692…`, landed 8cc8f869).
* **Written BEFORE the run.** A1X-C has not been staged, gated or launched. No A1X-C row, log or snapshot exists, so nothing here was
  chosen after seeing A1X-C data. **No registered number changes.** Only the step at which R3 compares changes, and the comparison
  is spelled out.

## 1. Why R3 as written would fail a correct run (MEASURED by the launch-kit build, `…/incoming/2026-12-03-a1x-build/RUNBOOK.md` finding 3)
Amendment 2 says: *"at the first logged step after the resume, LR / peak = 0.5328 ± 1e-3 and the teacher-forcing ratio = 0.625 ± 1e-3."*
* 0.5328 is the cosine factor **at step 12,478** (`lr_schedule.py:55`, warm-up 1,000, steps 24,956).
* The trainer logs a row every 50 steps after `step += 1`, so the first row after the resume is **step 12,500**. The registered
  schedule there is **0.5313**, which is 1.5e-3 from 0.5328. A correct run would read outside ±1e-3 and be stopped.
* The teacher-forcing ratio is **not logged** by the trainer. A1's `metrics.jsonl` rows carry no tf key (MEASURED by grep on Thor).
  It is set each step by `refcv8_train.tf_ratio(step, steps, tf_start, tf_end)` (`refcv8_train.py:353`), fed to `model._r8_tf_ratio`.

## 2. R3, restated (replaces the R3 bullet of Amendment 2; the numbers 0.5328 and 0.625 stand)
R3 passes only if all three hold. Each part names its evidence class.
1. **R3-LR, OBSERVED:** at the first logged row with step > 12,478, the logged `lr` divided by the peak (A1's logged `lr` at
   step 1,000, i.e. 5e-5) is within 1e-3 of the registered schedule evaluated **at that row's step** (0.5313 at step 12,500).
2. **R3-SCHED, from the run's own config:** the registered schedule evaluated at step 12,478, with the warm-up and `--steps` read
   from the run's `config.json`, is 0.5328 ± 1e-3. This shows the run carries the registered horizon (24,956), not A1's (12,478).
3. **R3-TF, DERIVED, not observed:** `tf_ratio(12478, steps, tf_start, tf_end)` with steps / `--r8-tf-start` / `--r8-tf-end` read
   from the run's `config.json` is 0.625 ± 1e-3. The A1X-C argv does not name the two tf flags, as A1's did not, so they take the
   trainer's defaults at the launched commit: 1.0 and 0.25 (`refc_v3_train.py:13652-13653` at 5382ca59). It is reported as DERIVED because the trainer never logs the ratio. Together
   with R2's observed resume step (12,478), it pins the ratio the trainer computes.

The instrument is `a1x_r3_check.py` (in the launch kit), with must-fail cases in its tests. On FAIL, the chain stops the run and
no verdict is written, unchanged from Amendment 2.

## 3. The A1X-C disk floor (operational; no evidence bar)
`nt_prelaunch.sh` refuses below 60 GB free. Thor `/` has 23 GB free (MEASURED by the kit build), so A1's floor can never hold
there. A1's whole run dir is **8.1 GB** (MEASURED, `du`). A1X-C writes 4 snapshot pairs (A1 wrote 6) plus the staged `ckpt.pt`.
⇒ `a1x_prelaunch.sh` uses **`MIN_FREE_G` = 20 GB**, at least 2× the ESTIMATED need. The pre-launch preflight still refuses below it.

## 4. The fresh 4-epoch profile stays closed
Amendment 2 registers **only** the continuation A1X-C. The PI chose "Warm-restart continue", not a fresh run. So
`_NT_X4_AMENDMENT_BLOB` clears the open item `NT-X4-AMENDMENT` for profile `refcv8-nt-x4c` only. `refcv8-nt-x4f` keeps it until
its own amendment exists. This is pinned by `stack/tests/test_nt_x4c.py::test_x4f_stays_open_amendment2_registers_only_the_continuation`.

## What stays forbidden (unchanged)
Everything in §8 of the prereg and in Amendment 2. In particular, R3 may not be re-read at a different step or with a different
tolerance after any A1X-C row exists.
