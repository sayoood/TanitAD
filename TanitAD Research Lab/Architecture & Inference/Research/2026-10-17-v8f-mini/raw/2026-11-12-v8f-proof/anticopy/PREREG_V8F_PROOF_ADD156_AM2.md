# PREREG ADD156 AM2 — the 7 runs move to the shared A5000 pod

**Status:** frozen by the coordinator on 2026-12-04, before any ADD156 or ADD174 selfcheck, smoke or run output exists on the pod. No ADD156 training run exists anywhere. It amends `PREREG_V8F_PROOF_ADD156_AM1.md`, B3 (compute) and the chain's trainer tree. Everything else in the card and in AM1 stands exactly as frozen:

* the bar;
* the arms;
* the controls;
* the run names;
* the seeds;
* the steps;
* the lr;
* every non-path flag;
* the banks (same per-base sha256 as `run/AM1_RENDER.json`);
* the readers;
* the four families;
* the estimators.

## 1. Why (MEASURED)

* The dev-box chain's 60-step smoke on the RTX 4060 measured 1.655 s/step (CTL_s0) and 1.530 s/step (RKHI_s0), at 22:49:05Z on 12-03.
* That projects 11.09 GPU-h for the 7 runs, against AM1's 6 GPU-h stop. The chain stopped as AM1 commits: `run/STOP.txt`, kept.
* The same stop opened the REFe MM's agreed dev-box window (`V8PROOF_TRAIN_WINDOW_OK`, 22:49:15Z), ESTIMATED 13–18 h.
* The PI has since put ADD174 on the shared RTX A5000 pod: "Yes, use the pod" (~21:50Z) and "Push 23 GB to the pod" (~22:15Z). The data pushed is exactly ADD156's inputs.

## 2. Route

* **Trainer:** `b2/tree_b2` with `--wm-aux off --w-wm-aux 0.0`. This is p1 of ADD174, MEASURED on the dev box (`b2/BUILD_ADD174.md`):
  * The selfcheck of RKHI_s0 equals ADD156's cdb selfcheck in every field except `argv_sha`.
  * 20 one-thread CPU steps of RKHI_s0 give all 276 shared tensors bit-identical to `tree_cdb`.
  
  So the flag-off path is the cdb trainer.
* **Data:** as in `PREREG_V8F_PROOF_ADD174_AM1.md` section 2. The home bytes are pushed and hash-checked on the pod; the 10k clips are repacked on the pod, with tensor identity shown by `src_md5` plus control b1.
* **Each run's argv** is ADD156's rendered argv with only the path flags changed to the pod copies, plus the two aux flags at their defaults.
* **Each run passes its own real-data selfcheck on the pod (CPU) before its GPU step**, with AM1 B2's checks.
* **Compute:** the RTX A5000 pod, under `flock /workspace/locks/gpu.lock`. No run starts while `PRIORITY_refcv9` exists, and a run stopped by it resumes from `ckpt_last.pt` (checkpoints every 500 steps). Every stop is logged in `run/YIELDS.log` and reported with the run.
  * **The 6 GPU-h stop stands.** It is projected from a 60-step pod smoke of CTL_s0 and RKHI_s0 plus 900 s of start-up per run.
* **Banking:** checkpoints are pulled home by hash and banked to HF `tanitad-v8proof-fork-bank/anticopy/` from the dev box.
* **ADD156's readers run unchanged** on the pulled checkpoints.

## 3. Consequence for ADD174

All nine checkpoints of ADD174's reads (CTL, CTLb, RKHI reused; AXRK, AX1 new) now come from one GPU. See `PREREG_V8F_PROOF_ADD174_AM2.md`.
