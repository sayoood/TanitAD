# PREREG_LEVEL3 AMENDMENT 1: compute correction, s1 sequencing, device rule (MM, 2026-12-03, FROZEN 2026-12-03T22:51:15Z)

- **Made before any Level 3 number** (no Level 3 training step has run; only smokes and controls exist) **and before any Level 2 OOF / CV /
  navtest number.** Level 2's chain B started 22:49Z; at this writing it is minting its gate tokens on CPU and has not trained.
- **No bar moves.** P1, P2, G, R, the outcome precedence, `cv5m`, every control, the estimator, tier T1 and the numeric setting are unchanged.

## 1. Compute correction (MEASURED; supersedes sec 7's 33.1 s/step)
- sec 7's 33.10 s/step came from a smoke with the trunk in **bf16**. bf16 is not the certified setting: Level 2's Amendment 2 measured trunk-bf16
  at agreement 0.970 / median 0.0551, a FAIL.
- At the certified setting (b), fp32 / fp32 / `--tf32 on` / batch 4, the pod measured **124 s/step** for 12 models (`level3/pod/SMOKE_FP32.json`; profile `level3/pod/profile/PROFILE.md`).
- **Cause, MEASURED:**
  - `l2_common.py:283` defines `--tf32 on` as cuDNN TF32 on and matmul TF32 off (float32_matmul_precision "highest");
  - fp32 attention runs the mem-efficient SIMT kernel: attention 47 %, fp32 SIMT GEMM 39 %, elementwise 14 %;
  - GPU busy 92 %, so data loading is not the bottleneck.
- **ESTIMATED on the A5000:** L3_s0 + L3_red 2,000 x 124 s = 69 h, plus their OOF ~7 h, so ~76 GPU-h to the CV verdict. L3_s1 + its OOF ~38 h more.

## 2. The setting stays (b)
- A variant with matmul TF32 also on (V1) measured 92 s/step and PASSes CTRL-REPRO (agreement 0.9967, median 0.00656; `level3/pod/profile/ctrl_repro_fix.json`).
- **It is NOT adopted.** Choosing among passing settings by speed is outside the list-order rule (Level 2 Amendment 2 sec 1). It would also make
  Level 3's numerics differ from Level 2's (setting b), and the one-lever reading of L3 - L2 rests on that equality.

## 3. s1 sequencing
- L3_s0 and L3_red train first; then OOF and `cv5m` for both.
- **L3_s1 trains only if L3_s0 is CV-eligible.** s1 serves only F (P2) and R, which are read on navtest, which opens only for an eligible L3_s0 (sec 4.2).
- If L3_s0 is NULL-CV, the outcome is NULL-CV (sec 5, outcome 2) with or without s1, so not training s1 changes no verdict.
- `cv_select_l3_s1.json` is then written as "NOT TRAINED (Amendment 1 sec 3)".

## 4. Device rule
- Training and OOF may run on any CUDA GPU on which CTRL-REPRO PASSes at setting (b), with the same 300 tokens and the same bar, BEFORE that device's first training step.
- All units of one seed run on one device model. A resume onto a different model is refused and the seed restarts.
- The device model goes into each arm's metadata and the verdict.
