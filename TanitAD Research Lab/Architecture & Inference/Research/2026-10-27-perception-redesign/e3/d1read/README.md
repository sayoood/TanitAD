# refcv9 D1 early read: K2DC02 (MM 4a3d05, 2026-11-29)

**Verdict: CONTINUE.** Sealed rule `REFCV9_DESIGN` 4.4, judged by `stack/scripts/r9_d1_verdict.py` at commit 57abcfe2. Register row: `H-R9-D1-K2DC02` in `Project Steering/GOALS_AND_CLAIMS.md`.

| arm | what | run dir (Thor) | weights |
|---|---|---|---|
| D1 | E3 K2DC02 branched at stable step 30,000 (`ckpt_full_30000.pt`), decayed over 6,000 steps | `/home/nvidia/r8ns/r9e3/runs/r9e3-K2DC02-d1` | `model_ema.pt`, step 36,000 |
| K2 | the E2 arm K2DC02 (reference) | `/home/nvidia/r8ns/r9e2/runs/r9e2-K2DC02` | `model_ema.pt`, step 6,000 |

The roll drives `r9e2_roll.sh` with `R9E2_D1_MODE=1`. Its slots are named K2 and K0, but they hold **D1 and K2**: see `result/D1_ROLE_MAP.json`. So `EVAL_K2.json` / `S6C_K2_*` belong to D1, and `EVAL_K0.json` / `S6C_K0_*` belong to K2.

## Contents

* `result/read/`: the judge's inputs and output, pulled from Thor and checked file by file with sha256.
  * `D1_VERDICT.json` / `.md`, `INPUTS.json`.
  * `EVAL_K2.json` / `EVAL_K0.json` (clauses a and b).
  * `s6c/` (clause c, scored on the dev box).
  * `families_s{0,1}.json` and `distkeep_s{0,1}.json` (the four families, reported beside the verdict).
* `result/ROLL_STATUS.txt`: the Thor stage log.
  * The roll took 07:05:18Z to 11:47:33Z; the GPU lock was held until 11:21:15Z.
* `result/run_d1/`: D1's done-marker and zerograd record.
  * Trained 855 of 858 parameters; the 3 case (a) parameters are allowed. Final step 36,000, one launch.
* `result/read_tree_57abcfe2bb8d_d1.provenance`: how the frozen Thor read tree was built.
  * Source: D1's launch tree (af1ce565), plus the 17 ops / judge / test files that differ up to 57abcfe2, plus kit_pkgs.
  * Blob-checked 3,521 / 3,521 against `git ls-tree -r 57abcfe2 -- stack taniteval`.
* `code/`: the MM scripts that ran this read.
  * Thor tree build and check: `build_d1_read_tree.sh`, `tree_check.py`.
  * Thor waiter: `d1_read_waiter.sh`, `d1_summary_check.py`.
  * Dev-box pull, score and judge: `d1_devbox_chain.sh`, `d1_s6c_pull_score.sh`.
  * Strategic family: `d1_strategic.sh`. It uses `../../e2/e2raw/k2dc02tail/devbox/e2_strategic_navcomp.py` (the exact blob that ran, 04019478).

## Caveats

* Each arm is one training run (H-ESTIM-SEED-1). The paired intervals answer "another draw of episodes" only.
* D1 is a monitor, never a deliverable.
* STRATEGIC (`result/strategic/`, computed 2026-11-29 13:15Z): plan route-following is separated WORSE for D1 at both seeds (-0.063 / -0.056).
  * The tool's Markdown title still says "refcv9 E2"; it is the same tool, run on the D1 read.
