# AMENDMENT 1 to PREREG_REFE_BCE (H-REFE-BCE-1): the real-pool arm moves to the dev box

Written by the REFe Master Mind on 2026-12-13, before any number of any BCE arm was read. Frozen by the sha256 beside this file.

## What happened
The A5000 pod is gone. At the last contact (2026-12-12 23:53Z) both gate suites had passed and the first mint was running. I do not know whether training had begun; no output of these arms was seen. Lost with the pod: SSPOOL's raw out-of-fold logits and checkpoints, and the 20,000 SimScale scenes. Banked in git: every official `cv_select` table, including the per-log values that a paired comparison needs.

## Changes
1. **L2P_BCE is replaced by L2_BCE**: Level 2's own seed-0 launch on the dev box (RTX 4060), `refe_l2_s0red`, with the one changed flag `--gamma 0.0` (new profile `refe_l2bce_s0red`; `--out` also differs). Same trainer `l2_train.py`, same sealed index (sha256 55b07a8e..., 7,760 tokens, 107 logs), same C1, same precision (b), same GPU, same seed and batch order.
2. **Its comparator is Level 2's s0 arm** (gamma 2, `F:/l2_run/cv_select_s0.json`), not SSPOOL's L2P. Level 2 read -2.677 [-3.167, -2.199] against C1 at step 2000.
3. **SS_BCE is not run.** It needs the SimScale scenes and a GPU for them. The *data* line of outcome 2 stays OPEN and F-RJ5 gets no support or refutation from this arm. If SS_BCE runs later, its comparator and venue need their own amendment.
4. Labels are Level 2's, not the metadata-route relabel (they differ on a few labels only: 363 tokens in NC, 452 in EP, 0 in DAC). Both arms of the comparison use the same labels.

## Reads
Outcomes 1, 2 (loss line) and 3 are unchanged, with L2_BCE in place of L2P_BCE and Level 2's s0 in place of L2P gamma 2. The reader is `l2bce_read.py`, written before the data. Controls, any failure = INVALID: step-0 logits within 1e-3 of Level 2's; the reader reproduces both official gains within 0.002; step-0 gain exactly 0; the red arm chooses step 0.

**Seed floor, MEASURED before this arm ran** (the same reader on Level 2's two gamma-2 seeds, seed 1 minus seed 0): -0.277 / -0.393 / -0.350 / -0.018 [-0.372, +0.356] at steps 250 / 500 / 1000 / 2000. So a bce-minus-focal difference smaller than about 0.4 is within seed noise and is reported so, even if its interval excludes 0.

## Launch
`l2bce_chain.sh`: export of the landed commit, launch-gate token (CPU), then training and scoring under the dev-box GPU lock, after the v8f session's running chain. ESTIMATED from Level 2 on this GPU: mint 1 to 2 h, training 11.3 h, scoring up to 5.5 h. No pod, no download, no spend.
