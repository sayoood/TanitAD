# R10-SCR attribution read: results (MM 4a3d05, 2026-12-10)

MEASURED. The R10-SCR checkpoint (`nt-r10scr-s0`, EMA step 21,837) rolled on navtest (12,146 tokens, NAVSIM v1.1 PDMS, non-reactive open loop,
B_POD) with `TANITAD_R10_EVAL_RANK=blended`: the same weights as the banked R10-SCR read, ranked by A1X-C's key instead of the trained PDM heads.
Card: `../../PREREG_R10SCR_ATTR.md` (sealed pre-data, sha256 `f4b19453...`). PI go: "Yes, run it" (2026-12-10).
Pod roll done 2026-12-10T21:25:30Z (`pod_r10_attr_nt.out`); dev-box read 21:29:10Z (`all_read.out`).

## Outcome: SELECTOR-DOMINANT

R = **+2.2214** PDMS x100 (threshold +1.09), the mean over the two inference seeds of attr minus heads; recovered fraction of the heads' loss **1.018**.
Separated above 0 at log_name (136 clusters) and nuplan_drive (44) level at both seeds. Controls **15/15 PASS** (K6 self-pairs, shuffled pairing,
K0-POD, F_inf basis, read step, count guards on all three score sets, three-way identity, the heads read equals its banked verdict, EQ-A1XC on the
patched tree, the eval-rank reach check, switch_reached_the_roll). Inference-seed spread of R 0.0021 against F_inf 0.0709.

| read (PDMS x100) | seed 0 | seed 1 |
|---|---|---|
| attr: R10-SCR weights, A1X-C's blended key | 84.1148 | 84.0838 |
| heads: R10-SCR weights, its own PDM heads (banked read) | 81.8923 | 81.8634 |
| A1X-C | 84.0963 | 84.0254 |

What it says:
* The whole R10-SCR loss sits in the inference selector. The heads' choices are safer (NC -0.93 / -0.86 and TTC -2.08 / -1.86 points WORSE for the
  blended key, separated) but much slower (EP +7.71 / +7.65 for the blended key; mean selected path 17.40 m under the heads vs 20.13 m; plans under
  1 m 4.7 % vs 1.4 %).
* The decoder is unharmed and unimproved: attr minus A1X-C is +0.019 / +0.059 PDMS, not separated at either seed. ⚠ That is a comparison between two
  different training runs (one seed each), so it is read against the training-seed floor (H-ESTIM-SEED-1), not as a proof of equality.
* Four families (attr minus A1X-C, T1 minus T1): seed 0 has 4 of 12 cells separated (all tiny: accel MAE +0.0039, yaw-rate +0.0005, curvature
  +0.0002, ...), seed 1 has 8 of 12 separated and better (ADE -0.0062 m, FDE -0.0170 m, speed MAE -0.0035, ...). STRATEGIC: the layer is off in refc
  (`strategic_off`), so the family has no prediction on this arm. Full cells: `families/`.
* Every separated-worse row is listed in `PI_ROWS_R10SCR_ATTR.md` (attr minus heads: NC and TTC at both seeds, cap9 PDMS s1 n 91, cap5_b_braking PDMS
  s1 n 762; attr minus A1X-C: TTC s1 -0.24 deciding, plus slice rows beside).

Named next arm (sealed): fix the selector with ZERO training first, an EP calibration of the rank key pre-registered before it is run.

## Files
`R10_R10SCR_ATTR_VERDICT.json` (the verdict, sha256 `8bcc1d40fdd7eda6...`), `PI_ROWS_R10SCR_ATTR.md` (rendered by `render_attr.py` from the verdict),
`families/` (four-family cells per seed), `scores/` (per-token PDM rows + scorer count guards per seed), `EQ_A1XC.json`, `r10_reach*.json`,
`diag_progress_attr*.json`, the pod and dev logs. Raw seams, shards and hooks stay on the dev box until this land is verified, then are deleted
(re-creatable from the banked checkpoint + this kit).
