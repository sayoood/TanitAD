# P9 L-VLM v1: blind check of the 40 control strips (2026-12-06)

**The PI asked:** "Can you do it on your self?" (mark the 40 strips the v1 reader saved).

**How it was done.**
- The 40 strip images (4 forward-camera frames each, 2x2, no overlay) were copied to a folder without the key.
- A Claude Sonnet vision rater opened only those 40 images. It answered the v1 prompt's four sealed options verbatim (EXIT_L / EXIT_R / NONE / UNSURE), once per strip, and reported no contamination.
- `strip_join.py` was written, with its reading rules, BEFORE any mark existed (sha256 prefix `5a53742315aadc48`, unchanged at the join).
- Marks: `blind_marks.json` (sha256 `213e9eeb…`).

**Evidence class: MODEL-RATED, not human ground truth.** n = 40, a convenience sample chosen by the v1 reader. **It moves no sealed bar.**

## Composition of the sample
| reference | Qwen v1 call | strips |
|---|---|---|
| NEG | EXIT | 16 |
| POS | EXIT | 4 |
| NEG | no exit | 20 |
| POS | no exit | **0**: the sample has no Qwen misses, so it cannot say whether missed exits are visible |

Marks: NONE 35, EXIT_R 2, UNSURE 3, EXIT_L 0. Five roundabouts were marked NONE.

## Result (`strip_join_result.json`)
- **R1, does the CoT reference miss real exits?** Among reference-NEG strips that Qwen called EXIT, the rater sees an exit in **1 of 13 decided** (0.077; 3 UNSURE). **Not triggered:** the reference holds on these negatives. Qwen's extra exit calls are mostly false, consistent with its letter / side bias (156 of 161 calls EXIT_R). So v1's V2 false-call rate and V1 recall, both scored against the reference, are **not** distorted by reference misses in this sample.
- **R2, does the reference hold false positives?** Among the 4 reference-POS strips, the rater marks NONE on **3 of 4**. n < 5, so this is **counts only**: either some reference exits are not exits, or an exit is hard to see in 4 frames. Unresolved.
- **R3, agreement on exit / no-exit (UNSURE excluded):** rater vs reference **0.892** (33/37); rater vs Qwen **0.595** (22/37).

## What it means for the next lever
The debiased v2 instrument (`PREREG_P9_EXIT_VLM_V2.md`) targets exactly the failure R1 points at: Qwen's calls, not the reference. R2's hint (exits hard to see in 4 frames, or reference noise) is a reason to look at the frame selection if v2 also misses.
