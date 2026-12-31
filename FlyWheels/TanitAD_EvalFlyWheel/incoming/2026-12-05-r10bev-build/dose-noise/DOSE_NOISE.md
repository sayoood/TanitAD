# One dose reading mostly measures its batch (MM 4a3d05, 2026-12-14)

**PARTIAL run, no outcome. Nothing here changes a sealed rule of the running arm.** Evidence class: MEASURED (`dose_noise.py`, `dose_noise.out.txt`, the two runs' `metrics.jsonl` on Thor). Tier: training diagnostic.

R10-BEV has been launched twice from the same step-12,478 checkpoint with the same seed: run 1 (w_cal 59.3, stopped at 19,901) and run 2 (w_cal 19.8, running). Both see the **same batch at the same step**: four label counts are equal at all 7 steps checked (13,500 to 19,000).

| Finding | Number |
|---|---|
| Same-step readings of the two runs, share / (1 - share) per unit weight | Pearson 0.95, Spearman 0.75, n 12, permutation p 0.004 |
| Spread of one reading in run 2 | mean share 0.147, SD 0.145 (12 readings after the first 2) |
| Standard error of the final 23-reading mean | about 0.030, against a band half-width of 0.05 |
| P(INVALID-DOSE) when the true mean share is exactly the target 0.10 | 0.08 |
| the same at a true share of 0.137 | 0.32 |

**What follows**
1. The controller acts on one batch of 16. A high batch pushes the weight to the lower clamp edge and a low one to the upper edge for the next 500 steps, whatever the model needs. That is why 12 of the first 13 firings sit at an edge.
2. INVALID-DOSE is partly a draw of batches. It stays sealed and is applied as written to this run.
3. **For the next BEV arm only** (a new seal, before its launch): read the share on 4 batches per firing. With the same spread per batch, P(INVALID-DOSE) at a true share of 0.10 falls from 0.08 to below 0.01 (ESTIMATED: it assumes independent batches and the spread measured here). The same holds for every arm with this controller, incl. S3's R10-H if its doses are controlled in-run; there the doses are fixed, so only the calibration readings are affected.
4. Two runs with one seed share their batch draw, so their dose readings are not independent evidence of each other.

**If this run ends INVALID-DOSE:** the sealed next arm is a re-calibration on 12 readings and a relaunch (about 33 Thor-h at 9.5 s/step over 12,478 steps, ESTIMATED; needs a new PI cost approval). The run's navtest read stays a diagnostic beside.
