# AMENDMENT 2 to PREREG_LOSSPROBE (REFe MM, 2026-12-12), written after run 2, before any number below exists

Run 2 is VALID (C-ID, C-REP max |diff| 0.0047, C-RED) and reads **LOSS CONFIRMED**. ALL-lw was `cv5m`-eligible at 1000 and 2000 on seed 0 (+0.141 [+0.002, +0.274], +0.151 [+0.010, +0.292]). It was not eligible in run 1, which differs only in batch order (+0.084 [-0.058, +0.222]), and it is the best of 5 real arms x 4 steps. One seed does not support a lever claim.

**Replication.** ALL-g0 and ALL-lw, seeds 1 to 8 (seed = batch order; the init is C1 for every seed), step 2000 only, all else as run 2. Seed 0 is excluded because it was selected on. Also the seed-mean head: the average of the 8 seeds' (W, b) per fold, which is still one linear read-out. RED-lw gets the same seed-mean treatment.

**Committed.**
- **LISTWISE LEVER REPLICATES** iff the ALL-lw seed-mean head has gain CI-lo > 0 with no guarded sub-score separated worse, AND at least 7 of the 8 seeds have a positive point gain, AND the RED-lw seed-mean head is not eligible.
- Otherwise **NOT REPLICATED**, and seed 0's +0.15 is reported as selection noise.
- ALL-lw minus ALL-g0 (seed-mean heads, paired) says whether the listwise term adds anything over BCE.
