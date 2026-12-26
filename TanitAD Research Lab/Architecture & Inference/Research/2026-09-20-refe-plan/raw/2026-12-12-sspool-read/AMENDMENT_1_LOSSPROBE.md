# AMENDMENT 1 to PREREG_LOSSPROBE (REFe MM, 2026-12-12), written after run 1, before run 2

**Run 1 is INVALID as written.** Control C-REP failed: SH-g2 differs from the banked `dsh_s0` by 0.0042 / 0.0596 / 0.0114 / 0.0251 at 250 / 500 / 1000 / 2000; the limit is 0.05. C-ID and C-RED passed. Run 1's numbers were seen by the MM. They are kept (`run1/`) and decide nothing.

**Cause (from the code).** Run 1 ordered tokens by (log, token). The banked run takes them in index-file order (`build_index_185.py`: the rows of `index.csv`, then `x150/index.csv`), so the seeded batch permutation picked different tokens per batch.

**Change (one).** Run 2 reorders the same arrays into that index order before anything is trained. Nothing else moves: data, recipe, arms, seeds, the 0.05 limit of C-REP, the bars and the committed outcomes are those of the card.

**Committed:** C-REP passes in run 2 => run 2 is read under the card. C-REP fails again => the probe stays INVALID and the float16 packing is the next suspect.
