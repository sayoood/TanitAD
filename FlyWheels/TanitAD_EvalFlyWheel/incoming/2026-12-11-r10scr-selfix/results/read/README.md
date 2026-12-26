# R10-SCR-SELFIX read (2026-12-12, MM 4a3d05): SELFIX-NONE

Sealed card `../../PREREG_R10SCR_SELFIX.md`; rolled on the shared pod 2026-12-11 (both arms DONE 20:27Z), scored on the dev box 2026-12-12. Controls 19/19 PASS, status OK.

* **sv (A1X-C's key + a veto by the NC / DAC heads): NULL**, 84.13 / 84.08, mean D +0.0056 against a bar of +0.15.
  The veto removes 29.2 % of all candidates and touches 98.2 % of the scenes, yet the score changes in only 19 (s0) and 16 (s1) of 12,146:
  A1X-C's key already avoids nearly every candidate the heads reject at 0.5.
* **sp (the heads' aggregate with geometric progress): ADVERSE**, 79.85 / 79.94, mean D -4.207: DAC -2.73, NC -1.01, EP -4.52 (s0), all separated.
  Replacing the learned progress term by path length makes the pick longer, not better: more length costs safety and even the scored progress.
* **Named next arm (sealed):** a fixed calibration does not rescue the heads' aggregate: the training-side fix, a listwise / pairwise ranking loss for the heads in place of the pointwise BCE (a training arm: needs a PI go), or the heads stay out of S3.
* Every separated-worse row: `PI_ROWS_R10SCR_SELFIX.md` (score rows: 109 for sp, 0 for sv; metric-family rows: 24 for sp, 14 for sv, the sv ones at most 0.0021 m and 0.011 deg).
* The first scoring run missed sv's seed-0 families (the dev box ran out of commit memory; the kit marked the verdict not presentable). They were recomputed the same night; no score or outcome changed.
* Not banked here (size): the plan arrays and per-token row files; on the pod under `/workspace/r8ns/nt/r10read/r10scr_selfix_{sv,sp}/` and on the dev box.
