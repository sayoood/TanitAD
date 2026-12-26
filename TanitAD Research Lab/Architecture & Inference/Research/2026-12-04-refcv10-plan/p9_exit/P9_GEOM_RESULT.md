# P9-EXIT-GEOM result (2026-12-06)

Prereg `PREREG_P9_EXIT_GEOM.md`, sealed sha256 **31f46b3d10fc1be6b8394903d10f3fc13280fef8332cdf8c9455c8d6367b9b4a**, sealed before any shape feature was computed on a real clip.
All numbers MEASURED, `p9geom_results.json` and `p9geom_stage1_counts.json` (this folder). Tier: label-time offline instrument, no model, no eval tier applies. Estimator: clip-cluster bootstrap (answers "another draw of clips").

## Verdict: UNDERPOWERED (G0), and every decision bar also misses. Branch taken: MISS (path-only route closed as sealed).

Counts (train4572, R-EXIT-2P path-only, turn-excluded): 1,817 events on 2,357 clips with a >= 15 deg run; reference POS 45 (CoT-confirmed, 44 clips), NEG 1,727, UNLABELED 45.
The turn exclusion removes 41 of the 86 v2 CoT-matched events, so POS is 45, not 86. TUNE: 27 POS (26 clips) / 875 NEG. SCORE: 18 POS (18 clips) / 852 NEG, prevalence 0.021.

| bar | result | value |
|---|---|---|
| G0 power: >= 20 POS clips and >= 20 NEG clips on SCORE | **MISS (UNDERPOWERED)** | 18 POS clips, 669 NEG clips |
| G1 recall >= 0.70, lower bound >= 0.50 | MISS | 0.056 (1 of 18), CI95 [0.00, 0.20] |
| G2 precision >= 0.70 and >= prevalence + 0.20, lower >= 0.50 | MISS | 0.50 (1 call of 2), CI95 [0.00, 1.00] |
| G3 shuffled-label arm reads chance | PASS (instrument valid) | mean SCORE AUC 0.482 over 20 shuffles (range 0.27 to 0.71); 0 of 20 meet G1 and G2 |
| G4 outside-set: after shape test 40 to 94 of 470 clips | MISS | **239 / 470 (50.9 %) before, 0 / 470 after** (no outside event reaches the threshold) |
| G5 train EXIT-GEOM clips >= 70 | MISS | 9 |

Diagnostics (no bar): SCORE AUC **0.671**, CI95 (500 clip-bootstrap) [0.541, 0.791]; fire-all precision 0.021; TUNE out-of-fold F1 0.242, chosen threshold 0.95 (the top of the grid);
D2 precision on CoT-visible negatives only 0.50 (626 of 852 SCORE negatives are visible to a VLM frame within +-6 s); standardised coefficients net_turn_deg +0.89, curv_consistency -0.45, dv_ratio -0.27, peak_deg -0.20, settle_drift_deg +0.15, lat_div_m +0.08; 1 event had tau(6) clamped by the log end.

## Reading

* The shape features carry a weak signal (AUC 0.67, interval above 0.5) but **nowhere near separating 45 reference exits from 1,727 bend-like events** (2.6 % POS). At that prevalence the OOF-F1 threshold sits at 0.95 and the arm calls almost nothing.
* **Two independent reasons it cannot decide:** (1) UNDERPOWERED by the sealed G0 (18 vs 20 clips), a power failure; (2) even ignoring G0, G1, G2, G4, G5 all miss by a wide margin. Neither is a reason to edit the prereg.
* **Reference-noise caveat (prereg section 1, applies to the reading):** NEG is contaminated by CoT misses and POS by CoT over-calls, so a MISS shows that these 6 features do not reproduce the CoT reference, not that exits and bends are inseparable in the path. With 45 POS events the reference is also too small to fit even a 6-feature model well.
* G3 passing means the instrument is sound: shuffled labels read chance, so the 0.671 is not an artifact of the pipeline.

## Named next arm (MISS branch, as sealed)

The path-only route is closed as a token source. **Cheaper lever: L-VLM, an offline VLM exit label on the held pixels.**
Candidates: 1,817 train4572 events + 295 outside events = 2,112 events (all of them; the 239 outside clips need labels too). 4 front-wide frames per event => ~8,450 frame queries; at ~3 s per query on one L40-class GPU (ESTIMATED, not measured) = **~7 GPU-hours**, labels only, no training, no architecture change. It also settles whether the CoT reference or the shape features failed. **Not run.**
**L8 (predicted goal point, `REFCV10_PLAN.md` L8)** is the deployable form but a trained arm in the main refcv10 run needing an architecture go: GPU-days, and the plan's own measured prior for it is 0. L-VLM is cheaper; L8 stays in parallel.
The v2 option that was already available and is unaffected: EXIT-V2-ON vs OFF on the existing v2 patch (needs wiring hops and the PI's GPU go).

No EXIT-GEOM patch stores were built (the arm did not PASS; deliverable 3 not triggered).

## Code deviations after the seal (none changes a formula, constant, grid or bar; prereg section 8)

`p9geom_run.py` md5 before first run 2ad4ecbd53c8593147f79a62e8b605b9, then three bug fixes found on first execution: (1) double slice `tho[sl][a:b+1]` on the outside store (crash, no result produced) -> 57748c1c...;
(2) json int64 serialisation + code md5 in results (crash) ; (3) variable `a` (AUC) clobbered by the D2 loop (printed AUC 16; the bars used the pre-clobber values, only the reported AUC was wrong) -> final md5 dc475d51fcd7c2f905a9ff42b038572c. Other md5: lib bbb7015f..., features 92cdd786..., stage1 51ca3b81..., test 6f2ec413... (all unchanged since seal).
Tests: `stack/tests/test_p9_exit_geom.py`, 14 passed (6 clean, 7 mutation arms RED as required, seal tamper refused), CPU, 2 s.

## Re-run

Needs the v9 release on E:, the held ego logs, `ref/build_exit_nav_labels_v2.py` (or the v2 package folder), and `exit_eval_outside_v2.npz` (md5d4f4cdc...). `python p9geom_stage1.py <out>`, `python p9geom_run.py features <out>`, `python p9geom_run.py bars <out>` (each refuses unless the seal verifies).
