# PREREG P9-EXIT-GEOM: a path-only EXIT event source with a SHAPE test that separates an exit from a bend

Sealed 2026-12-06, BEFORE any shape feature was computed on any real clip and before any real candidate event of the GEOM arm was counted or labelled.
`PREREG_P9_EXIT.md` (R-EXIT-1) and `PREREG_P9_EXIT_V2.md` (R-EXIT-2, sha256 2bbd670b...9939efc) stay sealed and untouched. This is the **named next arm of the
X1 MISS** (`P9_V2_BUILD.md`, "NAMED NEXT ARM on X1 MISS: EXIT-GEOM"). Labels may use ego and future (offline); nothing here is an inference input.

## 0. Facts read before sealing (the only ones; evidence class in brackets)

* v2 (MEASURED, `exit_v2_label_counts.json`, `P9_V2_BUILD.md`): train4572 CoT-matched path-first events 86 on 81 clips (R 70, L 11); a side-correct run exists for only 77 of 128 CoT-R clips
  (51 clips pass an exit without leaving); R-EXIT-2P (path-only, turn-excluded, CoT gate dropped) fires on **239 of 470** outside clips = **50.9 %**, "mostly bends" (the v2 author's reading, NOT measured here).
* Constants KEPT (PI 2026-12-06, v1 Q1): `ANGLE_MIN_DEG = 15.0` at 50 m of arc, sigma 8 m path, `MIN_RUN_ROWS = 10`, `PRE_S = 2.0`, `W_MATCH_S = 6.0`, no speed condition.
* The release columns and the builder (`build_exit_nav_labels_v2.py`, md5 d55cf1cb58034b2493154de9e78cc73b) are the v2 ones, unchanged. `row__vlm_has_cot` is 1 on every row of the release (so it carries no coverage
  information); `row__vlm_frame` marks the 19.95 % of rows that carry a VLM frame.
* NO shape feature has been computed on a real clip and NO GEOM candidate-event count (positives, negatives, per split) exists when this file is sealed.
  An earlier agent of this task was killed by a machine restart having written but never run the stage-1 code; its log is empty. Nothing from it is used as a number.

## 1. (a) The reference, and its noise

**Candidate events (the population).** R-EXIT-2P exactly as `PREREG_P9_EXIT_V2.md` section 1: per clip, side s in {+1 L, -1 R}, `D_s(k) = isfinite(theta_k) AND s*theta_k >= 15.0`, runs of at least 10 consecutive rows,
rejected when the run's `s_now + 50 m` point lies inside a builder `Turn` with `is_turn` (`turn_blocked_rows`). `theta = row__rc_A50_psi`, `t = row__now_s`. An event is `(clip, side, r0, r1)`.

**Reference label of an event** (CoT bits = goal bit `1<<14` TAKE_EXIT_L / `1<<15` TAKE_EXIT_R set in BOTH `row__goal_y` and `row__goal_w`):
* **POS (1)**: the clip has CoT rows of ONE side only, that side equals the event side, and the event satisfies the v2 window rule `t[r1] >= c0 - 6.0 AND t[r0] <= c1 + 6.0` (c0, c1 = times of the first and last CoT row).
  These are exactly the v2 CoT-matched events (minus those removed by the turn exclusion).
* **NEG (0)**: the clip has NO CoT exit row of either side anywhere.
* **UNLABELED (-1)**: everything else (CoT exit elsewhere in the clip, other side, both sides). Unlabeled events are never fitted and never scored; their number is reported; they ARE classified when the classifier is applied for token building.

**The noise in this reference, stated before it is measured (it bounds what any bar can mean).**
1. **NEG is contaminated by CoT misses.** The CoT is a teacher read of ~20 % of the rows (`row__vlm_frame`); a true exit the teacher did not flag sits in NEG. This makes measured precision a LOWER bound on true precision (an unflagged true exit that the shape test calls an exit is scored a false positive).
2. **POS is contaminated by CoT over-calls.** v1 diagnostics (`exit_posthoc_theta_diag.json`, MEASURED) showed the CoT bit also fires when the car passes an exit; a bend inside the +-6 s window of such a bit is POS. This makes measured recall a mixed quantity, and the shape test can be penalised for correctly rejecting a bend labelled POS.
3. **The reference is NOT ground truth of "exit" in a map sense** (the corpus has no map). All bars below are agreement with the CoT reference, nothing more; a PASS does not claim semantic exits, a MISS does not prove the shape cannot be separated, only that this reference and these 6 features do not reproduce the teacher.
4. Positive count is small (86 v2 events on 81 clips in all of train4572, before the split): every interval is wide by construction. Clip is the cluster.

## 2. (b) The TUNE / SCORE split

Clip level, by a hash of the release clip digest (`clip__sha12` = sha256(clip id)[:12]; no clip ids anywhere in a staged file): `TUNE` iff `sha256(b"P9GEOM_SPLIT_V1|" + sha12)[0] < 128`, else `SCORE`.
Cross-validation folds inside TUNE: `fold = sha256(b"P9GEOM_FOLD_V1|" + sha12)[0] % 5`. **Everything that is fitted or chosen (feature standardisation, logistic weights, decision threshold) uses TUNE only.**
SCORE is read once, by the bars of section 4, after the model and threshold are frozen on TUNE. No bar, constant, feature or threshold grid is edited after the first SCORE number exists.
The 470 outside clips are a third, disjoint population (not in train4572): they are never fitted.

## 3. (c) The 6 shape features (ego path only; no CoT, no speed gate, no map)

Per event with run rows r0..r1, `t0 = t[r0]`, `t1 = t[r1]`, `tau(h) = min(t1 + h, T_end)` where `T_end` is the last timestamp of the clip's ego log (log read with the builder's `load_log`; raw seconds, the same clock as `row__now_s`).
`yaw` is the log's unwrapped yaw, `psi_s(u) = s * degrees(yaw(u) - yaw(t0))` (departure side positive); `(x, y, v)` by `build_v9_labels.sample` (linear interpolation).

| id | name | definition | reading |
|---|---|---|---|
| F1 | `peak_deg` | `max over r in r0..r1 of s * theta_r` (deg) | how deep the 50 m path leaves the heading |
| F2 | `net_turn_deg` | `psi_s(tau(4.0))` | heading change that persists 4 s after the run ends (an exit keeps it; a bend that returns does not) |
| F3 | `settle_drift_deg` | `abs(psi_s(tau(6.0)) - psi_s(tau(2.0)))` | heading still changing after the run end (a curve) vs settled into a new straight heading |
| F4 | `lat_div_m` | `s * (-(x(u) - x0) * sin(yaw0) + (y(u) - y0) * cos(yaw0))` at `u = tau(4.0)`, `(x0, y0, yaw0)` = pose at `t0` | lateral divergence from the straight extension of the heading at `t0` |
| F5 | `curv_consistency` | steps of 0.5 s over `[t0, tau(4.0)]`; `dpsi = s * degrees(yaw(a+0.5) - yaw(a))`; steps with `abs(dpsi) >= 0.5 deg`; value = share of those steps with `dpsi > 0`; 0.5 if there are none | curvature sign-consistency (a flipping S-bend scores low) |
| F6 | `dv_ratio` | `(v(tau(4.0)) - v(t0)) / max(v(t0), 1.0)` | speed change after the event |

Classifier family (fixed, tiny): **L2 logistic regression** on the 6 standardised features (mean/std from TUNE labelled events, std floor 1e-6), `sklearn.linear_model.LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000)`.
**Decision threshold**: probability grid 0.05, 0.10, ..., 0.95; chosen on TUNE by 5-fold clip-grouped out-of-fold predictions (fold above), maximising event-level F1 on labelled TUNE events, ties to the larger threshold; the final model is then fitted on all labelled TUNE events and applied with that threshold. An event is "EXIT-GEOM" iff its probability is `>=` the threshold.
No other family, feature or tuning is allowed in this prereg; a second family would be a new prereg.

## 4. (d) Bars, both outcomes committed in advance

All on SCORE labelled events (POS vs NEG), event-level precision and recall of the call "EXIT-GEOM" against the reference, **clip-cluster bootstrap** (resample SCORE clips that contain at least one labelled event, with replacement, 2000 replicates, `numpy.random.default_rng(20261206)`, percentile 95 % interval).
Estimator answered question: "would another draw of CLIPS say this" (it is blind to training variance, but nothing here trains a network; the classifier refit variance is probed by arm G3).

| id | bar | PASS | MISS |
|---|---|---|---|
| G0 | power: SCORE has >= 20 POS clips AND >= 20 NEG clips | bars below are decisive | **UNDERPOWERED**: reported with the intervals, no PASS is issued, the arm takes the MISS branch of section 5 with the label "underpowered" |
| G1 | **recall** >= 0.70 (point) AND bootstrap lower bound >= 0.50 | pass | MISS |
| G2 | **precision** >= 0.70 AND >= (SCORE prevalence of POS among labelled events + 0.20) (point), AND bootstrap lower bound >= 0.50 | pass | MISS |
| G3 | **shuffled-label regression arm**: the whole pipeline (standardise, OOF threshold, fit) is re-run 20 times with the TUNE labels permuted (event level, `default_rng(s)`, s = 0..19) and scored on the TRUE SCORE labels. It must read chance: mean SCORE AUC in [0.40, 0.60] AND none of the 20 meets both G1 and G2 point bars | instrument is valid | **RED: the instrument is invalid and every other bar is void** |
| G4 | **outside-set rate**: R-EXIT-2P on the 470 outside clips gives 239 event clips (re-counted and required to equal 239 from `exit_eval_outside_v2.npz`, md5 d4f4cdc7157389fca631675c710fbf18); after the shape test, clips with at least one EXIT-GEOM event: **>= 40 and <= 94 (rate <= 0.20)** | the proxy set is no longer mostly bends and is decision-grade (v2 section 4C n >= 40) | rate > 0.20: still mostly bends; < 40 clips: not decision-grade |
| G5 | train4572 EXIT-GEOM clips (any labelled or unlabelled event classified EXIT-GEOM, TUNE + SCORE) >= 70 (the v2 X1 clip bar) | token source at least as large as the CoT route | MISS |

**ARM PASS = G0 and G1 and G2 and G3 and G4 and G5.** Reported with no bar, as diagnostics: SCORE AUC with interval; fire-all precision (= prevalence); TUNE out-of-fold F1; coefficient signs; the number of events whose
`tau(6.0)` was clamped by the log end; the unlabelled count; **D2**, NEG events with a `row__vlm_frame == 1` row inside `[t_r0 - 6, t_r1 + 6]` (CoT-visible negatives) against the rest, precision recomputed on the CoT-visible negatives only.
Each of G1, G2, G4, G5 is reported per bar as PASS / MISS with its interval; the arm verdict is the conjunction.

## 5. (e) Named next arms, both outcomes

**PASS.** EXIT-GEOM is the token source for train and the outside eval set:
* train: events of every clip of train4572 classified EXIT-GEOM (the G5 count, n clips, in the results JSON); outside eval set: the G4 count; both read from `p9geom_results.json`.
  Patch stores under NEW names (`exit_nav_patch_geom_train4572.npz`, `exit_eval_outside_geom.npz`; v1/v2 files are never overwritten; per-clip stores stay local, no clip id in git). Token interval `[t_r0 - PRE_S, t_r1]`, EXIT wins over TURN, as v2 section 1(b).
  The TUNE clips' tokens are in-sample for the classifier (disclosed); SCORE-only tokens are also written as a column so an arm can be read on the out-of-sample half.
* Wiring hops (from `P9_V2_BUILD.md`, not built here, trainer/launch_gate owned by another agent): 1, 2, 4 unchanged (nav vocab 3 to 5 in `R8_V9_NAV_TO_NAV_CMD` / `refb.NAV_COMMANDS` / `nav_emb`, non-zero init of rows 3 and 4, G-DVB entry, G-LIVE non-zero gradient on rows 3 and 4 with a zero control, G-EVAL twin, patch-ignored regression arm);
  3' loader reads `nav_exit_token` (never `_ttime`) from the GEOM train patch by row index and checks `base_npz_md5`, `row_k_sha256`, `clip_n_rows_sha256` and this prereg's sha256; `nav_exit_loss_w` zero rows masked in the nav loss only;
  5' the eval twin on the 0.24 + 0.1 j grid for the outside clips (pixel encode of the 470 held clips, disjointness check against the DSCALE10K 10k manifest for any arm trained on that union, UNVERIFIED pod-side);
  6 nav args for EXIT rows remain open. Then EXIT-GEOM-ON vs EXIT-GEOM-OFF plus a replicate on the G4 set (v1 section 6B P1, P2, P3), needing the PI's GPU go.
* **Not claimed:** that the departures are semantic exits, that EXIT is deployable (the supplied route is optimistic by construction), any driving result.

**MISS (any bar, or UNDERPOWERED).** The path-only route is CLOSED as a token source (ego-path shape alone, these 6 features, this reference). The reference-noise caveat of section 1 is part of that reading and is reported with it.
The next lever is named, with its compute, and **not run here**:
* **L-VLM: an offline VLM exit label on the held pixels.** Candidates are the R-EXIT-2P events of train4572 (count in the results JSON) and of the 470 outside clips, 4 front-wide frames per event (the run start, +2 s, the run end, +4 s), one yes/no "does the ego leave the road onto a ramp/exit" query per frame set; held pixels are the front-wide store (4,719 clips) and the 500-clip r0 sample. Compute ESTIMATED (no measurement): events x 4 frames x about 3 s per frame on one L40-class GPU, i.e. a few GPU-hours; filled with the real event count in `P9_GEOM_RESULT.md`.
* **L8: the plan's predicted goal point** (`REFCV10_PLAN.md` L8, the tactical layer predicts a goal point and a manoeuvre, a trained arm inside the main refcv10 run needing an architecture go and G-DVB entries; the plan's own expected effect is 0 as the measured prior, HIER-1 exists to measure it) is the deployable form, GPU-days.
* **Which is cheaper: L-VLM** (hours, labels only, no architecture change, no training). It is also the one that tests whether the CoT reference or the shape features failed; it does not replace L8, which stays the deployable route in parallel.

## 6. Mutation arms (each must go RED in the test file `stack/tests/test_p9_exit_geom.py`, synthetic clips only)

`SPLIT` not a function of the digest (all clips TUNE); thresholds chosen on SCORE; `F2` computed with `h = 0` (net turn at the run end); `F5` without the sign (counts steps of either sign); the shuffled-label arm fed the true labels (it must then NOT read chance); turn exclusion off (a bend inside a turn becomes a candidate); label rule `NEG` including clips with CoT exit elsewhere; the seal tamper test. Plus the controls that must read known values: an analytic exit (lateral step, then straight) must score a settled heading and `curv_consistency` 1; an analytic S-bend must score low `net_turn_deg`.

## 7. What this does NOT claim

No semantic exit truth, no deployability, no driving result, no claim from SCORE tuning (none is done), no use of the CoT at inference. The CoT enters only as the reference of the offline fit and the bars.

## 8. Code frozen with the seal (bug fixes that change no formula, constant, grid or bar are allowed after the seal and are logged with before/after md5 in `P9_GEOM_RESULT.md`; any change to a formula, constant or bar is a new prereg)

`p9geom_lib.py` (split, labels, candidates), `p9geom_features.py` (section 3), `p9geom_run.py` (section 4), `stack/tests/test_p9_exit_geom.py`. Their md5 are written into `p9geom_results.json`.

## SEAL

The sha256 below is the sha256 of every byte of this file ABOVE this SEAL section's last line (the file with the final `sha256:` line removed, ending at the line break before it).
The same digest is written to `PREREG_P9_EXIT_GEOM.sha256`.
sha256: 31f46b3d10fc1be6b8394903d10f3fc13280fef8332cdf8c9455c8d6367b9b4a
