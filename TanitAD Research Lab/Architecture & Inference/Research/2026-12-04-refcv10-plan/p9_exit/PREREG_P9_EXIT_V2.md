# PREREG P9-EXIT-V2: path-first EXIT command with an approach pre-roll, and an exit eval set outside train4572

Sealed 2026-12-06, BEFORE any v2 label output was produced. `PREREG_P9_EXIT.md` (R-EXIT-1, sha256 65d64e77...b5b181) stays sealed
and is never retuned; this file is a NEW prereg (PI 2026-12-06 "P9: follow your recommendations", Q2).

PI rulings implemented (from `PREREG_P9_EXIT.md` section 9): **Q1** keep 15 deg at 50 m, sigma 8 m path, no speed condition.
**Q2** feed EXIT on the approach too, through this new prereg. **Q3** an exit eval set OUTSIDE train4572 (no train carve-out; train parity is sacred).
**Q4** disagreement rows keep their old token with nav weight 0; they are not dropped.

## 0. Facts read before sealing (the only ones; evidence class in brackets)

* v1 results: `exit_label_counts.json` and `exit_corpus_counts.json` (MEASURED, v1): CoT EXIT_R 5,072 rows / 128 clips, EXIT_L 796 / 20 (train4572);
  v1 agree rows R 1,599 on 56 clips, L 367 on 11 clips; eval139 CoT R 237 rows / 6 clips, agree 39 rows / 2 clips. Median v_now of CoT EXIT_R rows 12.67 m/s.
  Post-hoc `exit_posthoc_theta_diag.json` (MEASURED): the CoT bit also fires when the car passes an exit (median heading change +0.9 deg).
* Grid facts of the v9 release columns (MEASURED, read-only probe, no label values): 199 rows per clip (189 to 207), dt 0.1 s, rows k = 2.. with
  `now = grid_start + k*dt` in raw seconds, 40 VLM rows per clip, 3.3 % of `row__rc_A50_psi` rows are NaN.
* Holdings probe for the eval set (MEASURED, clip counts only, no exit counts): see section 5.
* NO v2 event, run, token or exit count had been computed when this file was sealed.

## 1. The rule R-EXIT-2 (exact)

Inputs per clip, rows in `row__k` order (columns of the v9 label release, read-only): t = `row__now_s` (s); theta = `row__rc_A50_psi`
(deg, sigma = 8 m path, heading 50 m of arc ahead relative to the NOW heading, LEFT positive); E_L / E_R = goal bits `1<<14` / `1<<15` set in BOTH
`row__goal_y` and `row__goal_w`; tok = `row__nav_token` and tok_tt = `row__nav_token_ttime` (0 FOLLOW_ROAD, 1 TURN_L, 2 TURN_R; new ids 3 EXIT_L, 4 EXIT_R).
Side s = +1 for L, -1 for R.

Constants (sealed): `ANGLE_MIN_DEG = 15.0`, `MIN_RUN_ROWS = 10`, `W_MATCH_S = 6.0`, `PRE_S = 2.0`.

**(a) Path-first exit detection.**
1. Departure mask for side s: `D_s(k) = isfinite(theta_k) AND s*theta_k >= 15.0` (inclusive).
2. A **run** is a maximal block of consecutive rows (consecutive in row order, no bridging of gaps, a NaN row ends a run) with `D_s` true. A run with fewer than
   `MIN_RUN_ROWS = 10` rows (about 1.0 s) is a flicker and is not an event.
3. Clip CoT side: the set of rows with E_L (resp. E_R) set. If the clip has rows of BOTH sides: **conflict**: no events, those CoT rows get state 5 (below).
   Otherwise the clip has side s_c and CoT span [c0, c1] = the times of its first and last E rows. A clip with no E row has no CoT side.
4. **Matched event (CoT window mode, the one that decides tokens).** A run of side s_c with first-row time t_r0 and last-row time t_r1 is an **event** iff
   `t_r1 >= c0 - W_MATCH_S` AND `t_r0 <= c1 + W_MATCH_S`, with `W_MATCH_S = 6.0` s, the builder's `nav_h_s` (the horizon on which TURN is announced).
   A clip whose CoT span has no such run has NO event. (Clip mode, "a CoT exit anywhere in the clip", is a reported DIAGNOSTIC only: it never changes a token.)
5. **How "passes an exit" is rejected.** A car that passes an exit keeps the straight heading: its path never reaches 15 deg at 50 m, so it has no run, so the CoT
   bit alone cannot create an event (CoT is a necessary gate, the path is the decider). This is the first deliberate-regression arm (section 7): a clip with
   a CoT exit bit and a straight path must yield ZERO EXIT rows; the mutant `PATH_FIRST = False` (CoT alone decides) must turn it into EXIT rows and go RED.
   A path departure of the OPPOSITE side, a sub-15 deg bend and a sub-1 s spike are rejected by the same rule (side-signed mask, threshold, minimum run).

**(b) Approach rows (pre-roll).** For an event with run rows r0..r1 (times t_r0, t_r1), the EXIT interval is `[t_r0 - PRE_S, t_r1]`, `PRE_S = 2.0` s.
Every row whose time lies in an event interval of side s gets token EXIT_s (**EXIT wins over TURN, which wins over FOLLOW**, as in v1), in both
`nav_exit_token` and `nav_exit_token_ttime`, with `nav_exit_loss_w = 1`. The event time `t_exit` is t_r0, computed from the ego path alone.
* **Why 2 s.** Row k already looks 50 m ahead, so at t_r0 the departure is about 50 / 12.67 = 3.9 s away at the median CoT-exit speed (v1 `exit_corpus_counts.json`).
  Token on at t_r0 - 2 s therefore gives about 5.9 s of announcement before the path leaves, matching the builder's `nav_h_s` = 6.0 s at which TURN is announced.
  At 25 m/s the same rule announces 2 + 2 = 4 s; at 6 m/s about 10 s. The speed dependence is stated, not hidden (no speed condition, Q1).
* If two events of opposite sides cover the same row, that row is state 5 (conflict): token unchanged, weight 0.

**(c) Weight-0 rows (Q4).** A row with a CoT E bit of side s that is NOT inside an EXIT interval of side s is a **disagree** row (state 3): token unchanged,
`nav_exit_loss_w = 0`; if its theta is NaN it is state 4 (undetermined), same handling. Disagree and undetermined rows are never dropped. A row with no CoT bit and
no interval is untouched (state 0, token unchanged, weight 1). `nav_exit_loss_w` multiplies the nav-head loss only. States: 0 none, 1 event run row, 2 event pre-roll row,
3 disagree, 4 undetermined, 5 conflict. Outputs per row: `nav_exit_token`, `nav_exit_token_ttime`, `nav_exit_loss_w`, `exit_state`, `exit_side`.

**R-EXIT-2P (path-only variant, used ONLY for the exit eval set, section 5).** Same rule with the CoT gate replaced: side s is every side, the match step 4 is dropped, and a run
is rejected when it is a TURN: when any `Turn` of the builder's turn table with `is_turn` has its arc span [s_start, s_end] containing the arc `s_now + 50 m` of some row of the run.
Reason: without the CoT there is no semantic way to tell an exit from a turn, and turns already have the TURN token; so only non-turn departures are exit-like.

## 2. Admissibility (CLAUDE.md goal-input rule and vision-only rule)

* **What the EXIT token is computed from.** (i) The ego's own future path (`rc_A50_psi`, ego-future, label time only) and (ii) in the train and eval139 splits the offline Alpamayo
  teacher CoT exit bit as a gate. Nothing else. The R-EXIT-2P eval strata use (i) only.
* **It never carries the situation classifier's output.** Neither input is a posterior, argmax, embedding or feature of the TanitAD situation classifier or of any trained TanitAD head;
  the CoT comes from the offline teacher upstream of every trained model of ours. Admissibility check ("could this have been computed from the situation classifier's output?"): NO.
  The goal path and the situation path stay information-disjoint.
* **Labels may use ego and future; inference is vision-only.** At inference EXIT is a SUPPLIED nav command exactly as TURN is (nav is an input at training and inference); the model sees no ego-future and no CoT.
* **Optimism.** The only route supplier on PhysicalAI is the ego's own future path, so any score with EXIT fed is an upper bound for a deployed router. EXIT does not remove this; a
  predicted geometric goal point stays the deployable form (outside this package).
* **Echo risk (unchanged from v1 section 3, and larger now).** The tactical target TAKE_EXIT_x is the CoT bit. EXIT is now fed on more rows than the E window, but still on every E row of an event, so a tactical
  head that sees EXIT can read its target. Every tactical exit number with EXIT fed needs the nav-ablated control beside it; the scored quantity is the executed outcome (exit-reach, v1 section 5).
* **Label-time clock.** The token at row k is a function of the ego path from NOW(k) to NOW(k) + 50 m of arc (row k's own theta) and of the neighbouring rows' theta (run membership, run end, minimum run).
  Run end and run length therefore use rows AFTER k: FUTURE information, entering ONLY the nav label, which is the established practice for TURN. No future value enters a model INPUT other than the label token.

## 3. Expected counts (ESTIMATED priors, with tolerance; a MISS is reported and the rule is not edited)

Priors are v1 artifacts only (section 0). Ranges are wide on purpose where no prior exists. The table is for B3.

| quantity | train4572 | eval139 |
|---|---|---|
| CoT rows E_R / E_L (base facts) | 5,072 / 796 exactly | 237 / 0 exactly |
| EXIT_R event clips | 50 to 110 | 2 to 6 |
| EXIT_L event clips | 9 to 20 | 0 exactly |
| event-clip rate over CoT clips, R | 40 to 85 % | (reported) |
| event-clip rate over CoT clips, L | 45 to 100 % | (reported) |
| rows whose token changed, R + L (union of intervals) | 3,000 to 15,000 | 100 to 1,200 |
| pre-roll rows (state 2) | at most 21 x (event count), and > 0 | same |
| conflict rows (state 5) | 0 exactly | 0 exactly |
| undetermined (state 4) share of CoT rows | at most 5 % | at most 5 % |
| rows with changed token or weight != 1 outside (CoT E rows UNION event intervals) | 0 exactly | 0 exactly |
| share of changed-token rows whose old token was FOLLOW_ROAD | 55 to 85 % | 55 to 85 % |

## 4. Bars, both outcomes committed in advance

**A. Label build (decided by `exit_v2_label_counts.json`)**

| id | bar | on FAIL |
|---|---|---|
| V1 | every row outside (CoT E rows UNION event intervals) is bit-identical to base with weight 1: 100 % | build defect, patch NOT released |
| V2 | base npz md5 equals its manifest `npz_md5`; patch md5 reproducible on re-run; prereg seal verifies | patch NOT released |
| V3 | every count of section 3 inside its range | released, tagged MISS, goes to the PI; rule and ranges not edited |
| V4 | EXIT token on a row outside every event interval: 0 rows. EXIT token on a clip with no matched run: 0 rows | build defect |
| V5 | independent naive reference implementation (row loop, written separately in the test) equals the vectorised builder on ALL rows of train4572 and eval139 | build defect |
| V6 | SUPERSET: at least 95 % of the v1 agree rows (v1 patch stores, same side) are EXIT_s in v2 | released, MISS, investigated |
| V7 | all mutation arms (section 7) go RED, the unmutated tests are green | package not accepted |

**B. The decision bars on the CoT exit bit (read from the same counts JSON, committed now)**

| id | bar | PASS means | MISS means and the NAMED next arm |
|---|---|---|---|
| X1 | R event-clip rate over CoT clips >= 60 % AND R event clips >= 70 (train4572) | the CoT bit is a usable exit gate once paired with path-first events at +-6 s: next arm **EXIT-V2-ON vs EXIT-V2-OFF** plus a replicate (v1 section 6B P1, P2, P3 unchanged, on the section 5 eval set), after the wiring hops in `P9_V2_BUILD.md` | the CoT bit is a weak exit indicator even windowed: next arm **EXIT-GEOM**: R-EXIT-2P on the train split (path-only events, CoT gate dropped, turn-excluded) as the token source, with its own prereg; in parallel the predicted geometric goal point (the deployable form) |
| X2 | at least 90 % of event clips have the whole pre-roll inside the clip (`t_r0 - 2.0 s >= first row time`) | the approach is fed on nearly every event clip | clip-start truncation count reported, no rule change |

**C. The eval set (Q3, section 5) minimum n for a decision**

Unit of inference is the EVENT CLIP (a cluster). Normal-approximation power for a paired difference in exit-reach of +0.25 (v1 P1 bar) with an assumed per-clip SD of the paired
difference of 0.5 (ESTIMATED, no measurement; a binary outcome is at most 0.5), two-sided alpha 0.05.
Power(n) = Phi(0.25 sqrt(n) / 0.5 - 1.96): **n = 20: 0.61, n = 30: 0.78, n = 40: 0.89**. Committed:
* **n >= 40 event clips: decision-grade**; P1, P2, P3 of v1 section 6B are decided on it.
* **20 <= n < 40: directional only**; the interval is reported, no PASS or FAIL is issued, and the eval set is extended (next arm below).
* **n < 20: UNDERPOWERED**; reported as such with the interval.
* A replicate arm (v1 P1) is needed in all cases for a lever claim; this threshold does not replace it.
Both outcomes: n >= 40 -> run the EXIT-V2 arm read on it; n < 40 -> the NAMED next step is to extend the eval set with the section 5 sub-item that needs a download (sizes stated there), which needs the PI's go.

## 5. The exit eval set (Q3): which clips we HOLD outside train4572 and eval139

Held, MEASURED by `exit_v2_eval_set_census.json` (membership by the sha256[:12] clip digest used by the v9 release; digests only in that file, no clip ids; no download made):

| held store | clips | outside train4572 + eval139 |
|---|---|---|
| `egomotion_alpamayo/*.parquet` (flat, 100 Hz log) | 4,800 | 89 |
| `egomotion/*.zip` (197 chunk zips, 100 Hz log) | 18,987 | 18,099 (union with flat: 22,810 clips, 18,099 outside) |
| Alpamayo CoT records (`records.parquet`, 23,644 rows) | 4,729 | **18** (4,572 + 139 + 18) |
| front-wide camera mp4 (`camera/camera_front_wide_120fov`) | 4,719 | 8 |
| `r0/camera_front_wide` mp4 sample | 500 | 462 |
| pixels AND egomotion AND outside | | **470** (8 with CoT, 462 without) |

* **Consequence.** The CoT exit bit exists only on the 4,729 Alpamayo clips, so a CoT-confirmed (R-EXIT-2) exit eval set outside train4572 + eval139 has at most 18 clips, 8 with pixels: it cannot reach n = 20.
* **Eval strata, committed.** **E-A**: R-EXIT-2 events on the CoT-bearing outside clips with pixels (the clean stratum, expected 0 to 2 clips, descriptive only).
  **E-B**: R-EXIT-2P events (path-only, turn-excluded) on the 470 outside clips with pixels and egomotion. E-B is a PROXY population: no CoT, so "exit" means "a sustained non-turn path departure of >= 15 deg at 50 m";
  it tests whether a model FOLLOWS a supplied EXIT command at a path departure (exit-reach), not that the departure is semantically an exit. The shift to the CoT-gated training population is disclosed
  and is the reason E-A is kept separate. The decision of section 4C is read on E-B (and E-A is added if non-empty).
* **Row grid for outside clips** (no cache clock exists): `now = 0.24 + 0.1*j`, j = 0..198 (the release's median grid), egomotion read with the builder's own `load_log`, `clip_geo`, `rc_fields`. Control: the same code must
  reproduce the release `row__rc_A50_psi` on 20 train4572 clips (max abs difference <= 1e-6 deg, identical NaN pattern); else the eval set is INVALID.
* **Disjointness.** For the refcv10 arms the training corpus is train4572, so outside clips are disjoint by construction. UNVERIFIED for arms trained on the DSCALE10K union: its 10k manifest lives on the pod
  (`/root/dscale10k/in/manifest_10k.jsonl`, not held here); any such arm must run the digest disjointness check first.
* **Expected E-B yield:** no measured prior; ESTIMATED 10 to 120 event clips of 470. Not a bar (the bar is n of section 4C).
* **Download sub-item (NOT done).** To extend E-B beyond the 470 the 18,099 ego-only clips need front-wide pixels. Source: PhysicalAI-AV `camera_front_wide_120fov` (HF). Size ESTIMATED from local holdings:
  61.66 GB / 4,719 clips = 13.1 MB per clip (`du` of the local store); chunk granularity UNVERIFIED. The ego-only yield rate is measured in `exit_v2_label_counts.json`; the clips needed for n = 40 follow from it.

## 6. Eval plan, families, tiers

Unchanged from v1 section 5: T1 primary, T0 a diagnostic only, paired episode-cluster bootstrap (answers "another draw of episodes", not training or inference seed), the four families reported
separately (STRATEGIC per the PI's 2026-11-16 unpause where an instrument exists, otherwise "cannot be computed: reason, n"), exit-reach as the EXIT-specific lateral outcome, nav-ablated control
for tactical. No arm is run in this package.

## 7. Mutation arms (deliberate regressions, each must go RED)

`PATH_FIRST = False` (CoT alone decides: the passes-an-exit clip becomes EXIT); `PRE_S = 0.0` (approach rows missing); `MIN_RUN_ROWS = 1` (one-row flicker accepted); `W_MATCH_S = 1e9`
(a far-away run accepted); `ANGLE_MIN_DEG = 0.0`; `EXIT_WINS_OVER_TURN = False`; `VERIFY_MD5 = False`; `EVAL_TURN_EXCLUSION = False` (R-EXIT-2P counts a turn as an exit); plus the seal tamper test.

## 8. What this does NOT claim

It does not claim the exit is correct in a map sense (the corpus has no map), nor that E-B departures are semantically exits, nor that EXIT is deployable (optimism), nor any driving result: it is a label rule,
a build, and a population census.

## SEAL

The sha256 below is the sha256 of every byte of this file ABOVE this SEAL section's last line (the file with the final `sha256:` line removed, ending at the line break before it).
The same digest is written to `PREREG_P9_EXIT_V2.sha256`. The v2 label build refuses to run if the recomputed digest differs.
sha256: 2bbd670b8d7a0f26420178f60908607d90d78c90c7d662b3066e5d5859939efc
