# PREREG P9-EXIT: an EXIT nav command for the PhysicalAI line (refcv10 plan item P9)

Sealed 2026-12-06, BEFORE any EXIT label output was produced. The only label facts read before sealing are the
existing counts in `exit_corpus_counts.json` (TAKE_EXIT rows/clips, fed nav token, median speed) and the builder
source `stack/scripts/build_v9_labels.py` (read for field semantics, no label values). Evidence class of every
number below: ESTIMATED (priors from those counts), to be replaced by MEASURED in `exit_label_counts.json`.

PI context (12-06): "Regarding exit: yes, the question how should we create this in our training corpus from
the AV data set". Rule below is the MM proposal; the PI has not yet ruled on its constants (see section 9).

## 1. The rule R-EXIT-1 (exact)

Inputs are columns of the v9 label release, read-only (`row__*` arrays, one entry per `(clip, k)` row):

| symbol | column | meaning |
|---|---|---|
| E_L, E_R | `row__goal_y` AND `row__goal_w`, bit `1<<14` (TAKE_EXIT_L) / `1<<15` (TAKE_EXIT_R) of the 22-token goal vocabulary | WHAT. The Alpamayo CoT says "exit", on the builder's VLM frames only (`|now - NOW*| <= 2 s`), after the builder's own both-exit-sides drop and side-conflict gate. y alone is not enough: the weight bit w must also be set. |
| theta | `row__rc_A50_psi` | WHERE. Heading of the sigma = 8 m smoothed ego-FUTURE path, 50 m of arc ahead of this row's NOW, relative to the NOW heading, in DEGREES, LEFT = POSITIVE. |
| tok0 | `row__nav_token` (and, separately, `row__nav_token_ttime`) | the nav token fed today: 0 FOLLOW_ROAD, 1 TURN_L, 2 TURN_R. |

Side convention: left positive, exactly the builder's (`rc_point`: psi_rel = path heading minus NOW heading,
NOW-frame y points left; `Turn.dyaw_deg` left positive). EXIT_L is side +1, EXIT_R is side -1.

Per row, in this order:

1. If E_L and E_R are both set: `conflict`. nav token unchanged, `nav_exit_loss_w = 0`.
2. Else if neither is set: row untouched. Token unchanged, `nav_exit_loss_w = 1`, `exit_state = none`.
3. Else (exactly one side s in {L, R} is set, the CoT WHAT is present):
   * theta not finite: `undetermined`. Token unchanged, `nav_exit_loss_w = 0`.
   * `agree` iff the CoT side matches the sign of theta AND `|theta| >= 15.0` degrees (inclusive, at 50 m, no speed
     condition at all). Then the token becomes **EXIT_s: new id 3 = EXIT_L, 4 = EXIT_R**, whatever tok0 was
     (**EXIT wins over TURN**, which wins over FOLLOW), and `nav_exit_loss_w = 1`.
   * otherwise `disagree` (CoT and path disagree: |theta| < 15, or the opposite side). Token unchanged,
     `nav_exit_loss_w = 0`.

The same decision is applied to `nav_token_ttime`: the output carries both `nav_exit_token` (from `nav_token`) and
`nav_exit_token_ttime` (from `nav_token_ttime`), changed on exactly the same rows. `nav_exit_loss_w` is a nav-head
loss weight; it does not mask any other loss. The rule never changes a row outside the CoT window, never changes
any existing label file, and is a pure function of the columns above (deterministic, no randomness, no RNG).

Window / how the future path is measured: one value per row, `row__rc_A50_psi`, with the builder's sigma = 8 m
path (the INPUT path). Not the heavy sigma = 25 m path (it would smooth a 15 deg ramp away). `row__rc_A50_valid`
(the builder's chord-sagitta gate, made for turns) is NOT used as a gate; its agreement is reported as a diagnostic.

Known consequence, stated now, not discovered later: E is known only on the +-2 s VLM window around NOW*
(about 40 rows per exit clip), so EXIT is fed ONLY inside that window. The approach to the exit before it is fed
FOLLOW_ROAD or TURN as today. A pre-roll extension is a separate variant (section 9, Q2), not part of this rule.

## 2. Expected counts (ESTIMATED priors, with tolerance)

Priors: CoT EXIT_R 5,072 rows / 128 clips, EXIT_L 796 / 20 (train4572); eval139 EXIT_R 237 / 6, EXIT_L 0.
The agree fraction is committed as a range, not a point; a miss is reported as a MISS and investigated, the rule
and the ranges are NOT edited afterwards.

| quantity | train4572 | eval139 |
|---|---|---|
| CoT rows E_R (base for R) | 5,072 exactly | 237 exactly |
| CoT rows E_L | 796 exactly | 0 exactly |
| EXIT_R agree rows | 2,536 to 4,565 (50 to 90 %) | 119 to 213 |
| EXIT_L agree rows | 318 to 716 (40 to 90 %) | 0 exactly |
| EXIT_R clips with >= 1 agree row | 90 to 128 | 4 to 6 |
| EXIT_L clips with >= 1 agree row | 12 to 20 | 0 |
| `undetermined` (theta NaN) share of CoT rows | <= 5 % | <= 5 % |
| conflict rows (both sides set) | 0 exactly (builder drops both-exit) | 0 exactly |
| agree rows whose old nav_token was FOLLOW_ROAD | 50 to 80 % of agree rows | 50 to 80 % |
| rows whose token differs from base | EXACTLY the agree rows (ids 3 and 4 are new, so every agree row changes) | same |
| rows outside the CoT exit rows with changed token or weight != 1 | 0 exactly | 0 exactly |

Cross-check available from existing counts: 1,560 of the 5,072 train EXIT_R rows are geometric turns
(`is_turn`, >= 30 deg sustained) and are fed TURN today; they are expected to be in `agree` almost entirely.

## 3. Admissibility argument

* **What the EXIT token is computed from.** (a) The Alpamayo teacher CoT text of that clip, extracted offline by
  `alpamayo_semantics` / `cot_tokens_v7` into the goal bits E_x; (b) the ego's own future path (`rc_A50_psi`). Nothing else.
* **It never reads the situation classifier.** Neither input is an output, posterior, argmax or embedding of the
  TanitAD situation classifier or of any trained TanitAD head. The CoT comes from the offline teacher, upstream of every
  trained model of ours. The check of CLAUDE.md ("could this have been computed from the situation classifier's
  output?") answers NO. The goal path and the situation path stay information-disjoint.
* **Labels may use ego, inference is vision-only.** The label build uses ego-future freely (allowed). At inference
  the EXIT token is a SUPPLIED nav command, exactly as TURN is today (nav is an INPUT at training AND inference);
  the model sees no ego-future and no CoT.
* **A supplied route on PhysicalAI is optimistic by construction.** The only route supplier here is the ego's own
  future path (`policies.nav = allow_oracle_nav (ego-future)`), and the EXIT gate adds a CoT that was written from the
  same clip. So a score with EXIT fed is an upper bound on what a deployed router (map or predicted goal) can give.
  It is the same optimism TURN already carries; EXIT does not remove it. A predicted geometric goal point stays the
  preferred deployable form and is outside this package.
* **ECHO RISK, the one that matters (found while writing this).** The tactical goal-head target TAKE_EXIT_x is
  the same CoT bit E_x. On agree rows the nav token EXIT_x is E_x AND a path side, so a tactical head that sees
  the EXIT token can read its TAKE_EXIT target from its own input (the nav-echo defect, flagship v1: bijection read
  as skill, score 1.0000). Therefore: tactical-family exit-decision numbers with EXIT fed are NOT quotable as
  skill. They are reported only with the nav-ablated control beside them (token swapped to the row's old value),
  and the executed outcome (section 5) is the scored quantity, not the goal bit.

## 4. Label-time clock

* The token at row k is a function of (CoT window around NOW*, ego path from NOW(k) to NOW(k) + 50 m of arc).
  That is FUTURE information with respect to row k, entering ONLY the nav label, which is the established practice
  for the whole nav channel (TURN is built from the same ego-future). No future value enters any model INPUT other than
  that label token. The CoT window can include frames up to 2 s after a row's NOW; the same statement holds.
* No time-of-NOW is shifted: rows are the builder's `(clip, k)` rows, `now_s = grid_start_s + k * dt_s` (builder
  clock rule). The patch is row-aligned by index to the base store; its first-order check is `n_rows` and the base
  npz md5 recorded in it.
* The arc lookahead is 50 m regardless of speed; at 12.7 m/s median that is about 4 s, inside the builder's
  `nav_h_s = 6 s` horizon. A clip that ends before 50 m of valid path gives theta = NaN: `undetermined`.

## 5. Eval plan (four families, on the exit rows)

Rows: eval139 exit rows, n = 237 rows in 6 clips (EXIT_R only). **UNDERPOWERED by construction: 6 clusters.**
Any statement from them is DESCRIPTIVE; a decision needs the train-split holdout or a bigger eval set (section 9, Q3).

* Tier: **T1 (action-closed loop) is the primary tier** for every claim; T0 (teacher-forced) is a WM diagnostic only,
  stamped on every number. Instrument: `taniteval/tools/t1_eval.py`.
* Estimator: paired episode-cluster bootstrap (`taniteval/ci.py`), same windows for both arms; name which variance
  the interval answers (episodes; not training seed; not inference seed). A lever claim also needs a replicate arm.
* Families, each reported separately, never pooled:
  * LONGITUDINAL: target-speed accuracy and distance-keeping (headway / time gap to the lead, where one exists) over the exit rows.
  * LATERAL: heading error, curvature error, yaw-rate error, cross-track, plus the EXIT-specific outcome:
    **exit-reach** = executed path heading at 50 m of arc is on the commanded side with |theta| >= 15 deg (same measure as the label).
  * TACTICAL: selected vs executed manoeuvre, confusion over the classes, goal selection; with the nav-ablated control (section 3 echo risk).
  * STRATEGIC: not computable on PhysicalAI (no route/goal labels in the published corpus; see CLAUDE.md read-set
    notes); reported per family as "cannot be computed: reason, n" if no instrument exists at eval time. Never dropped silently, never a pass.
* ADE stays, as a row of the four, not the result.

## 6. Bars, both outcomes committed in advance

**A. LABEL BUILD (this package, decided by `exit_label_counts.json`)**

| id | bar | on FAIL |
|---|---|---|
| B1 | Every row outside CoT exit rows is bit-identical to base (token, ttime token) and has `nav_exit_loss_w = 1`: 100 % | build defect: patch NOT released |
| B2 | Base npz md5 equals its manifest `npz_md5`; patch md5 reproducible on re-run | patch NOT released |
| B3 | Each count in section 2 is inside its range | patch released, tagged MISS, goes to the PI with the measured numbers; rule and ranges are not edited |
| B4 | EXIT token on a row with no E bit: 0 rows | build defect |
| B5 | EXIT_x token on a row whose theta has the wrong sign or |theta| < 15: 0 rows | build defect |
| B6 | All four mutation arms go RED, the unmutated tests are green | package not accepted |

PASS (B1, B2, B4, B5, B6 and B3) means the patch is handed to the MM for the later wiring. B3 MISS with the rest green
means handed over flagged. Any of B1, B2, B4, B5, B6 failing means the next lever is the fix of the build, executed in
the same run.

**B. DOWNSTREAM ARM (not run here; committed so it cannot move after seeing data)**

Arm EXIT-ON (EXIT tokens + nav_exit_loss_w) vs control EXIT-OFF (same corpus, same flags, old nav token, weight 1).
Tier T1, eval139 exit rows, plus a replicate of EXIT-OFF with a different seed for the noise floor.
* P1 (lateral, exit-reach): EXIT-ON >= 0.60 AND EXIT-ON minus EXIT-OFF >= +0.25, paired cluster CI separated from 0 AND
  larger than the replicate floor. PASS: EXIT is a lever; proceed to the pre-roll variant and the wider corpus.
  FAIL: EXIT is not read as a command at this size; the NEXT lever executed in the same run is the pre-roll window
  (command fed on the approach, Q2) then a predicted goal point. A FAIL is never the deliverable.
* P2 (non-inferiority): TURN rows and FOLLOW rows, lateral and longitudinal families, EXIT-ON not separated worse than EXIT-OFF.
  FAIL: EXIT is cut or re-weighted; reported with the failing rows, not summarised.
* P3 (echo control): with the EXIT token swapped back to the old token at inference, exit-reach must fall by >= 50 % of
  the P1 gain. If it does not, the arm is not reading the token and P1 is void.
* If 6 clusters cannot separate anything: reported UNDERPOWERED with the interval, not as a pass or a fail.

## 7. Outputs of this package

`build_exit_nav_labels.py`: patch npz (`nav_exit_token`, `nav_exit_token_ttime`, `nav_exit_loss_w`, `exit_state` codes
0 none / 1 agree / 2 disagree / 3 undetermined / 4 conflict, `exit_side`, plus identity fields), md5 file, counts JSON.
Existing label files are opened read-only and never rewritten. No clip identifiers in anything meant for git.

## 8. What this rule does NOT claim

It does not claim the exit is correctly labelled in a map sense (no map exists in the corpus), it does not extend the
command to the approach, and it does not make EXIT deployable (optimism, section 3).

## 9. Open questions for the PI

* Q1: the constants: 15 deg, measured at 50 m, sigma = 8 m path, no speed condition. 50 m was chosen so that the
  measurement lands inside the nav horizon at the median exit speed; PI may prefer another distance.
* Q2: feed EXIT on the approach too (needs the exit time from the ego path, i.e. a pre-roll before the CoT window)?
  This rule feeds it only inside the +-2 s CoT window.
* Q3: eval139 has 6 exit clips. A decision needs a larger exit eval set or a train-split carve-out; both touch parity.
* Q4: disagreement rows keep their old token but get nav weight 0 (as proposed). Alternative: drop the row from the corpus.

## SEAL

The sha256 below is the sha256 of every byte of this file ABOVE this SEAL section's last line (i.e. the file with
the final `sha256:` line removed, ending at the line break before it). The same digest is written to
`PREREG_P9_EXIT.sha256`. The label build refuses to run if the recomputed digest differs.
sha256: 65d64e77c22d9a044100f66def86a581dfad707b69d3989913cfad5cded5b181
