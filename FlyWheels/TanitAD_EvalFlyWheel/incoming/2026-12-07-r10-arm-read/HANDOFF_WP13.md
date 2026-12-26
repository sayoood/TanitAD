# WP13 hand-back: the S3 outcome logic (`code/r10_s3_outcome.py`, `tests/test_s3_outcome.py`) -- with MM rulings

Built by a Sonnet agent 2026-12-11 from the S3 card DRAFT (`../2026-12-11-r10s3-prereg/PREREG_R10S3.md` sec. 2.3, 3, 4, 5, 6, 9). Pure function
`compute_outcome(inp)` (CLI `--inputs/--out-dir`): H1-H4 with numbers, F_train / F_inf, the convergence guard, the family guard (H3), R10-DD (D-a, D-b,
CAP GUARD), the sec. 6.1 / 6.2 outcome row with its NAMED next arm, beside-only reports, STRATEGIC-UNCONVERGED; `presentable` False and `mark`
"DRAFT-CARD" while `r10_s3.CARD_SEALED_SHA256` is None. Refuses (exit 2) on a missing or malformed input, an absent (training seed, inference seed)
cell, or a separated claim on one estimator. No existing kit file changed. Tests 57 (one per outcome row, a RED arm per clause, refusals, OFF identity).

MM verification (2026-12-11): blobs equal the manifest; every pre-existing kit file hash-identical to a06210f7; mutation `need = 1.0 * max(F_train,
F_inf)` (the constant left intact) turns 4 behaviour tests RED, mutation of the constant `H2_MULT` turns its pin RED; restored file re-run 57/57.

## The agent's readings of ambiguous card text, and the MM's rulings (bind the card's sealed text)
1. `mechanism_check`, `controls`, `strategic_loss` always required; `convergence` only when H1-H4 hold (sec. 3.2 point 5). **ACCEPTED.**
2. STOPPED-BY-RULE returns without the pairs; the choosing measure `R10S3-STOP-NEXT` is an optional `stop_next` input, else both redesigns are named
   and marked OPEN. **ACCEPTED.**
3. STRATEGIC-UNCONVERGED: drop = mean(first half) - mean(second half) of the logged `r10_str` tail; noise = std of step-to-step differences; flagged
   on R10-H of either training seed; changes the next arm only for a plain NULL (names the strategic pre-fit), the plan sec. 4.1 arm stays beside.
   **ACCEPTED, with the window fixed:** the tail is the logged `r10_str` rows with 18,717 <= step <= 21,837 (the convergence guard's window). The card
   states this at the seal (open item R10S3-PREREG).
4. A family cell present as UNAVAILABLE gives INCOMPLETE_FAMILIES (no verdict); a cell absent from the input is a refusal. **ACCEPTED** (CLAUDE.md
   four-family rule 5: a family that cannot be computed is reported per family with its reason and n, never silently dropped).
5. A failed control gives FAIL-BUILD and R10-DD "NOT-DECIDED". **ACCEPTED.**
6. `controls` = 12 required names (C-ZG, C-UPLINK, C-LIVE, C-DVB, C-LEAK, C-D1, C-EQ, C-PREM, C-REACH, C-RUN, C-COUNT, C-XTAC); C-EQHF rides in the
   pair records' `failed_controls`. **ACCEPTED.**
7. The family cell keys (e.g. `TAC_traj_lat_correct`, `TAC_traj_lon_correct`) are normalised INPUT keys; no emitter produces them yet and no builder
   maps the s3fam / `paired_families_navsim` outputs into this input. **⛔ OPEN ITEM `R10S3-FAMINPUT`:** until that builder exists and is tested on a
   real A1X-C family dump, this outcome logic is BUILT BUT UNREACHABLE from the real family instruments (CLAUDE.md "built, tested, and unreachable
   from its caller"). Next WP.
