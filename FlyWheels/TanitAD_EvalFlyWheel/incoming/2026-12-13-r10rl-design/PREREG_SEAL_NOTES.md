# Seal notes for `PREREG_R10RL.md`, v2 at b8549389

Prepared 2026-12-16 from mirror commit `b8549389` (read-only through `git show` / `git grep`; nothing run, no Thor). v1 of the card and of these notes was prepared from `089824dc`. Base of both: `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-r10rl-design/PREREG_R10RL_DRAFT.md`. "row N" = `LITERALS_DECIDED_MM.md` row N (rows 1 to 22 at b8549389). File:line refers to `b8549389` in sections A to C and to `089824dc` in section D. **CARD READING** = a choice the card makes where no source decides it; the MM confirms or changes it before writing the blob.

Commits between v1 and v2 (`git log 089824dc..b8549389`): `8e03c0b2` (rows 17 to 22: the verdict-path fixes, `D-R10RL-VERDICT-FIX-1`) and `b8549389` (STRATEGIC + distance-keeping cells, `--family-inputs`, `sel_idx`, `D-R10RL-FAMILIES-1`). Files changed: `ddv2_refcv10.py`, `refcv10_rl_train.py`, `r10rl_read.py`, `r10rl_inrun_probe.py`, `r10rl_probe.py`, new `stack/tanitad/eval/r10rl_families.py`, four test files, `LITERALS_DECIDED_MM.md`, `GOALS_AND_CLAIMS.md`. Unchanged since v1, so their v1 line numbers still hold: `launch_gate.py`, `refcv10_rl_loss.py`, `refcv10_rl.py`, `r10rl_probe_rules.py`, `lr_schedule.py`, `r10rl_zero_smoke.py`, `r10rl_ktrl.py`, `r10rl_fill.py`, `r10rl_prelaunch.sh`, `MODEL_REGISTRY.md`.

## A. What changed from v1 to v2 (21 items)

A1. Header: "SEALED v2 at b8549389". Every file:line re-read at b8549389 (moved: `ddv2_refcv10.py` after :630, `refcv10_rl_train.py` after :612, `r10rl_read.py` throughout, `r10rl_inrun_probe.py` after :129, `r10rl_probe.py` after :338).
A2. **K3** (row 17): fires at d(t) > 3 x d(40) x S(t) / S(40), S = cumulative lr factor over updates 1..t (`ddv2_refcv10.py:633-646, 685-697`); every history row carries `lr_factor` (`refcv10_rl_train.py:946-951, 982`), and the caller passes the schedule (`refc_v3_train.py:12338` `lr_mult=sched`). ESTIMATED (analytic, warm-up 100 then cosine over 1,422): S(40) = 8.2, S(100) = 50.5, S(129) = 79.49, S(1,422) = 712.0; under coherent drift d(t)/d(40) follows S(t)/S(40), a third of the envelope; at t = 129 the old envelope 3t/40 = 9.68 was crossed by coherent drift at 9.69 (v1 B3), the new one is 29.1. Calibration at update 40, the zero-lr smoke and K3-UNARMED unchanged.
A3. Training reward logged (row 18): `finish()` returns `reward_labelled`, the mean chain reward over labelled clips only (`refcv10_rl_train.py:616-617`); micro rows and update rows log it with `frac_admitted`, `frac_veto`, `veto_only` (`:937-941, 984-992`; update value clip-weighted, `:986`).
A4. `DOSE.json` written at every ending by `write_dose` (row 18; `refcv10_rl_train.py:793-816, 1019`): means over the first and last max(1, round(0.1 n)) updates with a reward (142 of 1,422 on a full run); none written when no update was labelled. Closes v1 B4.
A5. `halt_status.json` written at every ending by `write_halt_status` (row 22; `refcv10_rl_train.py:819-827, 1020`) and is the reader's `--halt` input; `HALT.json` + `STOP` stay the supervisor's latch. Replaces v1 item 33's "the read step writes `{"halted": false}`". Closes v1 B14.
A6. LABELS and the trainer's FAIL-BUILD read **FAIL-BUILD** (row 19; `r10rl_read.py:108`). Closes v1 B5.
A7. **K4 reads ADVERSE on the halt alone** (row 21; `r10rl_read.py:603-604`). v1's stage-2 read on the halt-update EMA (v1 item 48) is dropped: optional, it cannot change the row. Closes v1 B7.
A8. HALTED next arm by rule (row 20; `r10rl_read.py:125-142`): K1, K2, K3 KL weight x5; PACE "drop the discarded supervised loss compute from the forward, then the PI's cost decision" (v1: to the PI with the half-pool variant); K3-UNARMED "gradient reachability check of gen" (v1: fix and relaunch); K5, K6 OPEN (D1; v1: KL weight x5). Closes v1 B6.
A9. In-run probe logs `selection_overlap` (rows 16, 22; `r10rl_inrun_probe.py:130, 134-143, 174`) from `sel_idx`, now written by every `--full-fan` dump (`r10rl_probe.py:339`). A diagnostic; it reads None if either dump lacks `sel_idx` (a base dump made before b8549389). Closes v1 B10.
A10. **STRATEGIC** is a REPORT-ONLY cell of the reader (`r10rl_families.strategic_cell`, `r10rl_families.py:504-565`; `r10rl_read.py:230`): S_DEC turn-active command adherence and S_GOAL endpoint error scored; lateral offset and route progress descriptive; S_GOAL heading UNAVAILABLE (plan xy only). v1 ran s3fam beside the reader.
A11. **Distance keeping** is a REPORT-ONLY, descriptive cell (`distance_keeping_cell`, `r10rl_families.py:567`; `r10rl_read.py:231, 243, 253, 301`). No real n before the Thor frame check (D9). Closes v1 B8 with A10.
A12. Stage-2 dumps of both arms by `r10rl_probe.py --full-fan --family-inputs` (`r10rl_probe.py:444-445, 462-464, 502-503, 530-532`); the read is run with `--halt <run>/halt_status.json --dose <run>/DOSE.json` besides `--expect-sample 2089 --expect-hold 3968 --hold-cap 50`.
A13. No next arm points at R10-BEV (MM ruling B9). NULL (b) and the "else" of "OFFLINE-PASS, navtest miss" are OPEN (D2) with a CARD READING proposal from A1X-C.
A14. The KL's mean over the 2 steps is stated as the MM's ruling B1 (card follows the code, `refcv10_rl_loss.py:139-141`).
A15. RL-HOLD read count 3,968: from "MEASURED, pinned" (v1 item 16) to "ESTIMATED, the proposal's count, verified at fill time" (MM ruling B11), with D3.
A16. Cost: the in-run PACE literal is separate from the PI's cap (D4); the 8 full-fan dumps are not separately priced.
A17. Crash: neither run-side file is written (`refcv10_rl_train.py:1019-1020` follow the loop), so the read returns NO_VERDICT until the run reaches an ending.
A18. `halt_status.json` carries the headline rule only (`refcv10_rl_train.py:825`), so K4 firing together with K5 or K6 reads HALTED (D6).
A19. Section 7 states the PRIMARY bar on its own line and the lineage of every next arm (A1X-C, or continuing the RL arm's own EMA).
A20. Control 8 added: rows 17 to 22 pinned by mutations that go RED (`test_r10rl_trainer_fixes.py` 18 tests, `test_r10rl_read.py` 39), and the ported STRATEGIC cell reproduces s3fam's banked fixture (`test_r10rl_families.py` 19; it runs only with `R10RL_FAMILIES_FIXTURES` set; the MM ran it, `D-R10RL-FAMILIES-1`).
A21. Estimator for the family cells named: the reader's own paired log-cluster bootstrap, injected (`r10rl_read.py:229`); it answers "another draw of LOGS" only.

## B. v1's disagreements B1 to B14: status at b8549389

| v1 | status | where |
|---|---|---|
| B1 KL sum vs mean | **DECIDED** by the MM: the card follows the code (mean). Text still says "summed": row 6 and `refcv10_rl_loss.py:9-10` | D8 |
| B2 gate text cites "row 5d" for the KL | **DECIDED**: stale comment, card unaffected; still at `launch_gate.py:1936` | D8 |
| B3 K3 inside the warm-up | **CLOSED** by row 17 (A2) | |
| B4 no dose input | **CLOSED** by row 18 (A3, A4) | |
| B5 LABELS / FAIL-BUILD read HALTED | **CLOSED** by row 19 (A6) | |
| B6 PACE / K3-UNARMED got "KL x5" | **CLOSED** by row 20 (A8); K5 and K6 left without an arm | D1 |
| B7 K4 needs a stage-2 read | **CLOSED** by row 21 (A7) | |
| B8 STRATEGIC and distance keeping | **CLOSED** by `D-R10RL-FAMILIES-1` (A10, A11), with three gaps: S_GOAL heading UNAVAILABLE; 48-agent cap (truncation counted); famext's frame gap unchecked | D9 |
| B9 R10-BEV next arms | **DECIDED**: void; next arms from A1X-C. The reader still prints R10-BEV for NULL | D2 |
| B10 overlap log not built | **CLOSED** by row 22 (A9) | |
| B11 hold count not re-counted | **DECIDED** wording: "verified at fill time by `r10rl_fill.py --stage pre`", count ESTIMATED. The code does not do it | D3 |
| B12 stale docstrings | noted, unchanged: `r10rl_probe_rules.py:10-11`; `r10rl_read.py:61, 304` | D8 |
| B13 probe cost 5 min vs 20 to 40 min | noted; the card keeps 20 to 40 min (ESTIMATED) | |
| B14 nothing writes the clean-run record | **CLOSED** by row 22 (A5) | |

## C. Disagreements still open at b8549389, for the MM (D1 and D2 before the blob)

D1. **MM BEFORE THE BLOB: K5 (harm) and K6 (collapse) have no next arm.** Row 20 names K1, K2, K3, PACE and K3-UNARMED only; `NEXT_HALTED` omits K5 and K6 (`r10rl_read.py:126-132`), so `next_arm` prints "no pre-registered next arm: do not restart; the MM reads the halt record and decides (fail closed)" (`:135-142`), and a test pins exactly that (`test_r10rl_read.py:505-518`). The draft and v1 gave them KL weight x5. Rule Zero needs a committed arm for every FAIL row. Options, not chosen here: K6 (fan collapse) -> KL weight x5, the draft's arm and the regulariser aimed at collapse; K5 (the pick got worse) -> the ADVERSE arm, a veto-only quarter epoch (`H-RL-VETO-1`). The card states the reader's text and marks the cell OPEN.

D2. **MM BEFORE THE BLOB: the arm after NULL (b) and after "OFFLINE-PASS, navtest miss" with flat probes.** Ruling B9 voids R10-BEV, but `NEXT["NULL"]` still prints "stage 0 on R10-BEV's checkpoint (features)" (`r10rl_read.py:121`); the navtest-miss arm is card-only (stage 3 is not read by this reader). CARD READING proposal from A1X-C: the same pilot with the `gen` copy widened to the last two decoder layers. It attacks the same unknown the R10-BEV arm did (can frozen A1X-C features rank nearby plans; DESIGN sec. 1), but needs a PI ruling, because Q2 approved one layer (`D-R10RL-PI-Q2-1`). Cheaper alternative with no new ruling: the draft's no-sampler arm (regress each top-16 candidate towards its better-scored fan neighbours; draft sec. 4; the labels exist). Fix the reader's text in the same commit as the decision. Also a CARD READING: "one more epoch" arms continue the RL arm's own EMA (A1X-C's lineage), which the card reads as within B9.

D3. **B11's wording is not what the code does.** `r10rl_fill.py --stage pre` resolves and hashes the hold file (`r10rl_fill.py:7, 47`) and counts no read set: no count, cap or `3968` appears in the file (`git grep` at b8549389). The only check of the count is the reader's `--expect-hold 3968`, which reads FAIL-BUILD on a mismatch (`r10rl_read.py:402-405`), after the pilot has spent its GPU time. Either add the min(n, 50) count of the hold read set to `--stage pre`, or reword to "checked at the read". Row 3b's "re-counted at seal" is likewise not done (no Thor here).

D4. **The PI's cap and the PACE stop are two literals.** The gate reads `_R10RL_COST_CAP` against the G-LIVE pace (`launch_gate.py:1949, 2436-2443`); the in-run stop uses `PACE_CAP_S = 8.5` (`ddv2_refcv10.py:619`). Nothing ties them. If the PI approves another value, change `PACE_CAP_S` in the same commit, or the run halts at, or runs past, a cap the PI did not approve.

D5. **K3 falls back silently.** `k3_lr_ratio` returns t/40, the envelope row 17 replaced, when any history row lacks `lr_factor` or S(40) <= 0 (`ddv2_refcv10.py:639-640, 644-645`), with no flag in the halt record. Reachable only by resuming from a checkpoint whose history was written before `8e03c0b2`; the pilot starts fresh, so the card is unaffected. Recommend refusing instead. Related: `--lr-schedule` is not in `R10RL_VALUES` (`launch_gate.py:1927-1930`); cosine is the trainer default (`refc_v3_train.py:13770`). S(t) follows whatever schedule runs, so K3 stays consistent, but the card's "cosine" rests on a default, not a pinned literal.

D6. **Simultaneous K4 + K5/K6 reads HALTED.** `halt_status.json` keeps the headline rule only (`refcv10_rl_train.py:825`); the headline order is FAIL-BUILD > HALTED > ADVERSE (`r10rl_probe_rules.py:90-95`; `r10rl_inrun_probe.py:184-199`), so a probe firing K4 and K5 together reads HALTED with D1's empty arm; K4 stays in `HALT.json` `also`. Consistent with the precedence; decide it with D1.

D7. **No kit stage makes the stage-2 dumps.** `--family-inputs` appears only in `r10rl_probe.py`, `r10rl_read.py` and `r10rl_families.py` (`git grep` at b8549389, tests aside); `r10rl_prelaunch.sh` stops at the gate. Both arms need fresh dumps (stage 0's lack `fan_terms` and the family inputs). An ops item before stage 2, not before launch; the card names the flags.

D8. Stale text, no effect on the card: row 6 and `refcv10_rl_loss.py:9-10` say "summed" (B1); `launch_gate.py:1936` cites "row 5d" for the KL (B2); `r10rl_probe_rules.py:10-11` and `r10rl_read.py:61, 304` call settled literals "the reader's reading" (B12); `r10rl_read.py:300` stamps LONGITUDINAL "PARTIAL" even when distance keeping is COMPUTED; `D-R10RL-VERDICT-FIX-1` still lists seal B8 as OPEN, which `D-R10RL-FAMILIES-1` closed.

D9. **famext's frame gap.** `D-R10RL-FAMILIES-1`: the cache-frame vs `human_future_poses` gap inherited from famext is unresolved; famext's own fixture could not be reproduced (analytic controls instead). The card forbids quoting a real distance-keeping n before the Thor check on the first real dump.

## D. Departures from the draft (v1's list, kept; file:line at `089824dc`; "[v2: An]" = superseded by section A)

1. Status: DRAFT -> prepared for seal; sealed by writing the blob into `_R10RL_PREREG_BLOB` (`stack/scripts/launch_gate.py:1948`, open item `:1992`). [v2: A1]
2. [PI] frozen ranking copy -> RULED "Yes allow it" (`D-R10RL-PI-Q2-1`).
3. [PI] five departures from DDv2 -> RULED "Yes, all five"; the KL term is in (`D-R10RL-PI-Q3-1`).
4. Pool "99,400 minus RL-HOLD" -> 91,042 eligible clips in 1,046 logs (row 2; `PREREG_R10RL_STAGE0.md` sec. 3).
5. Epoch "one pass" -> 1,422 updates = 5,688 micro-steps of 16 = 91,008 clips, 34 unused (row 2; `launch_gate.py:1927`).
6. Probe points "20 to 100 % of the epoch" -> after updates 284, 569, 853, 1,138, 1,422 (row 2; `stack/tanitad/refs/refcv10_rl_train.py:744-750`; `--snapshot-steps`, `launch_gate.py:1927`).
7. Dose "chosen by stage 0" -> D1, sigma_lon 0.0625, sigma_lat 0.025 m/s^2 (row 1; `stack/tanitad/rl/ddv2_refcv10.py:96`; `D-R10RL-STAGE0-READ-1`).
8. Rank key "A1X-C's" -> the current model's key through the frozen `rank` copy; a reading, not a departure (row 16).
9. Bar on the 410 clips whose human plan fails NC or DAC -> A1X-C's deployed pick, scored in the same labeller call (rows 9, 15; `refcv10_rl_train.py:23, 585-592`).
10. KL "0.04 x KL over all 149" -> exact 2-D Gaussian on the slot-mean of the policy mean, MEAN over the 2 steps, uniform over the fan, then over clips (row 6 + MM correction in `WP_A2_REPORT.md`; `stack/tanitad/refs/refcv10_rl_loss.py:116-142`). [v2: A14, MM ruling B1]
11. Plans labelled per clip 101 (DESIGN sec. 8) -> 102: slot 101 is the bar plan, or the human plan again as a determinism control (`refcv10_rl_train.py:18-24`).
12. Labeller: real PDM backend, 10 workers; the synthetic backend is forbidden at launch (`launch_gate.py:1930, 1987-1988`).
13. Trained list: "`r8_mod` slot 3" -> `core.decoder.r8_mod.proj.3.`; `time_mlp` stays frozen (`stack/tanitad/refs/refcv10_rl.py:9-11, 19-24`).
14. In-run probe set "1,000 fixed RL-HOLD tokens" -> the smallest-sha256 rule and sorted-list sha256 `6f0f0a77...` (row 3a).
15. In-run probes read the EMA at their update (row 14).
16. Offline hold set "5,000 tokens, at most 50 per log" -> 3,968 tokens, cap 50 kept (row 3b; count MEASURED on Thor, `LITERALS_PROPOSAL.md` sec. 3). [v2: A15, count stated ESTIMATED by MM ruling B11]
17. Which 50 tokens of a log above the cap -> the 50 with the smallest sha256(token), as row 3a (CARD READING; the count 3,968 = sum of min(n, 50) does not depend on it).
18. The read passes `--expect-hold 3968` (CARD READING; the reader's default 0 means "not checked", `stack/scripts/r10rl_read.py:667`).
19. K1 "3x its own maximum over the smoke" -> median of 20 updates of the pre-clip gen grad norm > 3 x the smoke maximum, rounded up at 9 digits (row 5a; `ddv2_refcv10.py:621, 657-662`; `stack/scripts/r10rl_zero_smoke.py:61-99`).
20. K2 -> statistic defined (share of chains with |final normalised a_lon| > 1.0), floor 0.02 (row 5b; `ddv2_refcv10.py:592-616`).
21. K3 CHANGED -> armed at update 40 from the run: d(t) > 3 x d(40) x t / 40 (row 5c; `ddv2_refcv10.py:617-618, 667-678`). [v2: A2, row 17]
22. K3-UNARMED added: d(40) of 0 or not finite halts (`ddv2_refcv10.py:671-675`).
23. Halt arming: both literals > 0, missing or 0 refused (row 5d; `ddv2_refcv10.py:624-650`; `refcv10_rl_train.py:152-162`).
24. K4 -> any of NC, DAC, TTC per probe; fires on the last two probes, even on different terms (row 11; `stack/tanitad/rl/r10rl_probe_rules.py:40-51`).
25. K5, K6: strict inequalities; K6 endpoint spread = mean over tokens of the RMS distance of the 149 end points from their centroid; a base spread of 0 is unevaluable (row 12; `r10rl_probe_rules.py:16, 54-76`).
26. PROBE-UNEVALUABLE added, outcome FAIL-BUILD (`r10rl_probe_rules.py:12-13, 79-87`; `D-R10RL-READER-1`).
27. Pace "8.5 s per 16-clip step over steps 200 to 1,200" -> per micro-step, micro-steps 200 to 1,200, judged once 1,200 exists (row 4; `ddv2_refcv10.py:619-620, 679-683`).
28. LABELS stop: more than 2 % of sets unlabelled after at least 200 sets, or the labeller unavailable (`refcv10_rl_train.py:63-64, 410, 416-417`). [v2: A6, its outcome is FAIL-BUILD]
29. Trainer FAIL-BUILD stop: stale or misrouted label; human plan scored twice differs by more than 1e-6 (`refcv10_rl_train.py:66, 410, 586-591`). [v2: A6, its outcome is FAIL-BUILD]
30. Several rules at once: the headline is the first by FAIL-BUILD > HALTED > ADVERSE, others under `also` (`r10rl_probe_rules.py:90-95`; `refcv10_rl_train.py:760-767`). [v2: A18]
31. HALTED also covers PACE, K3-UNARMED and any unknown rule, fail closed (`r10rl_read.py:40-42, 101, 568`; MM fix in `D-R10RL-READER-1`).
32. NO_VERDICT added: a higher row that cannot be evaluated blocks every later row (`r10rl_read.py:43-44, 557-605`).
33. A HALT.json without the `halted` key reads as halted; a clean run needs an explicit `{"halted": false}`, written by the read step (`r10rl_read.py:536-542`; `D-R10RL-B3-1`). [v2: A5, the trainer writes `halt_status.json`]
34. Clause 1: "mean gain" read as the mean over the two seeds, with CI-lo > 0 at each seed (`r10rl_read.py:33, 450-456`).
35. Clause 3: floor = |A1X-C pick mean seed 0 - seed 1|, and the gain must also be > 0 (row 10; `r10rl_read.py:35, 476`).
36. Clause 4 reads the pick's NC, DAC, TTC, EP; clause 5 is judged per set and per seed (`r10rl_read.py:478-502`).
37. KEY-MISMATCH: mean over the two seeds on the hold set (`r10rl_read.py:38, 506-512`).
38. The read refuses a fan of other than 149 plans and needs full-fan dumps (`r10rl_read.py:99, 387-389`; `D-R10RL-FULLFAN-1`).
39. Dose window "first and last tenth" -> updates 1-142 against 1,281-1,422, mean chain reward in PDMS points over labelled clips only; bar 1.0 (CARD READING; `r10rl_read.py:97, 545-554`). [v2: A4, row 18 decides it and `write_dose` produces it]
40. TACTICAL thresholds (1.0 m, 2.0 m) and the LATERAL move mask (0.25 m) fixed, REPORT-ONLY (row 13; `r10rl_read.py:104-106`).
41. STRATEGIC: "UNAVAILABLE on the bridge" -> NOT paused (PI 2026-11-16); run `s3fam.py` REPORT-ONLY where its inputs exist (CARD READING; see B8). [v2: A10]
42. Distance keeping: "UNAVAILABLE" -> run `famext.py` REPORT-ONLY where its inputs exist (CARD READING; see B8). [v2: A11]
43. A1X-C pinned by sha256 and bridge config (`PREREG_R10RL_STAGE0.md` sec. 2; AMENDMENT1 sec. 1); Thor F_inf 0.049 added, INHERITED (`MODEL_REGISTRY.md:6281`).
44. KT-RL added as a precondition with its pre-stated bar (`stack/scripts/r10rl_ktrl.py:10-17`; `WPB_TRAINER_PLAN.md` sec. 1.4; pin `launch_gate.py:1951`).
45. K1/K2 literals: "[MM]" -> derived by `r10rl_zero_smoke.py derive`, rule and FAIL conditions stated (`r10rl_zero_smoke.py:4-9, 18-20`; pin `launch_gate.py:1950`).
46. Deliberate regressions: 4 named -> the 13 gate arms of `R10RL_ARMS` (`launch_gate.py:1959-1960`).
47. HALTED next arm split by rule: K1/K2/K3/K5/K6 keep "KL weight x5"; PACE -> the PI with the half-pool variant; K3-UNARMED, LABELS, trainer FAIL-BUILD -> fix and relaunch (CARD READING; see B5, B6). [v2: A6, A8; K5 and K6 OPEN, D1]
48. A K4-halted run is read at stage 2 on the EMA of its halt update (CARD READING; see B7). [v2: A7, void]
49. Cost: "per step" -> per 16-clip micro-step; still PENDING the PI; 13.4 h at the cap (row 4); probes 20 to 40 min each (`thor_kit/THOR_KIT_RUNBOOK.md` stage 2, scaled). [v2: A16]
50. Estimators: the three variances (logs, training seed, inference seed) named per interval (CLAUDE.md `H-ESTIM-SEED-1` rule; `r10rl_read.py:62-63`).
51. Draft sec. 12 open items closed: Q2, Q3 (rows 2, 3 above), pool human plan (`D-R10RL-POOL-HUMAN-1`), gate profile (`D-R10RL-B4-1`).

Unchanged from the draft: the question; the +1.0 gain bars; clauses 2 and 5; KEY-MISMATCH G >= +1.0, S <= -0.5; LEVER-PASS and F_inf; K5 0.5; K6 1.0 and 60 %; the dose bar +1.0; the 2,000-draw estimator; the next arms of PASS, KEY-MISMATCH, UNDERDOSED and ADVERSE. Changed next arms: HALTED (row 20), NULL (b) and the navtest-miss fallback (B9, D2).

## E. Housekeeping

Nothing in `C:/Users/Admin/tanitad-push` or `E:/Projects/TanitAD` was written, checked out, committed or pushed. The two files here were rewritten in place (LF, UTF-8). Scratch data: six `git show b8549389:<path>` exports written to the session scratchpad for line-number reading, re-creatable from git, deleted at the end of this job and logged in the hand-back.

## F. MM amendment v2.1 at 828f1221 (2026-12-16)

The MM decided D1, D2, D4, D5 and D6 as LITERALS rows 23 and 24 and had them built; D3, D7 and the D9 instrument were built as well. The card now reads "SEALED v2.1 at 828f1221". Its file:line citations stay at b8549389 except in the cells these rows changed, which cite the rows.

* D1 closed (row 23): K5 and K6 lead to KL weight x5, restart from A1X-C; the reader's `next_arm` prints it (808c2f22).
* D2 closed (row 23): NULL (b), and "OFFLINE-PASS, navtest miss" with flat probes, lead to training the selector too (`gen` + rank) from A1X-C. That is an architecture change, so it is a NAMED BLOCKER pending the PI's go, not an arm the MM starts. The reader no longer prints R10-BEV (808c2f22).
* D3 closed: `r10rl_fill.py --stage pre` counts the pool, hold and row-9 lists into the fills record; `--expect-pool`, `--expect-hold` and `--expect-row9` have no defaults and refuse a mismatch; an uncountable file reads None, not 0 (828f1221).
* D4 closed (row 24): the gate refuses unless the cost pin equals `ddv2_refcv10.PACE_CAP_S`, with open item `R10RL-COST-PACE`; the cap itself stays unset until the PI approves one (828f1221).
* D5 closed (row 24): a K3 history row without `lr_factor` halts as FAIL-BUILD rule `K3-NO-LR` (808c2f22). The gate requires `--lr-schedule cosine` and `--warmup 100` in the RL argv (828f1221). A1X-C's argv names no schedule; cosine is the trainer default (`refc_v3_train.py:13770`) and the trainer hands its schedule to the RL loop as `lr_mult` (`refc_v3_train.py:12338`), so S(t) is the sealed schedule (S(40) = 8.2, S(1,422) = 712.0).
* D6 closed (row 23): `write_halt_status` now carries the `also` list; it was dropping it, so the reader could not have seen a K4 beside K5 or K6. The reader reads FAIL-BUILD if any fired rule is a build rule, else ADVERSE if K4 is among the fired rules, else HALTED (808c2f22).
* D7 closed: `stack/scripts/r10rl_stage2.sh` runs the stage-2 steps `dumps` (8: set x arm x seed), `frame` and `read`, each with the PI's go; ESTIMATED 8 to 16 h GPU for the dumps, minutes for the rest (828f1221).
* D8 open, no effect on the card: the stale texts listed above.
* D9 instrument built: `stack/scripts/r10rl_famext_frame.py`, the kit's `frame` stage; the read refuses without its PASS, and `--no-frame-check` writes `DK_NOT_QUOTABLE.txt`. The check itself has not run: it needs Thor, a real metric cache and the PI's go, and its extraction from a real `metric_cache.pkl` is untested (828f1221).
