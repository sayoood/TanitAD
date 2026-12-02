# MM rulings on the post-training driver (2026-12-02 ~19:50Z, REFe Master Mind)

These rulings are made BEFORE any forecast head is trained, dumped or read. No forecast-head number exists yet. They concern only `HANDOFF.md`'s 11 interpretations and its named blocker. No bar, arm, threshold, seed or population moves.

## Interpretations (I1-I11 in HANDOFF.md; I1-I6 also in `calib_f.INTERPRETATIONS`)

| # | ruling | why |
|---|---|---|
| I1 | ACCEPT. A head's "gain under R*_JF" is the head's survivors alone, re-ranked, paired vs C1, on the 2,247 READY tokens. The composed J_F gain is reported separately. | §5 lists these gains as descriptive. The deciding read is J_F (§7). |
| I2 | ACCEPT, with a LABEL. Every report row must name the quantity as "velocity error (cv roll-out ADE of the head's own velocity, matched TPs at 2 m)". It must never appear as bare "velocity error". | VAGT §6, which the card defers to, has no separate velocity-error function. This is the parent's measured quantity. It mixes t0-position and velocity error, so the label says what it is. CTRL-HIST-SHUF compares two heads on the same matched population, where velocity drives the difference. |
| I3 | ACCEPT. Step 4 CAL-NULL is evaluated on VA-F alone, over 3,482 tokens, under both rankings. | This mirrors VAGT step 4 with VA replaced by VA-F, as §5 directs. |
| I4 | ACCEPT. g1 = HF-s0's tau*_F0 status is TARGET. | This is D7 §2 g1 with VA replaced by VA-F. |
| I5 | ACCEPT, labelled INHERITED. The final report cites the parent CONTROLS.json path and sha256. MONO (ii) is per head. | These controls do not depend on the head. They are not re-run, and they are not presented as re-run. |
| I6 | ACCEPT. Point gains only, with n and the 3-log caveat stated. | |
| I7 | ACCEPT. A family failure at the ADOPT point is reported UNNAMED. | This follows the D7 convention. |
| I8 | ACCEPT as a DESCRIPTIVE label only. It decides nothing. | |
| I9 | ACCEPT. All §11 labels that hold are listed, and the primary label is the first in card order. | |
| I10 | ACCEPT. A head with no tau is not read, and the R/H clause fails by absence, reported as such. | An arm that cannot be calibrated has no read. That is a result, not a PASS. |
| I11 | ACCEPT. | CALIB_F is enforced twice, by W2 and by `read_f.py`. |

## Named blocker: CTRL-FRAME per run, FIXED by the MM

- **What was wrong:** `build/dump/forecast_dump.py` ran CTRL-FRAME only offline (NAVTEST_SWEEP.json, and ERRATUM_1's HC40 list), never on the records it dumps.
- **The fix:** `partition()` now calls `ctrl_frame_record()` on every READY record. The record must pass `HF.check_frame_record` at the card's 60 ms bound, or the dump REFUSES. The swapped-slot regression must FAIL wherever timestamps, targets or pickle-order positions exist, or the dump REFUSES. Counts go to `<out_dir>/ctrl_frame_<set>.json` and a `ZZCTRLFRAME` log line.
- **Tests:** `build/dump/tests/test_ctrl_frame_dump.py` has 4 new tests, two of them deliberate regressions: a slot 100 ms off its target must refuse, and a check mutated blind must refuse. Together with `test_forecast_dump.py` that is 27/27 PASS (MEASURED 2026-12-02 ~19:48Z; tanitad venv pytest; run under cgate 8000; CPU).
- **Navtest evidence that the bound holds:** NAVTEST_SWEEP.json has max |dt| 23.5 ms over 12,134 READY tokens, and swap caught on all of them.
