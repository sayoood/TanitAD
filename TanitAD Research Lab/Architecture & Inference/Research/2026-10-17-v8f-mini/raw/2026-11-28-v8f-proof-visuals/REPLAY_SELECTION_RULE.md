# Replay selection rule (written 2026-11-28 BEFORE any per-window value of the dumps was read)

Tier T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged frames; the lead does not react). MEASURED (ours). Never driving performance.

Pair: row 211 (card ADD145), the reader form: baseline `H_RQ50K` (rule every 5 steps) against `H_RQ50KE1` (rule every step), model seed 0
(`rulefc/e1r/pull/H_RQ50K_s0`, `.../H_RQ50KE1_s0`), eval-141, 2,399 windows.

Definitions (HEADWAY_DEFS D3-D6, ADD25): lead window, scored steps, model gap g_m(k) = gap_l(k) + a_l(k) - a_m(k), unsafe step g < 2 m or time gap < 1 s, contact step g <= 0.
Per lead window: dmin = min over scored steps of g_m (rule arm E1) minus the same for the baseline.

Rule (fixed, no later change):
1. Candidates = lead windows where the logged driver has no unsafe step (U defined) AND the baseline has a contact step AND E1 has no unsafe step.
2. Rank by dmin, largest first; take the top 3 with distinct episodes (ties: smaller episode id, then smaller window start).
3. One counter-example: among all lead windows, the one with the most negative dmin (E1 closer than baseline), distinct episode from the three; shown so the cost is visible.
Total 4 replays. Nothing is chosen by looking at the pictures.

## Amendment 1 (2026-11-28, written after the first run showed ONLY the count "0 candidates" and the pair's reproduced U, C, F; no window was inspected)
Rule 1 as first written (logged driver safe AND baseline contact AND E1 no unsafe step) admitted 0 windows. Replacement for rule 1 only:
1'. Candidates = lead windows where the baseline has a contact step AND E1 has no contact step.
Rules 2 and 3 unchanged. The first-run reproduction of row 211 seed 0 (U 0.0765 -> 0.0587, C 0.0374 -> 0.0093, F 0.1885 -> 0.1994) is the tool's control: it equals the row's per-seed values.
