# VDAC-TRK `confirm` stage: build report (2026-11-30)

Card `PREREG_VDAC_TRK.md` sha256 `099a429f...` (checked at `seams`; frozen, untouched, as are AMENDMENT_1 and AMENDMENT_2). CPU only. No GPU lock taken. Nothing in `F:/vdactrk_run` was written.

## What it is
`vdt_confirm.py` (stages `seams`, `selq`, `confirm`, `cmd`) wraps, and edits nothing in: `vdt_read.py` (B45), `vagt/confirm/vagt_confirm.py` (the solved twin, imported for `read_pass_rows`, `load_table_rows`, `families_report`, `selq_deltas`, `_load_p5c`), and the pinned `run_fam_chain_ds.sh` / `fam_ci` / `p5c_*` / `strategic_family.py` from a tip export (origin/agent/arch-inf-20260803 at `e9a5b9dc`, read-only `git archive`).

Outputs for `vdt_read.py confirm`:
- `harness_vt.csv` / `harness_vtr.csv`: NAVSIM column names (`token, score, no_at_fault_collisions, drivable_area_compliance, driving_direction_compliance, ego_progress, time_to_collision_within_bound, comfortable`), the harness' TRACKED scores of the arm's seam rows, exact `repr` floats.
- `families_for_vdt.json`: the format at `vdt_read.py:25`. Accepted by `vdt_read.check_families` (asserted in tests on synthetic and on real smoke output).
- `CONFIRM.json`: CTRL-T per arm (max_abs, worst token/metric, missing counts, regression control), the four families per arm with n and estimator, ignored-stale-PAUSED note, `seams_info`.

## Design decisions (each is a reading, flagged)
1. **Chain labels VT / VTr.** The seams are C1's own 64 proposals indexed by the picks (the VT rule picks inside C1's 64), so the seam poses equal `proposals[pick]` (checked), exactly as VAGT. `k_ship` in `vdt_picks.npz` must equal C1's pick in the proposals dump (refused otherwise: the rule's fallback would not be C1's pick). If HT-s1 had no margin (`VT_r` absent), the second chain arm is **VT-0** (label `VT0`), VT-r is reported ABSENT, and its `families_for_vdt.json` entry is `{}` (R fails then; the outcome never reaches the family rung).
2. **STRATEGIC in full, never PAUSED.** Computed through `strategic_family.py`; fam_ci's own strategic block (still the stale 2026-09-19 PAUSED text) is ignored and recorded in `CONFIRM.json` per arm (`fam_ci_strategic_block`, "STALE ... ignored"). No shared instrument edited.
3. **No partial result ever takes a final name.** A SMOKE / subset / incomplete run writes `harness_vt.PARTIAL.csv` and `families_for_vdt.PARTIAL.json`. Reason: `vdt_read.py confirm` reads a CSV that misses tokens as a FAILED CTRL-T (-> INVALID), not as pending, so a partial CSV must not be passable by mistake (AMENDMENT_1 item 3: absent = PENDING). CTRL-T here is PASS only over all 12,146 tokens x 7 metrics x 3 arms.
3b. The final-name `families_for_vdt.json` requires the full population and all four families present for VT (and VT-r, unless absent). A family that is not computed (e.g. selection quality NOT COMPUTED) is EMPTY in the JSON, so `check_families` lists it MISSING.
4. **Guard encoding.** Directional components: `{point, lo, hi}` of the paired delta with `worse_if` = `negative` (higher is better) or `positive` (lower is better), from `p5c_read.fam_direction`. Bias / ratio components, whose adverse verdict is the instrument's unpaired rule, are encoded as a 0/1 indicator with lo = hi = indicator, `worse_if: positive`, so the guard blocks exactly when the instrument says adverse. Undecidable (signed offset) components go to `_not_binding` (ignored by `check_families`, kept for the record), never into the guard.
5. **Selection quality is required and blocking** for TACTICAL (VT is a selector change; MM ruling 2026-11-29 as for VA), from C1's banked 64 harness columns (one per-proposal matrix, one pick vector per arm). Tactical goal-setting stays NOT COMPUTABLE, non-blocking, reported with reason.
6. The paired bootstrap inside `selq_deltas` is VAGT's `Boot` (a stated copy of the card's estimator: 10,000 draws, seed 20260927, log-cluster). It answers "another draw of logs" only.

## Tests
`tests/test_vdt_confirm.py`: **17 passed** (`logs/pytest_confirm.log`). 12 synthetic (CTRL-T PASS/PARTIAL/FAIL, tolerance boundary at 1e-6, missing metric cell, regression arm, stale rows; CSV round-trip through `vdt_read.ctrl_t_from_csv`; family polarity / indicator / not-binding / MISSING; every `build_seams` refusal; VT-0 fallback; seam poses == proposals at the pick; `cmd` order) and 5 on banked SMOKE=50 harness runs (below). Part B skips if `work/` or `tip/` is absent (tip is deleted, see the manifest: re-export with `cmd` step 0b to re-run them).

### Identity arm (VT = VT-r = C1's picks), real harness, SMOKE=50, labels VT / VTr
`work/identity` (`logs/chain_identity_smoke.log`, every step rc 0): CTRL-T harness == table at the picks, **max_abs 0.0 on all three arms**, 50 tokens each, status **PARTIAL** (a 50-token smoke is never PASS); regression control (table at pick+1) reads FAIL as required. **95 / 95 family deltas exactly 0.0 with CI [0, 0] for VT and for VT-r**, all four families present, STRATEGIC computed, selection-quality deltas all 0 [0, 0]. `check_families` on the output: `ok: True`, none missing, none worse. Smoke CSV read by `vdt_read.ctrl_t_from_csv` on its 50 tokens: pass, max_abs <= 1e-6; on all 12,146: `missing_tokens` 12,096, pass False (why it carries `.PARTIAL`).
Same assertions on the banked VAGT smoke (labels VA / VAr) prove the label parametrisation.

### Deliberate-regression arm (VT permuted on the 50 smoke tokens: pick -> (pick+7) % 64; VT-r = C1's picks)
`work/perm` (`logs/chain_perm_smoke.log`, rc 0): family deltas **move**: VT has only 3 of 96 exactly zero (VT-r: 95 / 95 still zero); selection-quality deltas non-zero; `check_families` flags 9 separated-worse VT components (target_speed_acc within 0.5 / 1.0, maneuver kappa, the four selection-quality quantities, S_GOAL.RIGHT endpoint / lateral). CTRL-T against the table at the permuted picks reads max_abs 0.0 (the harness was re-run on the permuted seam); the same check with the **stale harness rows of the identity run** reads **FAIL, VT max_abs > 0.5**, C1pick 0.0. Both outputs are SMOKE: none of it is a result (`evidence` says so).

## Not run, and why
- The full 12,146-token harness pass (hours) is not run here: there is no `vdt_picks.npz` yet (the chain is training s0; `F:/vdactrk_run/nt.npz` does not exist). Cost is UNVERIFIED; VAGT's smoke took ~4 min for 50 tokens x 3 arms.
- `vdt_read.py read` needs `--g0-json` and `--dump2`; this stage does not produce them (CTRL-DET / G0 read PENDING without them). I did not find their file names in the chain hand-offs, so `cmd` leaves them as placeholders.

## Post-chain sequence
`python vdt_confirm.py cmd` prints it (`logs/cmd_output.txt`): pre-flight on `F:/vdactrk_run/{markers/CHAIN.DONE, nt.npz, hc40_cal.json}` -> tip export -> `vdt_read.py read` -> `seams` -> harness chain (SMOKE=50, then full) -> `selq` -> `confirm` -> `vdt_read.py confirm --csv-vt --csv-vtr --families`.

## Assumptions / caveats
- `vdt_confirm` imports `vagt_confirm` and `vagt_check_run` from `E:/Projects/TanitAD-artifacts/vagt/` (not in git, per the VAGT hand-off): if those move, this stage moves with them.
- The tip is origin/agent/arch-inf-20260803 as of today (`e9a5b9dc`); the chain minted its tokens from `8f0f5b81`. The instruments used here (p5c, fam_ci, strategic_family) are the same files the VAGT confirm used; compare their blobs against `8f0f5b81` before quoting a result if a pin matters.
- The tip export is 1.6 GB on E:, not ~330 MB as the VAGT note says.
