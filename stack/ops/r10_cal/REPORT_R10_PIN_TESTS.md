# R10 pin tests: state-aware (tip 99073452f60f3242516ec8795175cf52c0f4faa1, agent/arch-inf-20260803)

Deliverable: 5 changed test files + 1 new helper under `C:/Users/Admin/r10fill/repo/stack/tests/` (staging area; the MM lands them). No (b) defects. launch_gate.py, argv, trainer untouched.

## Classification (24 failures at fill 2.71/0.613; all (a) state-pinned; none a gate/trainer/tool defect)
- test_r10_bev_gate.py (7): argv_is_a1xc_plus_lever, profile open-items/required_values, committed-argv-carries-placeholder, RED pending x2 (param), GREEN calibrated, trainer-cannot-parse-placeholder.
- test_r10_wps_gate.py (7): same family + x4c-not-moved (`open_items` drops out of the diff when R10W-PREREG and R10W-CALIBRATION are both closed: expected key list now state-aware; x4c itself is NOT moved).
- test_r10_bev_dose_ctl.py (6, all section G): `_arm_argv()` asserted PENDING and hardcoded stand-in 2.34 / 1.95,2.73 and literals in planted defects.
- test_r10bev_provider.py (2), test_r10wps_calibrate.py (2): `_minted()` was the committed file, asserted to hold PENDING.
- speedsub identity test: NOT pin-related, NOT reproduced (see below).

## What changed
- New `r10_pin_state.py`: r3, bev_bounds, planting helpers (`*_pending`), `*_cal` (pin if written else stand-in), `wrong_w` (1.5 x the real w).
- Pending-state assertions are now "pin None -> PENDING as before; pin set -> committed argv carries EXACTLY the pin, no PENDING, profile pins the values and drops the open item".
- RED arms stay meaningful in both states: the placeholder-refused-by-name tests monkeypatch the pin to None and plant PENDING into a COPY of the argv; new RED tests (both profiles) run against a written pin (real, or a stand-in set via monkeypatch) and refuse PENDING and a value derived as 1.5 x the pin. Each has a control that the pin's own value is clean.
- Dose-ctl G tests derive the dose, bounds and planted defects (hi/lo swap, 1.5w..5w, 10w) from the pin or stand-in.
- Provider tests: `_minted()` is the PENDING form (planted copy when filled); a new test checks the committed file matches the pin state and the provider rewrite works on both forms.
- New consistency tests (skip while the pin is open): bounds == round3(0.833 w), round3(1.167 w), w is 3 sf, committed argv == pin, profile accepts the argv, trainer pin accepts it.

## Results (5 R10 files, whole files, venv python, CUDA_VISIBLE_DEVICES=-1, basetemp on C:)
| state | result |
|---|---|
| unfilled | 138 passed, 2 skipped (the two written-pin consistency tests), 0 failed |
| filled 2.71 / 0.613 | 140 passed, 0 failed |
| filled 0.0473 / 7.9 (bounds 0.0394,0.0552) | 140 passed, 0 failed |
(The wps gate file was re-run whole after a last one-line fix, `list(...)` vs tuple: 25/25 in f1 and f2, 24 + 1 skip unfilled; the other four files passed in the full runs.)
Unfilled regression check, base vs changed: `test_launch_gate*.py` (29 files) + `test_declared_vs_built.py` + `test_v8f_t1_speedsub.py`: base 1030 passed 2 skipped; changed 1030 passed 2 skipped. 0 new failures.

## Speedsub verdict
`test_v8f_t1_speedsub.py::test_identity_is_bit_equal_to_the_unpatched_tool` passes on the unfilled export (inside the 1030) and on the filled 2.71/0.613 tree (whole file, 33 passed). Unrelated to the pins; the MM's failure is not reproduced in isolation (likely load/ordering nondeterminism in a bit-equality check in a 100+ file run). Not fixed. UNVERIFIED which condition caused it.

## Notes
- Export must use `git -c core.autocrlf=false archive`; a plain archive CRLF-converts the tau record and makes 9 unrelated tests fail on the sha check.
- The test files are CRLF (kept); the two provider files are LF.
