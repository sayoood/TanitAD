# R10-WPS (P1) HANDOFF (2026-12-06). State: BUILT, TESTED, NOT LANDED, NOT TRAINED

Base: mirror tip `b6bd0e4fd0c3` of `origin/agent/arch-inf-20260803`. Work tree (an export, edits in place, nothing staged/committed/pushed): `F:/p1wps_work/tree`. Design: `DESIGN.md` beside this file.

## Files (paths in `F:/p1wps_work/tree/`)
NEW
- `stack/tanitad/refs/refcv10_wps_labels.py`: store format (deterministic zip, md5), geometry, the numpy ORACLE `reference_point_labels`.
- `stack/tanitad/refs/refcv10_wps.py`: flags, pin_args, heads, tap, dataset join, torch labels, loss, stamp, G-DVB.
- `stack/tanitad/refs/refcv10_wps_resume.py`: the warm restart admitting `_perception.r10_wps.*`.
- `stack/scripts/build_r10_wps_labels.py`: the builder (logs + maps; no metric cache; built-in ego-path audit).
- `stack/scripts/r10_wps_mutations.py`: the 10 deliberate-regression arms.
- `stack/tests/test_r10_wps.py`: 40 tests (39 run, 1 skip: the cv2 rasteriser test, because the tanitad venv has no cv2; it is covered by the real-data build in the navsim venv).
- this folder: `DESIGN.md`, `HANDOFF.md`.
EDITED (CRLF preserved)
- `stack/tanitad/models/refc_bev_coupling.py`: sampler tap (`_wps_tap` None = tip behaviour).
- `stack/scripts/refc_v3_train.py`: 14 wiring edits + `REFC_WEIGHT_GATES["w_r10_wps"]`.
- `stack/scripts/launch_gate.py`: G-LIVE weight-table entry + `r10wps_live_reasons` + its wiring.
- `stack/tanitad/eval/refcv7_loader.py`: eval-loader twin (`tr._r10w.attach`).
- `stack/tests/test_declared_vs_built.py:323`, `stack/tests/test_r9_e1_bx_arms.py:150`: registry pin 361 -> 365.
No launch profile edited. Landing note: the MM's lander must land these under its usual hold; the new files are LF, the edited ones CRLF.

## Real-data artifacts (F:/p1wps_work/real, own scratch; re-creatable)
`wps_real.zip` (+`.build.json`, md5 `1d3e8d336b66ff9cf3c1ebcc5a1d2d21`, 25 navtest tokens, rebuilt twice: same md5), `token_table.json`. Built with the navsim-crun venv (dev box). Reader check: `read_real.py`; time-sensitivity of the audit: `audit_shift.py`.

## Cost to build the FULL navtrain store
- Needs: the navtrain OpenScene logs (Thor `/home/nvidia/r8ns/navtrain/navsim_logs/trainval`, 14 GB, 1,310 logs), the nuPlan maps (1.4 GB; also on this box under `navsim-crun/data/maps`) and the trainer's `token_table_nt.json` for the 99,824 train tokens (location not confirmed by me: ask). It does NOT need the metric cache (so the missing full cache is not a blocker for P1; the 2,089-token sample cache is only useful for a PDM parity read of the drivable mask).
- CPU: 0.21 CPU-s per token measured on 25 tokens incl. one log's map load (ESTIMATED 3-6 CPU-h for 99,824; map loads amortise over ~76 tokens per log). Output ~0.9 GB (9.0 KB per token measured; ESTIMATED).
- Where: NOT on this box as is (14 GB of logs do not fit: C: 4.6, E: 2.8, F: 5.8, G: 4.3 GB free; per-log streaming from Thor would work). On Thor it competes with the running training for CPU (PI call; `nice`, 1-2 workers, ~3-6 h). A pod CPU box is the clean option.

## Next steps (in order)
1. MM: land the build (hold under the lander's rules); the tests below are the gate.
2. Decide where the full store is built (above) and build it; run `ego_path_drivable_frac` / `ego_path_occupied_frac` from `<out>.build.json` (must read ~1.0 / ~0.0 as on the sample) before binding the md5.
3. Third dose-controller instance (DESIGN section 3, ~1 day) and a calibrated weight (R10-BEV S2.2 pattern); a smoke on the A1 checkpoint: read `grad_share`, `r10_wps_drv_auroc`, `r10_wps_inside_frac`.
4. Launch profile `r10wps` (the MM's: I did not touch profiles): required flags = the four, `--w-r10-wps` PENDING-CALIBRATION, `--bev-coupling`; the arm's argv must NAME all four flags.
5. PDM parity read of the drivable mask on the navtest metric cache (dev box has it) before the arm claims "DAC-aligned".

## Deleted (own temp)
`F:/p1wps_work/mut_tree_placeholder` (an accidental partial copy of the tree, a few hundred MB, re-creatable, deleted by literal path). `F:/p1wps_work/muttree` (164 MB mutation sandbox copy of `stack`) is deleted at the end if the run is complete (see the hand-back).
