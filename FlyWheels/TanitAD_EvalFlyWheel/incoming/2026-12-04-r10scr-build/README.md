# R10-SCR build package (refcv10 L2b) — built, gate-ready on CPU, NOT trained, NOT landed
Base: mirror tip `3f3d161f773982fa0568d97c58c5a6794183c858` (`refs/heads/agent/arch-inf-20260803`). Nothing was committed, pushed or `git add`ed; nothing ran on Thor or a pod.

## What it is
R10-SCR = A1X-C's argv + ONE lever: five per-term PDM heads (NC, DAC, TTC, C, EP; 81,925 params @ hidden 256) on the emitting pass's per-candidate query (q NOT detached), pointwise BCE against lag-0 labels from the pinned NAVSIM v1.1 PDM scorer on the model's OWN 149-candidate fan, and an eval-mode pick = argmax over survivors of the navsim_v1 aggregate of the heads. Training `sel_score_v3` is bit-identical to A1X-C's (tested).

## Files (full copies at repo paths under `code/stack/`, diffs in `code/diffs/`)
| file | status | what |
|---|---|---|
| `tanitad/refs/refcv10_scorer.py` | NEW | heads, aggregate, BCE, selection override, `attach`, config stamp, G-DVB rows |
| `tanitad/refs/refcv10_labeller.py` | NEW | online labeller (REFe P6's, adapted: fan knots -> `knots_to_navsim` -> `score_plans`), identity sha, failure guard, MUTATE arms, synthetic control backend |
| `tanitad/refs/refcv10_label_worker.py` | NEW | subprocess worker for a NAVSIM-venv interpreter |
| `tanitad/refs/refcv10_resume.py` | NEW | the ONE exempt warm restart (A1's ckpt.pt has no heads): model / optimiser / EMA |
| `tanitad/refs/refc.py` | CHANGED (+8) | decoder hook emits `r10_term_logits`; the core's `r8_*` key whitelist now also passes `r10_*` |
| `tanitad/refs/refc_v3.py` | CHANGED (+3) | `selection_override` before `e9_rank` (eval only) |
| `scripts/refc_v3_train.py` | CHANGED | flags, `REFC_WEIGHT_GATES` row, `_pin_r10`, `_r10_setup`, attach before optimiser, exempt resume + EMA extend, loss term, config stamp |
| `scripts/launch_gate.py` | CHANGED | `LIVE_WEIGHT_RULES["w_r10_scorer"]`, profile `r10scr` (x4c + the lever; 2 open items) |
| `tanitad/eval/refcv7_loader.py` | CHANGED | builds the heads before the strict load (G-EVAL) |
| `tests/test_r10_scorer.py` (28), `tests/test_r10_gate.py` (14) | NEW | |
| `tests/test_declared_vs_built.py` | CHANGED | registry count pin 342 -> 351 |
| `ops/runs.d/nt-r10scr-s0.argv.json` | NEW | = `ARGV_r10scr_s0.json` |

## Reachability proof (hop table; each asserted in `tests/test_r10_scorer.py`)
1 argparse `refc_v3_train.py` `--online-pdm-scorer` / `--w-r10-scorer` (default off / 0.0) -> 2 `_pin_r10` (both directions) + `_r10s.attach(model, args)` before `build_optimizer` -> 3 `decoder.r10_scr` (`refcv10_scorer.py attach`) -> 4 forward `refc.py:3911-3916` `_r10_scr(self._r8_last_q, _r8x['phi'], x)` -> `out['r10_term_logits']` (`refc.py:4059`) **and `refc.py:5378`** (the core copies decoder keys by prefix: without `r10_` the logits were silently dropped; found by the test) -> 5 `scorer_loss` -> `loss = loss + w * l10` (`refc_v3_train.py` in `compute_losses_v3`) -> 6 backward: all 6 head tensors AND decoder tensors non-zero (q not detached) -> 7 eval pick `refc_v3.py:2760`.
Controls: labeller-OFF loss and every head/decoder gradient EXACTLY 0.0; deleted-emission mutation raises by name; stale fan refused by sha; lever off = no new state_dict key, identical outputs; lever on = identical TRAINING forward. **Not exercised on CPU:** the `compute_losses_v3` call itself and a full trainer step (the refcv8 rig's v7.0 tactical vocabulary refuses the CI corpus: `logs/smoke_cpu_r10.json`); that hop is pinned by source needles and is exercised by G-LIVE on Thor.

## Tests run (whole files, CPU, `CUDA_VISIBLE_DEVICES=-1`): all green
test_r10_scorer 28, test_r10_gate 14, test_declared_vs_built 40 (after the count pin), test_nt_x4c 9+1s, test_v6_effective_weights 40, test_refcv8_eval_determinism 13+1s, test_refcv8_warm_start 13, test_refcv8_trainer_pin 58, test_refcv8_init_from 5, test_refcv8_ema_guard 69, test_refcv8_launch_profile 24, test_refcv7_eval_loader 10, test_nt_decide 44, test_launch_gate_refcv8 59, test_launch_gate_pinned_split 57, test_launch_gate 144+3s. The full `stack/` suite was NOT run (only the files the change touches or pins); the pinned split / G-SUITE-PINNED must be re-run by the gate on the landing commit.

## Overhead and Thor estimate: see `PREREG_R10SCR.md` sec. 7 and `logs/smoke_cpu_r10.json`
Measured here: conversion 1.84 cpu-s/step, heads 0.02 s, pool round trip ~6 ms. INHERITED: PDM 1.17 cpu-s/token (pod). ESTIMATE ~11.7 s/step (8 workers) vs A1's 9.146, ~40.6 h; above the 9.8 s/step PI cost cap.
