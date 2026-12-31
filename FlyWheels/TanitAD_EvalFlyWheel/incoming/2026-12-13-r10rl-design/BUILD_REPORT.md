# BUILD REPORT: R10-RL stage 0 (WP1 binding + probe, WP2 reader)

Tree: repo tip 8de223e7 + seven new files (`stack/` only). Nothing trained, nothing on Thor, nothing committed or pushed. CPU, tiny random refcv8-type build with the conditioning forced open. Evidence class of every statement here: MEASURED on the dev box, unless marked.

## Tests
| file | tests | result |
|---|---|---|
| `test_ddv2_refcv10.py` | 42 | all passed |
| `test_r10rl_probe.py` | 21 | all passed |
| `test_r10rl_probe_read.py` | 25 | all passed |
| existing `test_ddv2_rl.py`, `test_ddv2_refcv7.py` | 94 | 92 passed, 2 skipped (unchanged) |
Probe, hold script and reader import and the reader CLI test runs with scipy, sklearn and pytest blocked at import (`sys.modules[x] = None`): numpy and torch only.

## Controls that read as written (card sec. 8 / design sec. 10, stage 0 part)
Parity bit for bit at zero exploration over all candidates (A1X-type layout, base+allocated); one break per hop RED (drop phi, drop split, drop offset, base anchors only); log-probability against the closed form and a finite-difference gradient (on the formula and on a real decoder parameter); equal rewards + veto off = exactly 0.0, veto on != 0; bar above every reward = exactly 0.0; bar below every reward = no bar, bit for bit; middle bar admits some and not all; reachability: `main` calls `capture_sampler_inputs`, `parity_report`, `run_chain` (spied), and a copy of the probe source with the call deleted goes RED; reader: every stage 0 outcome row reachable from synthetic dumps, shuffled pool labels never pass, a planted true label is found, fit/read log overlap refused, hold logs excluded from the fit, missing input = NO VERDICT.

## States a forward clears (refc.py:4090-4093; read, and pinned by a test)
`_r8_phi`, `_r8_split_nb`, `_r10_goal`, `_r8_last_q` (all four set to None at the end of every forward). The first three are INPUTS of the decode: captured inside the sampler hook and restored per re-drive by `bind_state`; a re-drive outside it RAISES (H3). `_r8_last_q` is an OUTPUT of the decode: captured after the forward as `inputs.last_q` (the L1 feature). `_last_layer_conf`, `_last_layer_du`, `_rv6_layer_*` are rewritten by every decode and never cleared: not conditioning. No other `self._x = None` clear exists in `refc.py`.

## Mutations on the new code: 29 tried
27 RED (a test fails), 2 GREEN at first, both fixed by a new assertion (below).
RED: veto drops TTC; advantage divided by std; bar rule flipped; per-term rule flipped; log-prob without log 2pi; log-prob without log sigma; lateral sigma uses the longitudinal norm; last step not treated as last; step-0 offset reused at every step; PDMS C weight; rank-key gap sign; move profile linear not quadratic; veto never applied; log-prob mean detached (no gradient); bind keeps no split index; `_assert_bound` disabled; start noise re-drawn instead of captured; exploration z unused; probe: missing labels skipped; probe: hold logs not excluded; probe: metric-cache miss not refused; reader: P0 passes if any row ok; reader: bootstrap seed; reader: hold not excluded from the fit; reader: log-overlap assertion removed; hold draw by name order; reader: B 200 instead of 2000.
GREEN, then fixed:
1. **random candidates drawn from the whole fan** (could duplicate a top-16 candidate): the old test drew one seed and by luck had no collision. Fixed: 200 seeds, all disjoint from the top 16.
2. **probe: parity failure not fatal** (`ZZR10RL_PARITY_FAIL` raise deleted): no test fed the probe a failing parity. Fixed: new test runs `main` with `R10RL_BIND_MUTATE=drop_phi` and requires the exit and no part file.

## MM review (2026-12-13, MM 4a3d05; MEASURED, dev-box CPU)
The build agent lost its shell before its last two test additions could run. They were run afterwards. The MM then read the code and found six places where missing data would have gone unnoticed. All are fixed and tested:

| was | now |
|---|---|
| the reader could pass R1 without the human plan | no R1 verdict; a fail still stands, because the bar can only remove positives |
| without the RL-HOLD list, L1 was fitted on the held-out logs too | the reader gives no L1 verdict; the probe refuses pool mode (exit 12) |
| a partial sample, or two seeds with different tokens, was read | counts as a missing input (`--expect-sample`, default 2,089) |
| asked tokens absent from `--inputs` were dropped | refusal `ZZREFUSE_tokens_not_in_inputs` |
| a resume could mix two checkpoints, dose sets or modes in one folder | refusal `ZZREFUSE_resume_other_run` (exit 13) |
| two tests ended in `or True` and could not fail | real assertions |

The RL-HOLD list is also checked by count (`--expect-hold`, default 100) and against its sha256 file.

**Final counts:** 88 tests passed, 0 skipped, in the three new files. 15 further breaks, the agent's numbers 8 and 20 among them: all RED.

## Not shown
* P0 on the real A1X-C checkpoint; `BridgeSource` against the real bridge (mirror of `run_bridge8.py:154-239`, never executed); the `pdm` labeller (only the synthetic one ran); all Thor seconds.
* The human 4 s plan: no source. The pick stands in and the reader refuses R1's bar rule without it.
* Pool frames and pool metric-cache coverage (RUNBOOK sec. 3).
* The L1 methods are numpy implementations (ridge, boosted trees, small network); their agreement with sklearn-style baselines was tested on known functions only.

## Design points that turned out different
* The design's H4 (data and reward) is the probe's job, as written; nothing wrong found. The sampler's two-scalar offset makes the log-probability exact only at roll-out time (slot-mean of sample minus mean IS the offset); the grad pass re-derives it under current parameters, tested.
* The G = 4 samples of a candidate share the captured deployed start noise by design (context, not policy).
* L1 cannot run without a pool frame bank, which the confirmed inputs do not include.
