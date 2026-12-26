# a196: `v8f_t1_eval_ovr.py`, two inference-only overrides (diagnostic copy)

The copy is `v8f_t1_eval_ovr.py`, sha256 `3131b0966c81b932fcb1fc93aee09a54a9f47ecca877b1d519c6e5746d409812`. It is built by `mk_ovr.py`, which asserts the original's sha `61e140ed…` and applies 11 counted replacements: the 6 from `a195/mk_cap.py` verbatim (REPO from `$TREE`, `--limit causal_cap2`), plus 5 for a196. Line references are `m.py` = `stack/tanitad/models/v8f_mini.py` at 3e264bbf. **CONFIRMED-IN-SOURCE** unless marked otherwise.

## Hook points
The hooks are instance attributes on the loaded model. They are installed only if an option is on (`OVR is None` otherwise), so no model source is edited.
* `forward_infer` (m.py:951) is wrapped. It holds the batch for the duration of the call.
* `_code_pred` (m.py:782, its single call at m.py:927) builds T's code. With `--t-speed-override` set, the 5 speed cells are overwritten at this point. This happens **before** the cut zeroing at m.py:942-945.
* `run_o` (m.py:860, called at m.py:946) is wrapped. With `--o-speed-feat-clamp` set, `self._ego` is swapped for its clamped form, but only for the duration of this call.
  * `_ego` is reached there only at m.py:864 (O's ego token).
  * The P10 prior call (m.py:882) reads `b["p10f"]` directly, so it stays unclamped.
  * S and T (m.py:837, 848) run before `run_o`, so they also stay unclamped.
* Evaluator side: `rollout` stages the collated batch (`OVR.stage(full)`) so the gt mode can read `lab_t`. The header gains an `"ovr"` block only when an option is on.

## Speed cells
Code indices **[46, 56, 57, 58, 59]** = `lon_v_target_ms, v_a_ms, v_end_ms, v_lo_ms, v_hi_ms` (= `CODE_KINDS["speed"]`, m.py:75, asserted at install). The values are in standardised units, `(v − cons_mu)/cons_sd`.
* **`v0`:** all 5 cells = the measured speed at NOW, `p10f[:, -1, 0]`. This is the same value as TickRecorder's `v0`.
* **`gt` (ORACLE, diagnostic only):** the logged v9 label of **T's tick frame** (`lab_t`, row `j − a_t`). It uses `_code_gt`'s convention (m.py:793): a NaN cell reads 0 (= cons_mu), and a row without a label keeps T's own cells.
  * Label knots (`build_v9_labels.py:897-901`): `v_a` = speed at +2 s, `v_end` = +8 s, `v_lo`/`v_hi` = min/max over [+2, +8] s, and `lon_v_target` depends on the class.
* Under `cut`, O reads `zeros_like(code)`, so the option cannot reach O. **MEASURED** below.

## Clamp coverage (`--o-speed-feat-clamp X`)
**Clamped:** O's ego token. f8 = `[v, a, k, v², v·a, v·k, v²k, a·k]` (fk.py:66-70) is rebuilt with `min(v, X)` on rows where `v > X`. `a`, `k` and `a·k` keep their input values.

**Not clamped:**
* the P10 prior and `base`, which are part of the plan floor;
* S's and T's ego tokens, whose speed reaches O through T's code under full — combine with option 1 to cover that;
* the limit class, a speed-derived input to O via `e_lim` — combine with `--limit causal_cap2` or `off`;
* the scene tokens. Vision implicitly carries speed (**HYPOTHESIS**) and cannot be clamped.

## Tests (`test_ovr.py`, `test_ovr.log`, CPU, rc 0)
**MEASURED.** Inputs were real: the eval cache `E:/Projects/TanitAD-artifacts/lorapod_eval` (141 clips, plus its `native_tracks.pt`), and the grid and `join_eval141.npz` exported from 3e264bbf.

Checkpoints (not the ADD194 ones, which are on box 2 only):
* full: `v8f-dagger/M2b_s0_dag` (sha256 d186fd0b…, `o_interface` full);
* cut: `v8f-flatdag/M2b_s0_flatdag` (sha256 629819f7…, `o_interface` cut).

Run settings: `--limit causal`, m = 10.
* **Equality via CLI (8 evenly spaced windows):** 104 arrays across 10 output files, **0 differ**; the header JSON is equal.
* **Equality in process (8 selected windows × 3 ticks, 4 of them at 36.3 m/s):** plan0, executed paths and all 23 tick fields are identical.
* **Reach, v0, full:** 3 calls, 24 rows, **120 differing cells = 5 × 24**, all in columns [46, 56, 57, 58, 59]. Non-speed cells differing: 0. O's cells equal standardised v0 exactly.
  * 24/24 tick plans move, by up to 43.46 m.
  * T's own `cons_pred` is untouched.
* **Reach, gt, full:** O's cells equal the expected oracle in 3/3 calls. 0 NaN cells and 0 unlabelled rows.
* **Reach, v0, cut:** plan0, executed paths and every tick field are bit-identical to options-off, and O's code is all zeros. The override did write into the offered code (1,440 differing cells) and the cut discarded it.
* **Clamp 19.4:** the 4/4 windows whose maximum speed over all ticks is ≤ 19.4 are bit-identical. The 4/4 windows at 36.3 m/s change. The tick-0 P10 prior is bit-identical for every window.
* **Mutation:**
  * Deleting the `# a196 OVR-WRITE` line makes REACH go RED (0 differing cells).
  * Deleting the `_ego` swap line makes clamp REACH go RED (0/4 fast windows change).

## Not verified
* Not run on the ADD194 checkpoints, and not on GPU. The GPU dtype/autocast path is unexercised.
* Bit-identity of slow rows inside a batch that holds clamped rows was measured only on this CPU, at batch size 8.
* 326 of 2,399 grid windows have a logged v0 above 19.4 m/s. The "p99 19.4" figure refers to training speeds, not this grid.
