# BUILD NOTE AXC1D (tree_d1), 2026-12-06. Card PREREG_V8F_PROOF_ADD178.md sha256 90cca596406e920bda44e33afcf41927caed2d72d2e1c11ef387690c37501e84 verified before start; not edited. Nothing trained, committed or pushed; no GPU step.

## Tree
`anticopy/b2/tree_d1` = file-by-file copy of `tree_c1` (3,428 files, every file sha256 source vs copy, 0 mismatch, 0 extra: `tree_d1/COPY_VERIFY_D1.json`, `copy_verify_d1.log`; `COPY_VERIFY_C1.json` is not copied), then patched in exactly the two files of card section 2 by `d1/patch_d1.py` (each old string asserted to occur once). tree_b2, tree_c1, launch_gate.py, pinned files and E:/Projects/TanitAD/stack are untouched. The manifest `tree_d1_MANIFEST.sha256` differs from `tree_c1_MANIFEST.sha256` on exactly two lines.

## Patch
`anticopy/b2/tree_d1.diff` (unified diff tree_c1 -> tree_d1, 265 lines, 101 added / 5 changed lines), sha256 **3b9a78fb2245a2728434497634a262a4d734849300070165222f99b453b26380**.

| file | tree_c1 sha256 | tree_d1 sha256 |
|---|---|---|
| `stack/tanitad/models/v8f_mini.py` | 64c76f0d18bfc522638849af51f096c09468075b602e41cabdb352324f297cdb | **4dd86355a50be2e2e531c3d67bbd86bf5db3f5b1de47417d82ef6ec3a0089ca0** |
| `stack/scripts/v8f_mini_train.py` | e9adbb4e9a2fd6d097d80a9ec84a43b2fdb776c8cfbde02db228842f19cf1997 | **e702a0770f56a35f48acbb47fb0936ad9d850f0ac24225e091e3c2f7ff6eff5e** |

What the patch does (card section 2):
* `v8f_mini.py`: cfg field `wm_aux_depth_bal: int = 0` (validation: 0 or 1; 1 refused with `wm_aux` off); `WM_AUX_CFG_FIELDS` gains `"wm_aux_depth_bal"` (the i1 export strips it, tested); module function `wm_aux_depth_mean(v, m)` (the per-depth mean over valid entries, then the mean over the depths that have an entry; all-masked 0.0); `WMAux.aux_depth_bal`; `_aux_state_loss(..., depth_bal=None)`: the encoded call passes None and keeps its reduction; the imagined-state call passes `bool(self.aux_depth_bal)` and reduces with `wm_aux_depth_mean` when 1 and with the very lambda of every earlier arm when 0 (so flag 0 is bit for bit the old build); `built_aux` wraps the imagined-state call's reduction log for the span of its probe and returns `imag_reduction` per level (`"bal"` or `"flat"`, the branch the BUILT loss took); `built_levers` carries `wm_aux_depth_bal` only when it is not 0.
* `v8f_mini_train.py`: flag `--wm-aux-depth-bal {0,1}` default 0; `make_config` line; `FLAG_CHECKS["wm_aux_depth_bal"] = "lever:wm_aux_depth_bal"`; `bad_wm_aux`: declared against `built_levers` AND against `imag_reduction` of the built loss (every level exactly `["bal"]` at 1, `["flat"]` at 0), flag 1 with `--wm-aux off` refused, flag 1 with every `rollout_k` 1 refused (one depth only); `wm_aux_depth_probe` (D1 a, b; D2) called by `wm_aux_probe` for depth-balanced arms only and raising on a miss; `levers["wm_aux_depth_bal_readback"]` (flag-1 launches only); the WM-only default-dest tuple gains `"wm_aux_depth_bal"`.
* Not changed: labels, masks, heads, targets, the context-1 re-roll, the encoded-state loss, `hjepa.py`.

## R1 trace (tree_d1, file:line)
`--wm-aux-depth-bal` `scripts/v8f_mini_train.py:361` -> `make_config` `:476` (`wm_aux_depth_bal=a.wm_aux_depth_bal`) -> `cfg.wm_aux_depth_bal` `models/v8f_mini.py:257` (validated `:301-304`) -> `WMAux.aux_depth_bal` `:779` -> `aux_terms` imagined-state call `:932` (`depth_bal=bool(self.aux_depth_bal)`) -> `_aux_state_loss` `:883`, `red = wm_aux_depth_mean if depth_bal else mean` `:902` -> `wm_aux_depth_mean` `:738` -> `imag_c` -> `aux_terms` returns `aux` -> `V8FMini.loss` `T["wmaux"]` `:1423` -> `total + cfg.w_wm_aux * T["wmaux"]` `:1437` -> `T["total"].backward()` `scripts/v8f_mini_train.py:4026` (the training loop). The flag defaults to 0 (the flat path); the AXC1D argv NAMES `--wm-aux-depth-bal 1`. Gate hops: `FLAG_CHECKS` `:152`, `bad_wm_aux` `:1707-1742`, `wm_aux_probe` -> `wm_aux_depth_probe` `:2536`, `:2588`, selfcheck `levers.wm_aux_depth_bal_readback` `:3831`.
The declared-vs-built record reads the reduction the BUILT loss used: `built_aux` logs the branch of every imagined-state call while `aux_terms` runs (`v8f_mini.py:981`, `imag_reduction`), and `bad_wm_aux` compares that log, not the config. A mutation that keeps the branch but changes the expression (m1) is caught by the D2 term difference.

## Tests (CPU, synthetic world, one thread), run whole
* `tests_d1/test_axc1d.py`: **16 passed** in 226 s (`work_d1/pytest_axc1d.log`); evidence `work_d1/EVIDENCE_AXC1D_TESTS.json`.
* `tests_d1/test_add177_on_d1.py` (the ADD177 section 4 tests re-run on this tree, copy of `tests_c1/test_axc1.py` with the tree switched): **15 passed** in 162 s (`work_d1/pytest_add177_on_d1.log`, evidence `work_d1/EVIDENCE_ADD177_SEC4_ON_D1.json`).
* D1 (a) reduction level, integer losses, equal counts: balanced minus flat exactly 0.0; with unequal counts it reads non-zero (control that the probe can read non-zero). Model level (head weights zero, labels on the last frame only, equal counts at every depth): 0.0 (`D1a_model_level_equal_counts`). The selfcheck probe carries the integer form (`d1a_equal_depth_integer_diff`).
* D1 (b) reach (1, 1, 1): balanced term minus flat term exactly 0.0 (selfcheck probe on a copy, and the model-level test). (c) W = 0 and the all-masked batch: head and predictor gradient differences exactly 0.0 with the balanced reduction on (clean selfcheck).
* D2 (synthetic probe batch): term balanced 0.75840 vs flat 0.75914 (difference -7.4e-4); the deepest depth's share of the level-1 head gradient 0.1115 (flat) -> 0.1291 (balanced); per-depth weights of the BUILT term: flat 0.0566 (depth 1) down to 0.0414 (depth 10), balanced 0.0500 at every depth. Mask rule: 15, 14, ..., 6 valid anchors at depths 1 to 10 (105 total): depth-10 weight 6/105 = 0.0571 flat against 0.1 balanced. Hand computation (entry by entry, both reductions, ctx 0 and 1, reaches (1,1,1), (3,2,1), (10,7,3)): equals the built term (12 comparisons).
* D3 (in-memory mutation of tree_d1's source by `tests_d1/mut_run_d1.py`, files on disk untouched), each RED (rc 1, no SELFCHECK PASS): m1 the reduction expression back to the flat mean -> "wm_aux depth probe D2: on the real probe batch the balanced term equals the flat term exactly"; m2 `make_config` applies 0 -> "lever wm_aux_depth_bal: declared 1 but built 0" and "reduction ... was ['flat']"; m3 `.detach()` on the balanced term -> "the predictor of a level receives no gradient ... [0.0, 0.0, 0.0]; EXACTLY 0.0 = the imagined state is detached".
* R2 (selfcheck predictor gradient difference per level, ctx 1 and depth 1): [3.86, 2.99, 4.13] > 0 at every level; model level through the balanced reduction > 0 at every level. Ctx readback: auxiliary contexts [[1],[1],[1]], level loss [[3],[3],[3]]. Weight 0.04999767 against 0.05 declared.
* p1'' (synthetic form): AXC1-form argv (`--wm-aux-ctx 1`), 20 CPU steps on tree_c1 (flag absent), tree_d1 (flag absent) and tree_d1 (`--wm-aux-depth-bal 0`): 282 tensors bit-identical, same key set, selfcheck records equal except the argv hash and paths, no `depth_probe` / `wm_aux_depth_bal` keys at flag 0. Deliberate regression (tree_d1, flag 1, same 20 steps): 252 of 282 tensors differ. Real-data p1'': `pod_selfcheck_axc1d/P2PRIME_REALDATA.json`.
* i1: the export strips `wm_aux_depth_bal` (and `wm_aux_ctx`); the pinned class loads the stripped checkpoint and refuses the unstripped one.
* Refusals: flag 1 with `--wm-aux off`; flag 1 with every `rollout_k` 1; flag 2 (argparse); cfg validation.

## Files
| file | sha256 |
|---|---|
| tests_d1/test_axc1d.py | d1014506dee02e9a1fca9e4f7a7832bd6faf3721dbd935735fb0e48942c03b0c |
| tests_d1/test_add177_on_d1.py | be616c2c5b482e7c6769540284bcaefaf198c8904977e1d3d42a23ba02bd1c7b |
| tests_d1/mut_run_d1.py | d2f4f1ac8a08a5c6941a673373a6096c2279c9e9d870227425a2b1c20b9feb52 |
| d1/patch_d1.py | 44e20e907e0b4b257d833b6e344779af9b40c1f9616f8ca81369a7c730677b61 |
| next_arms/axc1d_chain.py (dev = pod) | f0152ec24a005d362280497ccc8485dcee49ebeb63babc0bfa168f70a90ee694 |
| next_arms/watch_axc1d.sh | ebfea25ddc75bdc459bb4e0147bdd53618a62d7b323d771de0d8ceeef588f345 |
| pod/p2prime_real.py (dev = pod) | 2c232c45c3a76b68e0e683abcfa0cb794f15bad3978a462017cb7e626f0cb6e1 |
