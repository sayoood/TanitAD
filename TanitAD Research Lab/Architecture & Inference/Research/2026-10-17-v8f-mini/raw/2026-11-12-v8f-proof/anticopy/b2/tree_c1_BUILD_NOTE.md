# BUILD NOTE AXC1 (tree_c1), 2026-12-06. Card PREREG_V8F_PROOF_ADD177.md sha256 3af6e663c52edebe0e0ab548b448a3722853723c16211f653b996682486ca865 verified before start; not edited. Nothing trained, committed or pushed; no GPU step.

## Tree
`anticopy/b2/tree_c1` = file-by-file copy of `tree_b2` (3,428 files, every file sha256 source vs copy, 0 mismatch, 0 extra: `tree_c1/COPY_VERIFY_C1.json`, `copy_verify_c1.log`), then patched in exactly the two files of card section 3. tree_b2, the pod's tree_b2, launch_gate.py, pinned files and E:/Projects/TanitAD/stack are untouched. The patch was applied by `c1/patch_c1.py` (each old string asserted to occur once).

## Patch
`anticopy/b2/tree_c1.diff` (unified diff tree_b2 -> tree_c1, 230 lines, 88 added / 3 changed lines), sha256 **813f12404a6283876ccaf701a8ba5003f8bb31cbceacdde5505223f229277a48**.

| file | tree_b2 sha256 | tree_c1 sha256 |
|---|---|---|
| `stack/tanitad/models/v8f_mini.py` | 0bcd7662f8d5e06421059ad453589a1c0c21e7e2ebe467c68db598b3c404510c | **64c76f0d18bfc522638849af51f096c09468075b602e41cabdb352324f297cdb** |
| `stack/scripts/v8f_mini_train.py` | 7f93bea73f1d943b3e7ead15e9c682f58bf7acb0c1898a940b963cc1b757aa28 | **e9adbb4e9a2fd6d097d80a9ec84a43b2fdb776c8cfbde02db228842f19cf1997** |

Full manifest (3,428 files) `tree_c1_MANIFEST.sha256`; pod manifest `tree_c1_POD_MANIFEST.sha256` (3,427 files): identical on every file; the one dev-only file is `COPY_VERIFY.json` (tree_b2's own provenance record, absent from the pod's tree_b2, never read by code).

Size: about 91 changed lines in the two files (the card estimated about 50; the extra is the c1/c2 probe function, about 40 lines, and the context log in `built_aux`). With `--wm-aux-ctx` at 0 (the default) every earlier arm builds bit for bit (p1', below).

What the patch does (card section 3):
* `v8f_mini.py`: cfg field `wm_aux_ctx: int = 0` after `w_wm_aux`; validation (0 or 1; 1 refused with `wm_aux` off); `WM_AUX_CFG_FIELDS` gains `"wm_aux_ctx"` (the i1 export strips it); `WMAux.aux_ctx`; the branch in `aux_terms`: with ctx 1 every level's imagined states come from `st.rollout_loss(lv, z, plan, k, stride, False, context=1)["pred"]` (a k = 1 level is the same run in both forms, with k 1 and stride 1 as before), the level loss keeps its own context-3 run (`hjepa.py` not edited); `built_aux` wraps `stack.rollout` for the span of its probe and returns `loss_ctx` and `aux_ctx` (per level, the `context` argument of every `rollout` call made by the level loss and by the auxiliary); `built_levers` carries `wm_aux_ctx` only when it is not 0.
* `v8f_mini_train.py`: flag `--wm-aux-ctx {0,1}` default 0; `make_config` line; `FLAG_CHECKS["wm_aux_ctx"] = "lever:wm_aux_ctx"`; `bad_wm_aux`: declared against `built_levers` and against the contexts the BUILT loss's rollout calls received (ctx 1: the auxiliary's run at every level exactly `[1]`; ctx 0: no extra run at a level with k above 1; the level loss's own run at a level with k above 1 equals the predictor's context), a non-zero flag with `--wm-aux off` refused, ctx 1 with every `rollout_k` 1 refused; `wm_aux_ctx_probe` (R3 c1, c2) called by `wm_aux_probe` for ctx-1 arms only and raising on a miss; `levers["wm_aux_ctx_readback"]` (ctx-1 launches only); the WM-only default-dest tuple (`:864` of tree_b2, the tuple the card calls the init-compare ignore tuple) gains `"wm_aux_ctx"`.

## R1 trace (tree_c1, file:line)
`--wm-aux-ctx` `scripts/v8f_mini_train.py:356` -> `make_config` `:472` (`wm_aux_ctx=a.wm_aux_ctx`) -> `cfg.wm_aux_ctx` `models/v8f_mini.py:256` (validated `:298-301`) -> `WMAux.aux_ctx` `:764` -> the branch `if self.aux_ctx == 1` `:896`, the call `st.rollout_loss(..., context=1)["pred"]` `:898` -> `pred` / `z_imag` `:908` -> `_aux_state_loss` `:909` (def `:866`) -> `aux_terms` returns `aux` -> `V8FMini.loss` `T["wmaux"]` `:1397` -> `total + cfg.w_wm_aux * T["wmaux"]` `:1411` -> `T["total"].backward()` `scripts/v8f_mini_train.py:3952` (the training loop). Flag defaults to 0 (the off path); the AXC1 argv NAMES `--wm-aux-ctx 1`. Gate hops: `FLAG_CHECKS` `:150`, `bad_wm_aux` `:1699-1734`, `wm_aux_probe` -> `wm_aux_ctx_probe` `:2520`, `:2561`, selfcheck `levers.wm_aux_ctx_readback` `:3759-3761`.

## Tests (CPU, synthetic world, one thread): `tests_c1/test_axc1.py`, run WHOLE: **15 passed** in 198 s (`work_c1/pytest_axc1.log`; evidence `work_c1/EVIDENCE_AXC1_TESTS.json`)
* R2: ctx-1 selfcheck predictor gradient difference per level [3.61, 3.00, 4.05] (> 0, finite; synthetic); model level: the term's predictor gradient with the level loss's own run replaced by constants [61.2, 93.5, 62.0] > 0 and the term unchanged (ctx 1 does not read that run; ctx 0 does).
* R3: c1 term difference at reach (1, 1, 1) exactly 0.0; c2 first imagined step difference exactly [0.0, 0.0, 0.0], later steps [1.01, 0.93, 0.48] (> 0 at L1); c3 W = 0 and all-masked controls exactly 0.0; c4 readback aux contexts [[1],[1],[1]], level loss [[3],[3],[3]]; the hand computation of the term (step-by-step, history 1) equals the built term at reach (1,1,1), (3,2,1), (10,7,3).
* R4 (in-memory mutation of tree_c1's source by `tests_c1/mut_run_c1.py`, files on disk untouched), each REFUSED (rc != 0, ZZDVB-REFUSEDZZ): m1 `context=None` -> "auxiliary's free run at level 1 received context [3]"; m2 make_config applies 0 -> "declared 1 but built 0"; m3 `.detach()` -> "EXACTLY 0.0 = the imagined state is detached"; m4 branch deleted -> "received context []". Model-level readings: m1 aux ctx [[3],[3],[3]] and later-step difference 0.0; m3 predictor gradient exactly [0.0, 0.0, 0.0]; m4 aux ctx [[],[],[]] and later-step difference 0.0.
* p1' (synthetic form): tree_b2 (flag absent), tree_c1 (flag absent) and tree_c1 (`--wm-aux-ctx 0`), 20 CPU steps of the AXRK-shaped argv: 282 tensors bit-identical, same key set, selfcheck records equal (except argv hash and paths), no `ctx_probe` / `wm_aux_ctx` keys at ctx 0. Real-data half: the chain's `p1prime` step (below).
* i1: export strips `wm_aux_ctx`; the pinned class loads the stripped checkpoint and refuses the unstripped one.
* Refusals: ctx 1 with `--wm-aux off`; ctx 1 with every rollout_k 1; ctx 2 (argparse); cfg validation.

## Files
| file | sha256 |
|---|---|
| tests_c1/test_axc1.py | 5baf9cd7de48735d029f86b7318f67dc71e8a3dd707898a1039469527895367a |
| tests_c1/mut_run_c1.py | 5632e034e77b76bf1e402d28016babf60ce7435fb9085eedd9e0bb9ead9a2f99 |
| c1/patch_c1.py | 02c1d6dc9a6830cfe78c5529ce8b2dec062f5646396150cbba34ccd6b681cbae |
| next_arms/axc1_chain.py (dev = pod) | 159ea4600d7f147b51014212e13413c73e4063f71280dc3cc05f9d71792d4d1e |
| next_arms/watch_axc1.sh | 64dc6480002b978eeb92c99afa738a88af9c685b265b9dc53ecd8abf25e104c5 |
