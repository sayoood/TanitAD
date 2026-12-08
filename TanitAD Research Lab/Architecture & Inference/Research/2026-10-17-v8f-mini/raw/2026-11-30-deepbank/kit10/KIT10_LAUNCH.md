# KIT10_LAUNCH: the L2B (along-head) launch kit (CPU build, 2026-12-08)

Serves `next_recov/l2/PREREG_L2_B.md` + `PREREG_L2_B_AM1.md` (frozen). Arms `L2B_s0`, `L2B_s1` = `T6_sK`'s argv of record with EXACTLY two changes: `--out` -> `runs/L2B_sK/train`, and `--along-head on` appended at the end. Port of `kit9/` (untouched). Folder: `F:/TanitAD-scratch/rollhist/deepbank/kit10/`. Nothing here trained, minted a real token, took the GPU lock, launched a trainer, committed, pushed or staged; `C:/Users/Admin/lever3/runs/L2B_s*` do not exist; `PI_GO_L2B.json` was not written. kit7/8/9, tree_recov, tree_l2b, E:/Projects/TanitAD, launch_gate.py and every run folder were not edited.

## What starts it (one command, after the go)
1. The records `records/gsuite_l2b.json`, `geval_l2b.json`, `gckpt_l2b.json` must exist and pass (see "What remains"); the chain waits for them (<= 12 h) and refuses otherwise.
2. PI gives the GPU go. The **MM alone** writes `kit10/records/PI_GO_L2B.json` (no kit file writes it; a test pins that):
   `{"record":"PI_GO_L2B","arms":["L2B_s0","L2B_s1"],"steps":3000,"granted_by":"PI","granted_utc":"YYYY-MM-DDTHH:MM:SSZ","written_by":"MM","scope":"<one line>"}` (exactly these keys; arms in this order).
3. `python F:/TanitAD-scratch/rollhist/deepbank/kit10/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/kit10/run_l2b_chain.cmd`
   Log `C:/Users/Admin/deepbank/l2b_chain.out`, status `l2b_chain.rc`, step logs `deepbank/l2b_logs/`, done markers `deepbank/done_l2b/`, arm markers `C:/Users/Admin/lever3/runs/L2B_sK/ARM_DONE`.
   Without a valid go record: `ZZ L2B CHAIN REFUSED ZZ`, rc 3, nothing created or run. A relaunch skips finished steps; a stop prints `ZZ L2B CHAIN FAIL ZZ <step>`.

## The chain (`plan()`)
| step | does | CPU / GPU |
|---|---|---|
| `tree_identity` | `l2b_tree.py`: patch_l2b `--check` PASS; tree_l2b == tree_recov blob by blob except exactly the 3 patched files; manifest sha256 (`records/TREE_OK_L2B.json`). | CPU |
| `argv_render`, `argv_verify` | `l2b_argv.py`: writes `runs/L2B_sK/argv.json` from `runs/T6_sK/argv.json`; refuses any diff other than the `--out` value and the appended `--along-head on`. First step that creates `runs/L2B_s*`. | CPU |
| `test_l2b_gate` | whole file. | CPU |
| `t7_/t8_/t9_gate_on_l2b_checker` | kit7's, kit8's, kit9's gate tests against the L2B checker (env `T7_/T8_/T9_CHECKER_PATH`). | CPU |
| `l2b_mutants` | `run_l2b_mutants.py`: 30 mutants, each must go RED; `MUTANTS_RESULT_L2B.txt`. | CPU |
| `records_gate` | `l2b_records_gate.py --wait-s 43200`: G-SUITE / G-EVAL / G-CKPT records present, pass, naming tree_l2b's manifest ON DISK NOW, 0 regressions, regression arm red. | CPU |
| `smoke_L2B_sK` | GPU, shared lock via `kit3/fastlock_run.py`: trainer `--selfcheck-only` on the L2B argv, tree_l2b on PYTHONPATH (`l2b_gpu_smoke.py` -> `l2b_sc.py`). PASS needs rc 0 AND the checker's recomputation of levers + `along_head_probe` (PREREG C2). | GPU |
| `dry_L2B_sK` | DRY mint (`--no-merge-record`, `/dry_` gate dir): every required check but C-MERGE / C-MD5, incl. `C-L2B-PINS`. | CPU |
| `mint_L2B_sK` | real mint into `runs/L2B_sK/gate/gate_gatetok.json`; needs `merged/merge_record.json`, 10 GiB free commit. | CPU |
| `train_L2B_sK` | `l2b_arm_run.py` under the lock: refuses without token, trains 3,000 steps, then the run-record check (PREREG C3). ARM_DONE only if it passes. | GPU |
| `cleanup` | own pytest basetemps / mutant copies by literal path, logged in `DELETIONS.log`. | CPU |
Memory gates and retries as kit9 (smoke 8 GiB, mint 10, train 8; two readings 60 s apart; host MemoryError retries after 600 s, <= 6).

## Files
| file | job |
|---|---|
| `l2b_argv.py` | render / verify / selftest (58 checks incl. mutants per arm); `render --out-dir DIR` trial render (`records/arms/argv_L2B_sK.json`, MEASURED diff vs T6: token 7 `--out`, plus 2 appended tokens). |
| `patch_checker_l2b.py` -> `dscale10k_check_l2b.py` | derives the checker from kit9's T9 checker (read only) by 13 asserted exact replacements. Kind `L2B` rides the T6/L3 machinery; template check allows the single added flag; pair = T6_sK; required check `C-L2B-PINS`: `--along-head` exactly [on], dose [0.1], NO label/cache/mode/base/kin-tb flag, T6's bank by literal path + sha256 (and bank.json hashes to it, ticks [1,2,3]), tree named `tree_l2b` with the 3 patched files at FULL sha256 and the 2 untouched data files at T7_TREE_PINS prefixes, selfcheck: declared_vs_built PASS, levers.along_head on, along_zero_init true, along_head_probe pass / zero_init / identity_max_abs == 0.0 / bias_x_err <= 1e-4 / loss_grad_last_layer > 0 / control_y_head_grad == 0.0 / control_prior_grad == 0.0 (all recomputed from the numbers), default label only, no C5 record. |
| `l2b_chk.py`, `l2b_evidence.py` | mint / run wrappers and the evidence builder; commit string `TREE_L2B@c81acc5a+along_head_L2B`; G-EVAL/G-CKPT/G-SUITE FRESH from `kit10/records` (manifest must equal the disk tree). |
| `l2b_sc.py`, `l2b_gpu_smoke.py` | the smoke recorder (no C5). |
| `l2b_arm_run.py` | token-gated training + C3: summary `along_head == "on"`, done, 3000 steps; checkpoint `along_head.2.weight` non-zero and every `along_head.*` parameter has optimiser state (names rebuilt from the model on tree_l2b in the trainer's decay/no-decay order; count mismatch = FAIL). The T9 share rule is removed. |
| `l2b_suite.py`, `l2b_records.py`, `l2b_tree.py`, `l2b_records_gate.py`, `verify_copy.py` | G-SUITE (both trees + both temps on F:), G-EVAL / G-CKPT, tree identity, the gate, the base-copy check. |
| `run_l2b_chain.py/.cmd`, `launch_wmi.py` | the chain. |
| `test_l2b_gate.py`, `run_l2b_mutants.py`, `test_l2b_chain_dry.py`, `dry_mint_plumbing_l2b.py` | tests. |

## Tests (all CPU, CUDA_VISIBLE_DEVICES=-1; MEASURED 2026-12-08)
| test | result |
|---|---|
| `l2b_argv.py selftest` | PASS, 58 checks, 0 failed |
| `test_l2b_gate.py` (whole file) | 22 passed (`TEST_L2B_GATE_RESULT.txt`) |
| `run_l2b_mutants.py` | control green (22 passed); **30 of 30 RED** (`MUTANTS_RESULT_L2B.txt`) |
| kit7 / kit8 / kit9 gate tests against the L2B checker | 16 / 22 / 25 passed (`T7GATE_`, `T8GATE_`, `T9GATE_ON_L2B_CHECKER.txt`) |
| `dry_mint_plumbing_l2b.py green` | 22 required checks, only C-MD5 and C-MERGE fail (no merge record, by design), `C-L2B-PINS` true: PASS. G-EVAL/G-CKPT/G-SUITE are SYNTHETIC stand-ins in that scratch run (real ones below). |
| `dry_mint_plumbing_l2b.py mutants` | 9 mutants (T6 argv under the L2B name, head off, dose 0.5, label flag, tree_recov as root, probe identity bar bad, probe missing, lever off, C5 present): each mint refused: PASS |
| `test_l2b_chain_dry.py` | 29 checks all true; chain mutants all RED, control green (`CHAIN_DRY_RESULT_L2B.txt`) |
| `l2b_tree.py` | OK: 3 files differ, manifest `c81acc5a...` (tree_recov `27cfa68d...`) |
| G-EVAL: `l2b_records.py eval`, G-CKPT round trip: `ckptproc` | PASS, deliberate-regression arms all red (`records/eval.json`, `ckptproc.json`) |

## What remains (see HANDOFF_KIT10.md for the exact commands)
1. G-SUITE (running detached, `l2b_suite.out`), then `l2b_suite.py compare` -> `records/gsuite_l2b.json`.
2. G-CKPT resume half + `assemble` (running detached) -> `records/geval_l2b.json`, `gckpt_l2b.json`.
3. PI GPU go and the MM's go record; the real smoke (C2), real mint (needs merge record), training (C3 after).
4. G-HYG is MEASURED per arm: C-L2B-PINS (`l2b_hyg_problems`) recomputes from the arm's own selfcheck `levers.params` == T6's six groups + ALONG 262,657 and `n_params_trainable` == 7,477,152; the inherited B_s0 hyg block is superseded (noted in the evidence). `reach` and `clock` stay INHERITED from UE stage A, because the head adds no loss term and no label (G-LIVE of the head is the selfcheck probe). Still UNVERIFIED until the real L2B selfcheck exists: the 262,657 is analytic (module count agrees).
5. Free space: C: ~2 GB; the arm writes about 84 MB per arm to C:.
