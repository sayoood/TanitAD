# KIT11_LAUNCH: the B-hd launch kit (CPU build, 2026-12-10)

Serves `next_recov/l2/PREREG_L2_BHD.md` (frozen, sha256 `7705a553...`, verified at build). Arms `BHD_s0`, `BHD_s1` = `T9_sK`'s argv of record with EXACTLY two changes: `--out` -> `runs/BHD_sK/train`, and `--along-head on` appended. Port of `kit10/` (untouched). Folder `F:/TanitAD-scratch/rollhist/deepbank/kit11/`. Nothing here trained, minted a real token, took the GPU lock, launched a trainer, committed, pushed or staged; `C:/Users/Admin/lever3/runs/BHD_s*` do not exist; `records/PI_GO_BHD.json` was not written. kit2..kit10, tree_l2b, tree_recov_f, read_tree_l2b, launch_gate.py and all run folders were not edited.

## What starts it (one command, after the go)
1. kit10's records `gsuite_l2b.json`, `geval_l2b.json`, `gckpt_l2b.json` are read IN PLACE (not copied). They exist, read pass and name manifest `c81acc5a...`, which equals the tree_l2b manifest on disk now (MEASURED, `records/TREE_OK_BHD.json`, test `test_records_gate_reads_kit10_in_place...`). If tree_l2b changes at all, `records_gate` refuses.
2. PI GPU go. The **MM alone** writes `kit11/records/PI_GO_BHD.json`: `{"record":"PI_GO_BHD","arms":["BHD_s0","BHD_s1"],"steps":3000,"granted_by":"PI","granted_utc":"YYYY-MM-DDTHH:MM:SSZ","written_by":"MM","scope":"<one line>"}` (exactly these keys). No kit file writes it (a test pins that).
3. `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I F:/TanitAD-scratch/rollhist/deepbank/kit11/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/kit11/run_bhd_chain.cmd`
   Log `C:/Users/Admin/deepbank/bhd_chain.out`, rc `bhd_chain.rc`, step logs `deepbank/bhd_logs/`, done markers `deepbank/done_bhd/`, arm markers `C:/Users/Admin/lever3/runs/BHD_sK/ARM_DONE`. Without a valid go record: `ZZ BHD CHAIN REFUSED ZZ`, rc 3, nothing created. A stop prints `ZZ BHD CHAIN FAIL ZZ <step>`; a relaunch skips finished steps.

## The chain (`plan()`)
| step | does | CPU / GPU |
|---|---|---|
| `tree_identity` | `bhd_tree.py`: kit10 `patch_l2b --check` PASS vs tree_recov_f; tree_l2b == tree_recov_f except exactly the 3 patched files; manifest `c81acc5a...` -> `records/TREE_OK_BHD.json` | CPU |
| `argv_render`, `argv_verify` | `bhd_argv.py`: writes `runs/BHD_sK/argv.json` (first step that creates `runs/BHD_s*`) | CPU |
| `test_bhd_gate` | whole file | CPU |
| `t7_/t8_/t9_/l2b_gate_on_bhd_checker` | kit7 / kit8 / kit9 / kit10 gate tests against the BHD checker (env `T7_/T8_/T9_/L2B_CHECKER_PATH`). SEE "Known problem" | CPU |
| `bhd_mutants` | `run_bhd_mutants.py`: 53 mutants, each must go RED | CPU |
| `records_gate` | `bhd_records_gate.py --wait-s 43200` | CPU |
| `smoke_BHD_sK` | GPU, shared lock via `kit3/fastlock_run.py`: trainer `--selfcheck-only` on the BHD argv, tree_l2b (`bhd_gpu_smoke.py` -> `bhd_sc.py`); PASS = rc 0 + `along_head_probe` + T9 label build + per-tick label reach (C5) | GPU |
| `dry_BHD_sK` | DRY mint, `C-BHD-PINS` included | CPU |
| `mint_BHD_sK` | real mint (needs `merged/merge_record.json`, 10 GiB commit) | CPU |
| `train_BHD_sK` | `bhd_arm_run.py` under the lock; PREREG C3 (+ label share) after training | GPU |
| `cleanup` | own temp by literal path, logged in `DELETIONS.log` | CPU |
Memory gates and retries as kit10.

## Decisions (stated, per brief)
* **Checker template = kit10's L2B checker** (not the T9 one): it already is the T9 checker + the L2B kind, so BHD needs 16 asserted replacements (`patch_checker_bhd.py`) against 13 + the BHD ones from the T9 checker. L2B's selfcheck function gained two optional parameters (`allow_label`, `hyg`), defaults unchanged (a test pins L2B behaviour identical to kit10's checker).
* **C5 / T9-share rules KEPT** (kit10 removed them because T6 has no label). PREREG_L2_BHD has no C5 line of its own, but its arm carries T9's label at dose 0.5 and the standing rule is that a built mechanism must be proven reachable from its caller. So: per-tick label-reach record `c5_bhd.json` (schema `bhd-c5-v1`, recorded by `bhd_sc.py` in the smoke, recomputed and sha-bound in `C-BHD-PINS`), and post-training `dagger_label_replaced/dagger_rows >= 0.30` in `bhd_arm_run.py` (T9 measured 74,878/191,664 = 0.39 on s0). If the MM prefers to drop them, it is one clause each.
* **G-HYG MEASURED**: params = T9's six groups + `ALONG 262,657`, `n_params_trainable` 7,477,152 (= T9's 7,214,495 + 262,657). T9's groups are read from T9's own selfcheck records (`runs/T9_s0|s1/selfcheck/selfcheck.json`, also `kit9/records/arms/*`), pinned by a test; the head count 262,657 is analytic until the real smoke exists (UNVERIFIED).
* **C3 adds the strict load** the kit10 runner lacked: `load_state_dict(strict=True)` into the model rebuilt on `read_tree_l2b` (same `v8f_mini.py` sha as tree_l2b, test-pinned; tested for real on L2B_s0's trained checkpoint).
* kit10's G-SUITE/G-EVAL/G-CKPT were produced against tree_recov_f vs tree_l2b, so tree_recov (deleted) is not needed.

## Files
`bhd_argv.py` (72 selftest checks), `patch_checker_bhd.py` -> `dscale10k_check_bhd.py` (kind BHD, pair T9_sK, required `C-BHD-PINS`), `bhd_tree.py`, `bhd_chk.py`, `bhd_evidence.py` (commit string `TREE_L2B@c81acc5a+along_head_BHD`), `bhd_sc.py`, `bhd_gpu_smoke.py`, `bhd_arm_run.py`, `bhd_records_gate.py`, `run_bhd_chain.py/.cmd`, `launch_wmi.py`, tests `test_bhd_gate.py`, `run_bhd_mutants.py`, `dry_mint_plumbing_bhd.py`, `test_bhd_chain_dry.py`, `shim_gate_tests.py`. Records `records/TREE_OK_BHD.json`, `records/arms/argv_BHD_s{0,1}.json` (trial render: diff vs T9 = token 7 `--out` + 2 appended tokens).

## Tests (all CPU, CUDA_VISIBLE_DEVICES=-1; MEASURED 2026-12-10)
| test | result |
|---|---|
| `bhd_argv.py selftest` | PASS, 72 checks |
| `test_bhd_gate.py` whole file | 28 passed (`TEST_BHD_GATE_RESULT.txt`) |
| `run_bhd_mutants.py` | control green; 53 of 53 RED (`MUTANTS_RESULT_BHD.txt`; one mutant needed a corrected definition, noted there) |
| kit10 gate test on the BHD checker | 22 passed (`L2BGATE_ON_BHD_CHECKER.txt`) |
| kit7 / kit8 / kit9 gate tests on the BHD checker | see "Known problem" and `SHIM_*` files |
| `dry_mint_plumbing_bhd.py green` | 22 required checks, only C-MD5 and C-MERGE fail (by design), `C-BHD-PINS` true, G-EVAL/G-CKPT/G-SUITE real and true (`DRY_PLUMBING_BHD_GREEN.txt`) |
| `dry_mint_plumbing_bhd.py mutants` | 14 mutants each refused: PASS (`DRY_PLUMBING_BHD_MUTANTS.txt`) |
| `test_bhd_chain_dry.py` | 36 checks true; chain mutants 11 RED, control green (`CHAIN_DRY_RESULT_BHD.txt`, `CHAIN_DRY_MUTANTS_BHD.txt`) |
| `bhd_tree.py` | OK: 3 files differ, manifest `c81acc5a...` (`records/TREE_OK_BHD.json`) |

## Known problem (needs the MM)
kit7/8/9's gate tests hard-code `C:/Users/Admin/deepbank/tree_recov` and `tree_db`, both deleted on 2026-12-08, so run as written they fail (`T7/T8/T9GATE_ON_BHD_CHECKER.txt`: errors that are `FileNotFoundError` on tree_recov, manifest/pin reads of a missing tree). The chain's `t7_/t8_/t9_gate_on_bhd_checker` steps would therefore stop the chain at step 4. kit11 ships a differential check on shimmed copies instead (`shim_gate_tests.py`, `SHIM_T*_CONTROL.txt` vs `SHIM_T*_ON_BHD.txt`). **Before the go, the MM chooses: (a) point those three chain steps at `kit11/shim_tests/` (a one-line change each, needs a tree_recov shim copy at `F:/TanitAD-scratch/kit11_tmp/shim/tree_recov`), or (b) drop them from the chain.** Not changed here because it alters the chain's step list.

## What remains
1. The decision above. 2. The PI GPU go and the MM's `PI_GO_BHD.json`. 3. Real smoke (C2/R7, C5), real mint (merge record), training (C3). 4. Free space: C: ~13 GB; each arm writes ~84 MB to C:.

## MM decision on the known problem (2026-12-10)
* The chain's `t7_/t8_/t9_gate_on_bhd_checker` steps now run `kit11/shim_tests/test_t{7,8,9}_gate.py` (kit7/8/9's tests with only
  paths changed: the kit folder made absolute, `TREE_DB` -> `deepbank/c_moved/tree_db`, `TREE_RECOV` ->
  `kit11/shim_tree/tree_recov`). `kit11/shim_tree/tree_recov` is an NTFS junction (0 bytes) over `deepbank/tree_recov_f`, the F: copy
  that was verified file by file (sha256) against the deleted C: tree on 2026-12-08 (`kit10/records/move_c_trees.json`); the checker's
  basename rule needs the name `tree_recov`. The original kit7/8/9 tests are untouched.
* Re-run after the change: `SHIM_T{7,8,9}_ON_BHD_JUNCTION.txt`; chain dry test `CHAIN_DRY_RESULT_BHD_JUNCTION.txt` PASS.
* `records/PI_GO_BHD.json` written by the MM (granted 2026-12-10T06:00:00Z).
