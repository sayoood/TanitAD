# TESTFIX_REPORT (2026-11-30)
Tip: refs/heads/agent/arch-inf-20260803 = 3b8b6aeb1d0e56f25afdd0e29ea05f83df5ea735. PK = TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan.
Run recipe as briefed (clean env, CUDA_VISIBLE_DEVICES=-1, per-test TMP, venv python). Export: PK/refe, PK/eval + only what imports needed (below). No stack/taniteval/tools needed by any of the five.

HEADLINE: nothing patched. All three edited-candidate test files AND eval/s1_read_v2.py are SHA-PINNED, so I report diffs only (proposed_diffs/). MM decides (pins must be re-issued if landed).

## Per test
1. test_carve_feed.py - class (a) stale vs code that legitimately moved (+ (c) fixture).
 First error: `AssertionError: the unmutated source FAILS its own checks: ['E_id_DEFAULT_vs_the_PRE_B8_trainer_every_logged_row_and_saved_tensor_identical_max_diff_EXACTLY_0.0']`.
 Cause (measured): preflight.jsonl of current trainer has 9 extra `preflight_mem` rows (aux_hb.MemGates, HB_MEMORY.md) that the pre-B8 "peeled" trainer never writes; sft rows, tensors (max diff 0.0) identical. test_aux_s1_wiring.py:289 already excludes these events; this test does not.
 Also needs fixture raw/2026-10-18-so-carve/so_carve_analysis.py (C_1 parity check).
 Fix: exclude preflight_mem/_fail events on the preflight comparison (proposed_diffs/test_carve_feed.diff). PINNED: p7_ship_list.json (refe/test_carve_feed.py sha), raw/2026-11-11-teacher-fidelity/n2,n4 *PINS*.json.
 Patched re-run (fresh copy + so_carve file): rc 0, `ZZTEST_PASS 18`.
2. test_rls1_chain.py - class (c) fixture only; passes UNMODIFIED. First error with minimal export: `AssertionError: ['PARTITION_DRIFT:manifest_sha256','REQUIRED_FILE_ABSENT:code/augment_routes.py','REQUIRED_FILE_ABSENT:SHIP_MANIFEST.json',...]`, then MODEL_REGISTRY.md not found, STOP_CONSEQUENCES_2026-10-11.md missing. Needs PK/code, PK/SHIP_MANIFEST.json, PK/splits, PK/raw/rl_pool, PK/raw/rl_fan/atol_calibration/round2, the 27 top-level PK files, and `Project Steering/MODEL_REGISTRY.md` above PK. With these: rc 0, `ZZTEST_PASS 522`. If the MM's run failed with the full PK, the likely missing piece is `Project Steering/MODEL_REGISTRY.md` (not in the briefed archive paths) - UNVERIFIED, I did not see the MM's log.
3. test_s1z_preflight.py - class (a), same cause as #1. `AssertionError: ('new', 'preflight.jsonl')`: tip run has 2 preflight rows, current 9 (7 extra preflight_mem). Fix: norm() drops preflight_mem/_fail rows (proposed_diffs/test_s1z_preflight.diff). PINNED: p7_ship_list.json, raw/.../a5_freeze/vdac_ship_list_a01be4a4.json, N2/N4 PINS. Patched re-run: rc 0, `ZZTEST_PASS`.
4. test_s1zsm_preflight.py - identical to #3 (`('off','preflight.jsonl')`). Same diff, same pins. Patched re-run: rc 0, `ZZTEST_PASS`.
5. test_vdac_stage0_forward.py - class (b) code bug (shadowing). First error: `REFUSED: .../eval/s1_read.py sha256 80a9f410... != the frozen s1_read.py 58aa3a77...`. eval/s1_read_v2.py find_v1() takes the first existing candidate; `eval/s1_read.py` (A7/A8-amended driver, blob 421ffc30, a different file) shadows the frozen reader at raw/2026-11-09-scorer1p6-prereg/vdac/s1a_read/s1_read.py (sha 58aa3a77 verified). Also needs PK/splits/h48_logs.txt.
 Workaround with NO edit: set S1_READ_V1 to the raw/ frozen file -> rc 0 (unittest OK, no ZZ tokens in this test).
 Proposed code fix: find_v1 skips candidates whose sha != V1_SHA256 (proposed_diffs/s1_read_v2.diff; sha asserted still). eval/s1_read_v2.py is pinned by raw/.../vdac/PREREG_VDAC_P6_A5.md, a5_read/READER_FREEZE_A5.md, s1_read_v2.json outputs - do NOT land without PI/MM ruling; the env var is the safe route (and consumers test_vdac_stage0.py etc. are affected the same way). Patched re-run in fresh copy, no env var: rc 0.
Caveat: patched copies were run only against my minimal export, not the full repo tree.

## Manifest
| artifact | where |
|---|---|
| this report, logs (log_*.txt = unpatched repro, patch_logs/*.txt = patched reruns), proposed_diffs/*.diff (4), run1.sh, runfresh.sh | repo-less: E:/Projects/TanitAD-artifacts/testfix/ (only copy) |
| patched/ | NOT created: all patch targets pinned |
| patched copies (fresh) | C:/Users/Admin/testfix_exp/fresh/PK/{refe,eval} (only copy; diffs are the durable form) |

## LEFT FOR PI CLEANUP (I did no deletes)
- E:/Projects/TanitAD-artifacts/testfix/exp (~4.2 GB on disk, first export; includes stack, taniteval, tools; empty tmp/ too)
- C:/Users/Admin/testfix_exp/ (~45 MB export + fresh/ copy + tmp/ + top.tar + toplist.txt + mkdiag.py; diag_*.py diagnostic copies were inside it, none in repo)
- /tmp/cf.txt (git-bash tmp, tiny)
- E:/Projects/TanitAD-artifacts/testfix/tmp (empty)
