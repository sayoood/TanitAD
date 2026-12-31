# HANDOFF A180 (card ADD180 ACTCONS-L1 + U2), written 2026-12-08 by the coordinator

## State
* Card `PREREG_V8F_PROOF_ADD180.md` FROZEN, sha256 c22b96c2a67f6b3dc3c84963eefb728c20e0a5adbf83018bf4d405e7b0a38716 (freeze180.py). Arms L1F_s0 (level-1 form, `-NOREG`) and U2_s0 (encoder-response-direction probe, level 2). Budget 2,580 GPU-s (ADD157 line leftover).
* Row 263 (own-probe reading) in `GAC_ROWS_191.md`; hold 191 staged as `C:/Users/Admin/qland/work/{ent191,mk_hold191,scan191}.py`; msg191.txt NOT yet written (needs the G-SUITE line). Also banks ADD157's never-landed build (actcons_rh/ patch, module, tests).
* Shipped to the pod by `next_arms/ship180.sh`: ZZ SHIP180 OK (14 files sha-equal; tree_a180 = copy of tree_a157 + 3 delta files verified; a180/code/expected_tree.json 871 files; chain `--selftest` import ok).
* Suite (G-SUITE): the first suite on tree_a180 crashed rc 139 at test 1897 (dev box under load from another session's pinned suite). Failures before the crash vs ADD157's pre-existing list (`anticopy/ADD157_pre_existing.txt`): 8 not pre-existing (lead_head 7, mrate_train 1); both files re-run alone on tree_a180 PASS (45/45, 13/13) => load-flaky, not patch-caused. The tail (23 files from test_v8f_oacc.py) runs as background task via `actcons180/checks/suite_tail180.sh`, log `actcons180/checks/suite_tail180.log` (ends ZZTAIL180-DONE; "ALONE rc" lines for each non-pre-existing failure).

## Next steps
1. On ZZTAIL180-DONE: every non-pre-existing failure must be `ALONE rc 0`; else diagnose (patch-caused = launch blocker).
2. Write msg191.txt (row 263 + card ADD180 + G-SUITE line + ADD157 build banked), run scan191.py (0 hits), mk_hold191.py, `bash C:/Users/Admin/qland/land_hold.sh hold_v8proof_191`, verify ZZHOLD-LANDED-OKZZ + ls-remote. Card lands BEFORE the launch.
3. Launch on the pod: `cd /workspace/v8proof && (nohup setsid ./venv/bin/python -P /workspace/v8proof/a180/code/a180_chain.py >> /workspace/v8proof/a180/chain_stdout.log 2>&1 < /dev/null &)`; then `bash F:/TanitAD-scratch/v8proof/next_arms/watch_a180.sh` in the background (second watch `--skip-smoke`).
4. After the tail: delete `F:/TanitAD-scratch/v8proof/actcons180/tree_a180` (~450 MB), `actcons180/checks/suite_tmp` (3.2 GB), `actcons180/checks/rerun_tmp`, `actcons180/probe/states_l1_s0_every4.npz` (35 MB, re-creatable by l1_probe180.py) — log each.
5. On DONE: pull/bank (pattern pull_a179.sh, HF prefix `actcons_l1u2/<RUN>`), reads (pattern run_a179_reads.sh; seeds 9034 L1F, 9035 U2; L1F reads L1 k10 + reader_ceiling_a180.py --level 1), assemble against card section 5, rows 264+.

## Numbering
ADD180 frozen. Next free: ADD181 / row 264 / hold 192 (hold 191 = card ADD180 + row 263).

## 2026-12-08 launch
- Suite tail: 517 passed / 7 failed, all 7 pre-existing (suite_tail180.log); G-SUITE: 0 patch-caused.
- Hold 191 (card ADD180 + row 263 + ADD157 build) LANDED e562fdde, ls-remote verified.
- Chain launched on the pod (pid in run_a180/chain.pid); render equal to dry_add180. Watcher `watch_a180.sh` running (background). Next event: SMOKE_DONE -> re-arm with --skip-smoke; then DONE -> step 5.
- Suite copies (suite_tmp, rerun_tmp, tree_a180) and states_l1_s0_every4.npz being deleted, logged in actcons180/DELETIONS.log.
- Numbering next: ADD181 / row 264 / hold 192. ship180.sh, watch_a180.sh, HANDOFF_A180.md land with the result hold.
- SMOKE_DONE: pace 0.242 s/step, ~972 GPU-s/run, projection 2,463 of 2,580 GPU-s; watcher re-armed --skip-smoke.
- DONE 08:49Z: L1F 980 + U2 920 + smoke 260 = 2,160 GPU-s. pull_a180.sh running; reads stack being built by a Sonnet agent (handoff HANDOFF_A180_READS.md).
- 09:52 PULL_BANK_DONE (pull_a180b.log rc 0; the first pull raced a surviving orphan, pull_a180.log rc 1; all 16 local files re-verified vs pod sha by verify_a180_local.sh). Banked actcons_l1u2/{L1F_s0 ckpt 815cf986, U2_s0 ckpt 97ecbd56}.
- 08:57Z AM3 STOP block_0021: stage BadZipFile on chunk 861 (8 clips, 3 attempts). Probe (add176/probe_chunk861.py): camera/ego zips of 861 valid now (PK header, EOCD), same as 860 => transient HF read. STOP set aside as full/STOP_20261208T085750Z_chunk861_badzip.txt; driver relaunched 09:03Z (gate 5.88 h realised + 8.13 projected = 14.00 of 18.5 h); watch_full3.sh re-armed.
- ADD180 reads launched by the Sonnet agent (HANDOFF_A180_READS.md; 29 tests pass); watch_a180_reads.sh armed; on ALLDONE run_assemble_a180.sh. Agent leftovers not deleted (refused): C:/Users/Admin/pytest_a180_bt, pytest_a180.out, a180_dry_root, a180_peek.py, a180_patch1..5.py, a180_cmd.py.
