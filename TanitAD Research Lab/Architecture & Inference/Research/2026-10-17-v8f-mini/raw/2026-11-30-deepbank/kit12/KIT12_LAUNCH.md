# KIT12_LAUNCH: the B-s launch kit (CPU build, 2026-12-10)

Arms `BS_s0`, `BS_s1` = `T9_sK`'s argv of record with `--out` -> `runs/BS_sK/train` and SIX tokens appended: `--along-head on --w-along-sup W --along-sup-windows K` (defaults W `1.0`, K `swap`; option 2 of `next_recov/PI_CARD_BHD_AFTER.md` is K `all`). Port of `kit11/` (read only, untouched). Tree `tree_bs` = `tree_l2b` + the patched trainer + `test_v8f_along_sup.py`. Folder `F:/TanitAD-scratch/rollhist/deepbank/kit12/`. Nothing here trained, minted a real token, took the GPU lock, created `runs/BS_s*`, wrote `records/PI_GO_BS.json`, committed, pushed or staged. Brief note: the brief names the two shas the wrong way round; the bytes decide: trainer `53c953b9...`, new test `9be49cfa...` (`next_recov/bs/TREE_BS_DIFF.json`).

## What starts it (one command, after the go)
1. The MM alone writes, at the go: `next_recov/l2/PREREG_L2_BS.md` + `PREREG_L2_BS.sha256`, and `kit12/records/PI_GO_BS.json` = `{"record":"PI_GO_BS","arms":["BS_s0","BS_s1"],"steps":3000,"w_along_sup":1.0,"along_sup_windows":"swap","granted_by":"PI","granted_utc":"YYYY-MM-DDTHH:MM:SSZ","written_by":"MM","scope":"<one line>"}` (exactly these keys). No kit file writes it (test + mutant).
2. `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I F:/TanitAD-scratch/rollhist/deepbank/kit12/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/kit12/run_bs_chain.cmd`
   Log `C:/Users/Admin/deepbank/bs_chain.out`, rc `bs_chain.rc`, step logs `deepbank/bs_logs/`, markers `deepbank/done_bs/`, arm markers `runs/BS_sK/ARM_DONE`. Without a valid go record or prereg: `ZZ BS CHAIN REFUSED ZZ`, rc 3, nothing created. W and K come from the go record and are exported to every step (env `BS_W` / `BS_K`: the argv render, the checker pins, the tests, the smoke, the mint).

## The chain (`plan()`)
| step | does | CPU / GPU |
|---|---|---|
| `tree_identity` | `bs_tree.py`: tree_bs == tree_l2b blob by blob except the trainer and the new test; manifest `d5ed2cac...` (tree_l2b still `c81acc5a...`) | CPU |
| `argv_render`, `argv_verify` | `bs_argv.py render/verify --w W --k K` (first step that creates `runs/BS_s*`) | CPU |
| `test_bs_gate` | whole file | CPU |
| `t7_/t8_/t9_gate_on_bs_checker` | kit11's shimmed copies (`kit11/shim_tests`, junction `kit11/shim_tree/tree_recov`) against the BS checker | CPU |
| `l2b_gate_on_bs_checker`, `bhd_gate_on_bs_checker` | kit10's / kit11's gate tests against the BS checker | CPU |
| `bs_mutants` | `run_bs_mutants.py`: 101 mutants (checker, arm runner, records gate, chain, extra kit file), each must go RED | CPU |
| `records_gate` | `bs_records_gate.py --wait-s 43200`: `records/gsuite_bs.json`, `geval_bs.json`, `gckpt_bs.json` name the tree_bs manifest on disk; G-SUITE 0 regressions, its 11 new tests passing; prereg sha256 == `.sha256`; go record's W / K == the rendered argv of both arms | CPU |
| `smoke_BS_sK` | GPU, shared lock via `kit3/fastlock_run.py`: trainer `--selfcheck-only` on the BS argv on tree_bs (`bs_gpu_smoke.py` -> `bs_sc.py`), then the C5 label reach and the `along_sup_probe` (`bs_asup.py` -> `asup_bs.json`); PASS = rc 0 + head probe + C5 + asup + G-DVB of both new flags from `levers.along_sup` | GPU |
| `dry_BS_sK` | DRY mint, `C-BS-PINS` included | CPU |
| `mint_BS_sK` | real mint (needs `merged/merge_record.json`, 10 GiB commit) | CPU |
| `train_BS_sK` | `bs_arm_run.py` under the lock; run record: C3 (head moved, optimiser state on every `along_head.*`, strict load), the label share, summary `levers.along_sup` == argv, `along_sup` finite in the log with `along_sup_n` > 0 | GPU |
| `cleanup` | own temp (test basetemps on C:) by literal path, logged in `DELETIONS.log` | CPU |

## Decisions (stated)
* **Checker**: `patch_checker_bs.py` derives `dscale10k_check_bs.py` from kit11's BHD checker by 32 asserted replacements (the BS block = the renamed BHD block + the new pins). BHD / L2B / T9 kinds stay unchanged in the file (tests compare them with kit11's / kit10's / kit9's checkers).
* **`C-BS-PINS`** = C-BHD-PINS + `--w-along-sup` exactly [W] and `--along-sup-windows` exactly [K] (W, K from env, default 1.0 / swap), both flags NAMED (a default of 0.0 is how a wired lever does nothing) + G-DVB read from the BUILT run (`levers.along_sup` must equal the argv) + tree `tree_bs` with the four pinned files at full sha256 + the along_sup probe record, recomputed.
* **G-HYG**: params = BHD's (T9's six groups + ALONG 262,657, 7,477,152 trainable). MEASURED the loss adds none: the built model of the BS argv has 7,477,152 parameters (`records/geval_bs.json` n_params), and the stage class defines no parameter (test).
* **taniteval**: `tree_bs` lacked `taniteval/` and `TanitAD Research Lab/`, which the manifest function and the suites need; copied from tree_l2b with a file-by-file sha256 check (`records/taniteval_copy_check.json`: 1238 + 1 files identical). tree_l2b untouched.
* **Gate records redone on tree_bs** (the trainer changed): `bs_records.py` (G-EVAL strict load + cfg + grid, G-CKPT round trip + resume smoke with the new flags stripped as the DAgger flags are), `bs_suite.py` (G-SUITE: tree_bs run against tree_l2b's OWN kit10 junit result `deepbank/l2b_suite/new`, read in place).
* **Probe independence**: the label check recomputes `logged kin3[:,0] - bank.a['kin3'][record_idx,0]` from the bank's own arrays, never through `along_sup_labels` (test pins the source lines).
* UNVERIFIED until the GPU smoke: the probe on the REAL bank batch (n rows, mean, median |dv_tgt| are recorded there); whether bank `kin3[:,0]` equals the T1 read's own-state speed (MEASURED consistent with the record's own arc to 1.4e-14 m, `records/bank_kin3_arc_s0|s1.json`, 2.46M / 2.50M records; not a proof of equality with the read).

## Files
`bs_argv.py` (110-check selftest), `patch_checker_bs.py` -> `dscale10k_check_bs.py`, `bs_tree.py`, `bs_chk.py`, `bs_evidence.py` (commit string `TREE_BS@d5ed2cac+along_sup_BS`), `bs_sc.py`, `bs_asup.py`, `bs_gpu_smoke.py`, `bs_arm_run.py`, `bs_records.py`, `bs_suite.py`, `bs_records_gate.py`, `run_bs_chain.py/.cmd`, `launch_wmi.py`, `after_suite.py`, `bank_kin3_check.py`, tests `test_bs_gate.py`, `test_bs_asup_probe.py`, `test_bs_chain_dry.py`, `run_bs_mutants.py`, `dry_mint_plumbing_bs.py`. Records `records/TREE_OK_BS.json`, `geval_bs.json`, `gckpt_bs.json`, `eval.json`, `ckptproc.json`, `resume.json`, `gsuite_bs.json` (after the suite), `arms/argv_BS_s{0,1}.json` (trial render), `taniteval_copy_check.json`, `bank_kin3_arc_s{0,1}.json`.

## Tests (all CPU, CUDA_VISIBLE_DEVICES=-1; MEASURED 2026-12-10 unless PENDING; PENDING rows are produced by the detached `after_suite.py`, see HANDOFF_KIT12.md)
| test | result |
|---|---|
| `bs_argv.py selftest` | PASS, 110 checks |
| trainer's own `test_v8f_along_sup.py` on tree_bs (bs_suite `--only`) | 11 passed (`deepbank/bs_suite/new/tests__test_v8f_along_sup.py.log`) |
| `test_bs_asup_probe.py` (probe on the trainer's fixtures; 6 mutants + control) | 4 passed (`TEST_BS_ASUP_PROBE_RESULT.txt`) |
| `test_bs_chain_dry.py` | PASS, 46 checks true (`CHAIN_DRY_RESULT_BS.txt`); 17 chain mutants all RED, control green (`CHAIN_DRY_MUTANTS_BS.txt`) |
| G-EVAL, G-CKPT on tree_bs | pass; n_params 7,477,152; resume bit-identical (`records/geval_bs.json`, `gckpt_bs.json`) |
| `bs_tree.py` | OK: 2 files differ, manifest `d5ed2cac...` (`records/TREE_OK_BS.json`) |
| `run_bs_mutants.py --check-anchors` | all 101 anchors apply exactly once |
| G-SUITE (`bs_suite.py compare`) | PENDING (`GSUITE_COMPARE_BS.txt`, `records/gsuite_bs.json`) |
| `test_bs_gate.py` whole file, 101 mutants, dry mint green + mutants, kit7/8/9/10/11 gate tests on the BS checker | PENDING / see `TEST_BS_GATE_RESULT.txt`, `MUTANTS_RESULT_BS.txt`, `DRY_PLUMBING_BS_*.txt`, `SHIM_T*_ON_BS.txt`, `L2BGATE_ON_BS_CHECKER.txt`, `BHDGATE_ON_BS_CHECKER.txt` |

## What remains before the launch
1. The detached tail (`after_suite.py`) must finish and every PENDING row must read green; if a row is red, it is fixed first (HANDOFF_KIT12.md).
2. The PI's go; the MM writes the prereg + `.sha256` and `records/PI_GO_BS.json`.
3. Real smoke (G-LIVE, C5, along_sup_probe with the real bank), real mint (merge record), training. Free space: C: ~12 GB; each arm writes ~84 MB to C:.

## Status (MM, 2026-12-11; this section supplements the text above, which is kept as built)
* PREREG_L2_BS_AM1 (sha 22fa0c27, before data): G-SUITE read one regression (test_v8f_t2bank pinned the trainer's caller line
  verbatim); that test now pins the call by regex, so tree_bs differs from tree_l2b in THREE files and its manifest is
  `b9ea2046...` (bs_tree.py, bs_chk.py COMMIT, bs_records_gate.py EXPECT_PREFIX, dry_mint_plumbing_bs.py, test_bs_gate.py re-pinned).
* test_bs_gate.py: the bare `run_bs_chain.py` entry check started the REAL chain once the go record existed; it now runs the chain
  through a wrapper (missing go path, tmp DONE/LOGS, step() replaced). Six tests added for seven mutants the first full run left
  green (N10, N22, N27, A16, R01, R02, R04); the whole file has 51 tests; 101 of 101 mutants RED.
* bs_suite.py: basetemp moved to C: and the F: floor lowered (F: was held at ~6 GB by other sessions).
* Chain: RC 0 on 2026-12-11 07:02Z after four attempts (stale appended log; 7 mutant survivors; host MemoryError during BS_s0's
  data loading). Both arms trained 3,000 steps, ARM_DONE. Every PENDING row above is MEASURED green in the files named there.
