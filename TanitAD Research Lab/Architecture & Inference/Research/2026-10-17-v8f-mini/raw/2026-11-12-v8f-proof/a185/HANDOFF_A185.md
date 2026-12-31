# HANDOFF A185 build (2026-12-11) -- zero pod GPU; nothing staged/committed/pushed; draft card, a184/, tree_a184, pinned files untouched

Root `F:/TanitAD-scratch/v8proof/a185/`. Deletions: `DELETIONS.log` (own pycache, scratch, ~1 MB).

## Chain (a185/code) -- sha first 12
a185_chain.py 66145179 (from a184_chain.py by make_a185.py b415a7c9, counted replacements, source pinned 5315f134); test_a185_chain.py ac62ea24; PROBES_ADD185.json 30c9775b (W 1.44987e-05 both arms, w_rule x3_of_add184, parent 4.8329e-06, factor 3, no placeholder); ship185.sh 9e96a693; expected_tree.json 09fee8ac (byte copy of ADD184's, 873 files); dry/ V2D_s0 argv 07f2250b, V2Db_s0 5e110c4e.
* Arms V2D_s0 (seed 0) then V2Db_s0 (seed 100), `/workspace/v8proof/run_a185`, TREE = ADD184's `a184/tree_a184` read-only, `BUDGET_S = 2600.0` (PLACEHOLDER comment; edit `BUDGET_S` in make_a185.py and re-run at freeze).
* W refusal: `w_problems` refuses anything but 3 x 4.8329e-06 rounded .6g (= 1.44987e-05), placeholder, unequal W, ADD184's own W, wrong rule/parent/factor. Card controls: V2Db vs V2D = `--seed`+run dir only; V2D vs ADD184 V2T_s0 argv (fixture) = `--w-act-cons`+run dir only (tested: token diff exactly those two).
* `--selftest`, `--dry DEST SRC_ARGV [V2T_ARGV]` work. Tests: **11 pass** (60+ broken selfcheck records, W refusals, argv-diff refusals, budget, render = dry).
* `PRESHIP=1 bash ship185.sh` RUN: **ZZ SHIP185 OK**, 8 files sha-equal, ADD184 tree_a184 = expected_tree.json (bad []), W problems 0, selftest ok, pod-side dry render equal to the shipped one (parsed JSON; files are CRLF on the dev box). Only /workspace/v8proof/a185 written.

## Reads (a185/reads, NOT installed) -- `make_reads_a185.py` (+ `assemble_edits_a185.py`) from a184/reads
card_a185.py 3f1eeb3f (hand-written: rows INVALID, STILL-SHORT, CARRY, FAIL-COST-REPL/-FLOOR, FAIL-LEVEL, LOW, OVER, UNREPLICATED; per-arm names; seed-100 baseline rule; required shifts), assemble_a185.py b25282ff, read_acfam_a185.py 03b7041e, driver deda1fd6, adam_sat185.py, wua_a185.py (imports wua_a184; registry asserts 9042/9043, checked importable).
Pairs V2D-C0R0, V2Db-C0R0b, floor beside, pseudo seeds 9042/9043. Beside: V2D-V2T, V2Db-V2Tb (ADD184 dumps), V2D-U2D10 (ADD182 dump) A4/A3/family; train-log sixths vs V2T_s0; A3 L2 k15; required shifts; mechanism constant 1.66717e-05 as the card writes it.
**Tests: whole folder 23 passed** (card 8, reads 3, assemble 12); 3 planted mutations (STILL-SHORT shift, par clause, LOW sign) go red. Installed copies in read2 show 1 known layout failure (`test_other_files...` opens files of other folders), as in ADD184.
Install (cp -n, after the chain finishes), from `a185/reads`: `next_arms/`: pull_a185.sh run_a185_reads.sh run_reads_a185.cmd watch_a185_reads.sh watch_a185.sh run_assemble_a185.sh adam_sat185.py; `anticopy/read2/`: ac_reads_driver_a185.py assemble_a185.py card_a185.py read_acfam_a185.py a185_cfg_export.py test_card_a185.py test_reads_a185.py test_assemble_a185.py; `anticopy/b2fam/`: box2_a185_queue.py mk_a185_sha.py drive_a185.sh a185_q.cmd run_drive_a185.cmd; `anticopy/b2/read/`: wua_a185.py.
Box-2 caches: not checked (box not touched); drive_a185.sh does the box-2 `--dry` check (2 runs, 0 ckpts missing) itself. run_assemble copies 3 extra dumps (~24 MB each) from the a184/a182 pull folders.

## Seed grep 2026-12-11
9042/9043 occur only in DRAFT_PREREG_V8F_PROOF_ADD185.md (control 9040 reads 3 in PREREG ADD184: grep works); also free in anticopy read dirs. Re-grep at freeze.

## Draft problems / decisions I made (overrule)
1. Draft says one counted replacement renders the chain; it needed make_a185.py (W machinery, fixtures, dry mode).
2. STILL-SHORT is read as: A4 L2 k5 slope(V2D_s0) - slope(V2T_s0) <= 0.10 (seed 0 only) OR last-sixth `act_cons_par` of V2D_s0 NOT below V2T_s0's (equal = not below, sixth = n//6 rows); row sits before CARRY/cost rows; an unread input with the other clause quiet gives PENDING. Draft Q3 threshold 0.10 kept.
3. Rows with no match read UNCLASSIFIED (V2D fails bar 4 only; bar 1 fails with s/c* >= 0.5 and lower bound <= 0). No WRONG-SIGN row: LOW covers any sign; arm suffix remains.
4. Section 2 predicts V2T_s0 last-sixth par 3.10 / perp 6.97: assembler checks them against the banked ADD184 log beside (2 %).
5. Prediction constant is the card's 1.66717e-05, not W x rho recomputed.
6. Draft section 4 cites `run_a184/GPU_LEDGER.json` (260/1000/900 s); BUDGET_S 2600 stays a placeholder until the PI grants it.

## Freeze / launch / read
1. Coordinator: set BUDGET_S (make_a185.py -> `python -I make_a185.py`; tests; re-run `PRESHIP=1 bash ship185.sh`), freeze card as `PREREG_V8F_PROOF_ADD185.md`, `bash ship185.sh <card>`, re-grep 9042/9043.
2. Remaining before launch (not done): G-SUITE / launch_gate token per arm as in ADD184 (selfcheck PASS binding is in the chain).
3. Launch on pod: `cd /workspace/v8proof/a185/code && setsid nohup nice -n 10 /workspace/v8proof/venv/bin/python -P a185_chain.py </dev/null >../chain.out 2>&1 &`; watch `run_a185/{STOP.txt,A185_CHAIN.DONE,SMOKE_DONE}`.
4. After A185_CHAIN.DONE: install copies (above); `bash next_arms/pull_a185.sh`; `bash next_arms/run_a185_reads.sh`; `bash next_arms/watch_a185_reads.sh`; then `bash next_arms/run_assemble_a185.sh` -> `C:/Users/Admin/v8proof_reads_a185/RESULT_A185.json`, `VERDICT_A185.md`.
