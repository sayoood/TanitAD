# HANDOFF: the BSM read (next_recov/bsmr), built 2026-12-19, CPU only

State: BUILT, NOT RUN. No pytest, no port check, no mutant run (free commit was 2.8 to 4.5 GiB; the gate is 8.0). Nothing staged, committed or pushed. The read driver is NOT started.
Prereg: `next_recov/l2/PREREG_L2_BSM.md` sha256 8d24c57c... (equals its .sha256 file); implemented as written. Port of `next_recov/bs4r` (counted: `build/mk_bsmr.py`, then hand edits `build/edit_*.py`; `build/regen_test.py` rebuilds the test file).

Launch the read (one command, after the two BSM arms finish; the driver waits itself, poll 60 s, cap 72 h, for both `ARM_DONE` + `train/ckpt_last.pt` + `C:/Users/Admin/deepbank/bsm_chain.rc` = `RC 0`):
`C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I F:/TanitAD-scratch/rollhist/deepbank/kit10/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/run_bsm_read.cmd`
Launch the gated tests first (waits for free commit >= 8.0 GiB on 3 polls 120 s apart, cap 12 h): same launcher with `run_bsmr_tests.cmd`; records `tests.out`, `tests.state`, `run_bsmr_tests.rc`.

Test sequence (`run_bsmr_tests.py`, stops at the first failure): check_mutants_apply (125 mutants apply once: MEASURED here, 0 not applicable) -> pytest whole `test_bsm_read.py` -> `PORT_CHECK_BS4.json` max_abs_diff <= 1e-9 (written by `test_port_check_reproduces_RESULT_BS4...`) -> `run_bsm_read_mutants.py` (92 inherited + 33 new, M101..M133; control green, all RED) -> basetemps deleted by literal path, logged.

Read sequence (`run_bsm_read.py`, a relaunch skips finished steps): P0 (three files) -> argv diff -> C1 (T9r manifest + BS block EQUAL + D_T9r 4 dp; `C1_BSM.json`) -> WAIT -> argv diff -> 4 rollouts (`I10BSM_RR50E1P30_sK`, `I10BSM_RR50E1_sK`, `out/t1/`) -> 2 replays -> 2 dvhat (beside) ->
codecarry + key replays per arm -> `bsm_codecarry.py read` (`RESULT_CODECARRY_BSM.json`) -> headfit BSM_s0/s1 -> BS block check -> `bsm_engine.py` -> `bsm_read.py` -> `RESULT_BSM.json` -> blind rollouts only on M-CLEARS, then the read again.
Every CPU step starts only at its measured peak + 6 GiB (`STEP_PEAK_GIB`: roll 6.6 MEASURED upper bound, replay/dvhat/codecarry/key 4.1 MEASURED on the replay path, headfit 7.0 MEASURED on BS4, engine/read 7.0 ESTIMATED); `--start-gib` overrides.

What is new against bs4r (all in `bsm_read.py` unless named): fresh clause D_MF on `fa` and the name table M-CLEARS / M-TRADES / M-NO-EFFECT / M-RAISES / UNRESOLVED (BLOCKED first, as bs4r; the prereg lists it last); secondary 1 `secondary_1` / `mask_name` (BSM - BS, `ra` and `fa`, only on BS block EQUAL);
secondary 2 `g_head_read` from the OWN condition (HEAD-READS >= 0.10 / HEAD-FLAT < 0.06 both seeds); C1 adds BS's block; C2 adds the selfcheck `along_sup_code_probe`; C3 adds `along_sup_tf` > 0 on >= 50 of 60 lines and the lever `along_sup_code own`, W 1.0;
beside: BSM - BS4 (excess), RW - BSM (aged part `ra`, kind RGW), `along_sup_n` / `along_sup_tf` per arm, head fit with own-code and teacher-forced rows apart (`headfit.py`: wrappers on `_code_pred` and `run_o`). The committed meaning table is written into `RESULT_BSM.json` verbatim (`meaning_committed`, `meaning_footnotes`).

MEASURED here (light, no pytest): `build/check_mutants_apply.py` (125 of 125 apply once); `build/pure_logic_check.py` and `pure_logic_check2.py` (the three name tables at their boundaries, meaning routing, code-probe rules, log and lever rules, headfit split helpers: OK); all files parse (ast).

UNVERIFIED (read before trusting):
1. The test file (109 test functions: the bs4r ones ported plus the new ones) and all 125 mutants have not run. Tests on real data (port checks, argv rule, C3 map) need the gate; the new tests were written, not executed.
2. The schema of `along_sup_code_probe` is unknown (tree_bsm is another agent's): `code_probe_problems` needs a verdict key (pass / passed / ok) = True and checks aliased numeric fields only when present. Absent probe FAILS C2.
3. `headfit.py` on BSM assumes tree_bsm keeps `V8FMini._code_pred(out)` and `run_o(b, adapt, last_o, ck_o, ck_ok, code)` and `T.AlongSup(w, windows[, code])`; untested on a real BSM checkpoint.
4. g_head needs a key replay per arm (`KEY_BSM_sK_key.npz`, C0 of codecarry_read); two more replays than the BS4 path used. Saving: add `--key` to the existing replay step (not done: it changes the replay command the mm13 tests pin).
5. The codecarry control C3 (wrong premise, `codecarry/C3_DIAG.md`) is not used for the head name; P0, C0, C1, C2 are. `bsm_codecarry.py` exits 0 on those.
6. `PORT_CHECK_BS4.json` was not produced; the BS4 files are read in place (`bs4r/out/t1`, `bs4r/replay`), the RGW files from `ridgehead_w/out/t1` and `out/replay/REC_RW_sK.npz`.
7. MASK-NONE reads "inside +/- F" as strict; HELPS uses `<= -F` as written.
Own mishap: two stray `python -I -X utf8 -` processes (PIDs 76308, 77124, empty stdin) were started by me by accident and stopped by PID; nothing else was touched.
Own temp: pytest basetemps `C:/Users/Admin/deepbank/bsmr_bt` (none created yet). Deleted already (logged in DELETIONS.log): `bsmr/__pycache__`, `bsmr/build/__pycache__`, `bsmr/tmp/peaks.py`.
