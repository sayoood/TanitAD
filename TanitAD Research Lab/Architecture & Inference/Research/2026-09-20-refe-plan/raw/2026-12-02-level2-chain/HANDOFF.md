# HANDOFF: Level 2 GPU chains. BUILT + DRY-REHEARSED, NOT launched (build agent, 2026-12-02)

Files in `level2/chain/`: `l2_env.sh` (shared), `l2_pre.sh` + `run_l2_pre.cmd` (chain A), `l2_train_chain.sh` + `run_l2_train.cmd` (chain B), `l2_argv_tool.py`, `dry/` (DRY logs).
Run dir `F:/l2_run` (created by the .cmd files; DRY wrote only under `dry/`). Interpreter: `C:/Users/Admin/venvs/driverl-eval` (torch 2.7.1+cu128, cv2 4.11.0).

## Gate state at 33cb00aa
All four profiles (refe_l2_s0, _s1, _red, _s0red) are registered and `mintable: True`; no patch needed. The 4 G-SUITE scripts pass on a fresh export (12+12+22 passed, ZZLG_STATIC_PASS 1180). Training uses `refe_l2_s0red` (seed 0, arms s0,red) and `refe_l2_s1`. Token env `TANITAD_L2_GATE_TOKEN` (set by chain B).

## MM steps
1. Write the 40-hex commit (33cb00aa98055e78b242b40afe1e5843c04f5698 or later, must contain the l2 files) as the first line of `F:/l2_run/inputs/TIP_COMMIT`. Both chains read it; the first to need it exports `F:/l2_run/tip`.
2. Launch chain A (`run_l2_pre.cmd`) via the WMI recipe (`vagt/chain/wmi_launch.ps1.txt`, CMDFILE). It waits for `mm/seq/after_shuf_seq.DONE`.
3. Launch chain B (`run_l2_train.cmd`) any time; it waits for A's `REPRO.DONE` + `PASS_CTRL.DONE` and `F:/vagt_fcst_run/markers/CHAIN.DONE`.
4. Optional `set L2_MINT_EARLY=1` in the B .cmd: mint right after the controls (CPU only), saving ~2 h of idle GPU after the forecast heads (see below).
5. Brakes: `inputs/HOLD_PRE` (A), `inputs/HOLD` (B, before each GPU stage and before leaving the wait). Bypass: `inputs/SKIP_SEQ_WAIT`, `inputs/SKIP_FCST_WAIT`.

## Markers (`F:/l2_run/markers`)
A: `TIP_EXPORT.DONE START_PRE.DONE SEQ_WAIT.DONE REPRO.DONE|REPRO.FAILED PASS_CTRL.DONE|PASS_CTRL.FAILED PRE.DONE|PRE.FAILED`. FAILED = exit 3 = a RESULT (never retried). PRE.FAILED = a crash: delete it to resume.
B: `WAIT_CTRL.DONE WAIT.DONE START_GATE.DONE MINT_s0red.DONE MINT_s1.DONE MINT.DONE TRAIN_s0red.DONE TRAIN_s1.DONE OOF.DONE CV_s0/s1/red.DONE CHAIN.DONE|CHAIN.FAILED`. B REFUSES (CHAIN.FAILED) on REPRO.FAILED or PASS_CTRL.FAILED. Outputs: `controls/ctrl_repro.json`, `controls/ctrl_pass_real.json`, `inputs/PRECISION.json`, `runs/l2_seed0`, `runs/l2_seed1`, `oof/`, `cv_select_{s0,s1,red}.json`. Navtest is not touched.

## Precision (Amendment 1 sec 2.3, mechanical)
REPRO runs the declared (a) bf16/fp32 with `--sweep`. `l2_argv_tool.py precision` reads the report: (a) passes -> REPRO.DONE with a; (a) fails and (b) fp32/fp32 passes -> REPRO.DONE with b plus `markers/REPRO.NOTE` (training is slower at fp32); neither -> REPRO.FAILED (INVALID). The chosen pair goes into the training argv, so the mint comes after REPRO.

## Commit estimates (memgate; free commit now ~10.7 GB with the harness running)
- repro / pass: 9,700 x 1.1 = 10,670 MB. Basis MEASURED: `vagt_train.py` main process 9,628 MB, `vdt_train.py` 9,291 MB (`mm/commitlog`), same C1 trunk + 4-cam input; L2 uses a thread pool, no worker processes. Upper bound (no optimiser). `L2_PRE_RESERVE_MB=6000` adds headroom so a 6 GB harness job can still start; default 0.
- train / OOF: 10,700 x 1.1 = 11,770 MB (+1,000 for 12 scorer copies, Adam, pool arrays, ESTIMATED).
- mint (CPU gate smoke): 8,800 MB. MEASURED: C1 load on CPU peaks at 5.2 GB; fp32 trunk 7.8 s/image at 4 threads. ESTIMATED: ~1 h CPU per profile (32 images x ~14 steps), ~2 h for two. This is why L2_MINT_EARLY exists.
- Time ESTIMATED: repro+sweep ~30-60 min GPU, pass ~5 min, each training ~2-2.5 h (3.7 s/step VAGT), OOF ~1 h.

## Knobs: `L2_C1` (C1 path), `L2_PRE_RESERVE_MB`, `L2_PRE_EST_MB`, `L2_TRAIN_EST_MB`, `L2_MINT_COMMIT_MB`, `L2_MINT_EARLY`, `L2_RUN`.

## Scratch to delete when verified (literal paths, log it)
`F:/l2_run/tip`, `F:/l2_run/tmp`, `F:/l2_run/gate_*` (after the runs are banked). The ckpt/OOF/cv files are results: keep.
