# HANDOFF: VDAC-TRK build, after the weekly-limit stop (MM, 2026-11-28 ~18:45Z)

## State
- **Card:** `PREREG_VDAC_TRK.md` FROZEN (sha256 099a429f), landed 1cb236ac.
- **AMENDMENT_1 + B4/B5:** landed b5844315; the MM re-ran the tests, 21 passed.
- **PI:** "Build now, GPU later". No GPU and no bulk download without the PI's next go.

## The two build agents both stopped at 17:2xZ on the WEEKLY LIMIT (resets 23:00 Berlin)
Their work is on disk. Do NOT `SendMessage`-resume them: their contexts are large. Start FRESH agents from this file.

**B1** (`build/b1/`): written but UNVERIFIED unless a log line proves otherwise. There is no B1_REPORT.md.
- `refe/vdt_train.py`, `vdt_gate.py`, `vdt_hc40.py`, `vdt_frame_cost.py`, `test_vdt.py`
- a modified `refe/launch_gate.py` + `raw/.../launch_gate_vdt.diff`, and copies of the other gate test files
- `HC40.txt` / `.sha256`, `FRAME_COST.json`

Remaining for B1:
1. Run `test_vdt.py` and the FULL launch_gate test files on a tip export with the modified launch_gate. A pin edit moves profile fingerprints, so report the pass counts from the log lines.
2. The G-LIVE CPU smoke: ≤ 20 updates, head grad non-zero, C1 trunk grad exactly 0.0.
3. Write B1_REPORT.md.

**B2/B3** (`build/b23/`): `vdt_dump.py`, `test_vdt_dump.py`, `trk_dump_c1.py`, `trk_verify_c1.py`, `g0trk_c1/{gate.sh, run_shard0.cmd, smoke20/}`.
- The smoke20 gate PASSED: 1280/1280, DET bit-identical, C-TRK-LIVE 5.47 % of verdicts differ tracked vs raw.
- **The FULL tracker dump is DONE** in `F:/vdactrk_trk_c1/full` (52 parts, 1.7 GB, re-creatable), and the DET re-dump is done.
- The MM is running the full verify himself (`F:/vdactrk_trk_c1/run/verify.log`, out `F:/vdactrk_trk_c1/verify`).
- Remaining for B2:
  1. run `test_vdt_dump.py` and report its pass count;
  2. check that `vdt_dump.py` emits B5's contract: navtest `token, s_plan, k_ship, dk_HT_s0, dk_HT_s1, dk_HT_SHUF`; HC40 adds `dk_HT_s0_flip, props8, log`;
  3. write B23_REPORT.md.

## The frame cost (MEASURED by B1's `vdt_frame_cost.py`, `FRAME_COST.json`; rate 12.53 MB/s)
- **The full training pool** (1,152 logs, 99,657 frames, 200 archives): 1,242 GB streamed (~27.5 h), 78.9 GB extracted. F: has 82 GB free, so the full pool does NOT fit.
- **Restricted pools, greedy by frames per GB:**

  | pool share | frames | stream | time | extracted |
  |---|---|---|---|---|
  | 25 % | 25,408 | 226 GB | 5.0 h | 20 GB |
  | 50 % | 49,841 | 490 GB | 10.9 h | 39 GB |
  | 64 % | 64,359 | 666 GB | 14.8 h | 51 GB |

- **HC40:** 3,482 frames, 219 GB streamed (4.9 h), 2.75 GB extracted.
- **Navtest frames are already local:** `E:/Projects/TanitAD/data/refe_navtest/frames`, all 136 logs with 4 cameras.
- Any restricted pool is card option (c), and it needs an amendment frozen BEFORE training.

## Pipeline (do not touch)
- ENS1's seam DONE at 17:28Z (rc 1, the known OK rc); its CPU score is running.
- x150 was relaunched at 17:29Z (79/150 at 18:4xZ); the seal → step2 → read chain is armed.

## MM DECISION 2026-11-29 ~10:50Z: the VDAC-TRK trainer runs under `driverl-eval`, C1's inference interpreter
- MEASURED: C1's navtest seam runs under `PY_D = C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe` with `EC.env_driverl()` (`eval/stage2_sft.py:70`, `:172-173`; the ENS seam `ens_run_seam.py:62-64`).
- C1 decodes images with `cv2.imread` (`refe/planner.py:597-609`). The `tanitad` venv has no cv2 (`find_spec` False).
- ⇒ `vdt_train.py`, `vdt_dump.py`, the standalone `test_vdt.py`, and the G-SUITE and G-LIVE entries of the `refe_vdt_*` gate profiles run under `PY_D` with `env_driverl()`. The heads then see C1's exact decode and torch 2.7.1. **Nothing is installed into `tanitad`**, which other sessions' jobs share (the torch-replacement trap).
- Next agent, after `F:/vdactrk_meta/suite/logs/DONE`:
  1. bind `PY_D` for those gate entries, with a regression arm (an interpreter without cv2 must FAIL G-SUITE);
  2. re-run the vdt gate tests;
  3. run the G-LIVE CPU smoke command from `build/b1/B1_REPORT.md` (≤ 20 updates, trunk grad exactly 0.0, head grad non-zero).
