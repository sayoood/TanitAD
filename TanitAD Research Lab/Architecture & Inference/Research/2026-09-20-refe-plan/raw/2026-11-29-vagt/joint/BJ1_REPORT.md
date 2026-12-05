# BJ1_REPORT: the B-J1 joint reader of AMENDMENT_D7_JOINT.md (2026-12-01)

**Status: BUILT, PARTIAL on three items that need real parent output (CTRL-J-T CSV, real HC40 R*_J run, real navtest read).**
Package: `E:/Projects/TanitAD-artifacts/vagt/joint/` (outside the repo; no git command was run). CPU, numpy only (driverl-eval numpy 1.26.4).
Amendment sha256 at build: `sha256_file(AMENDMENT_D7_JOINT.md)` is recorded in every READ_JOINT.json.

## ESCALATIONS (decisions / integration)
1. **CTRL-J-C1 wording vs R_G.** "Both checkers forced to pass everything => C1's pick on 12,146 / 12,146" holds only under R_A (agg32), where C1's pick IS the argmax. Under R_G (prog) an all-pass joint is a pure re-ranking and differs from C1's pick on **4,734 / 12,146** tokens (MEASURED, `logs/CONTROLS_real.json`). The reader requires the literal control under agg32 and adds the exact zero-survivor limit (CTRL-J-C1-NONE, no survivor => C1's pick) under BOTH rankings (12,146 / 12,146 each). MM: confirm this reading, or amend the control.
2. **Integration:** the package must be landed by the MM's lander. `calib_d7.py` needs both parents' HC40 outputs to run for real (see section 4); the HC40 step is a CPU job once they exist.
3. **CTRL-J-T** is PENDING until the pinned seam chain (`vdt_confirm.py seams` -> `run_fam_chain_ds.sh` -> harness CSV) is run on `joint_picks.npz`.

## 1. What was built
| file | role |
|---|---|
| `joint_read.py` | sec. 1 composition (`compose_and`, `joint_pick`), sec. 4 arms J / J-r / J-SHUF / J-ORACLE, bars P1 P2 (0.2316) G (strict, no DAC exception) R X, `share` vs d0m and a0m, goal status 92.5548 + J vs 94.55, every separated-worse row of every arm, sec. 6 outcome ladder (INVALID, BLOCKED, ADVERSE, SHORT, SINGLE-SEED, ADOPT-CANDIDATE, ADOPT; plus UNNAMED when P1 fails without harm, which sec. 6 does not name), the sec. 5 controls, adapters, `read` CLI. Same Boot (10,000 draws, seed 20260927), same 12,146 tokens / 136 logs. Alignment by token id with hard asserts (set equality, 64 proposals, no duplicates, finite, k_ship parity). The `read` CLI REFUSES unless CALIB_D7.json exists, its sha256 equals the registered one and the sidecar agrees, it was computed on the full HC40 list, and the VT / VA calibration records are the ones it hashed. |
| `calib_d7.py` | sec. 2: R*_J on HC40 with VT-s0 o VA-s0 by guards g1 (VA tau from step 1 = `hc40_status == "TARGET"`), g2 (HC40 gain R_G >= R_A, paired diff with CI), g3 (R_G adds no separated-worse NC/DAC/TTC/EP/C row); writes `CALIB_D7.json` + `CALIB_D7.sha256`; BLOCKED record if either head is CAL-NULL. |
| `oracle_inproc.py` | runs `ttc_analyse_f2.py` (sha256 6739c0aa...dbeb asserted) UNMODIFIED in-process via runpy into a scratch dir and extracts its own `cells` / `gains` / `dtok`. |
| `test_controls.py` | CTRL-J-ORACLE, CTRL-J-REG, CTRL-J-C1 on the real navtest table + gate-F2 merged dump, each with red runs. |
| `test_adapters.py` | 64 synthetic-fixture checks: adapters and refusals, bars, ladder, CTRL-J-T compare, seam export, `read_joint`, `read` CLI, `calib_d7` guards. |
| `smoke_real_schemas.py` | schema smoke on real-format artifacts that exist (real HC40 C1 set; VDAC's DRY HC40 dump with synthetic noise d_k). |
| `logs/` | the run logs and `CONTROLS_real.json`. |

Copied code carries source sha256 in the `joint_read.py` docstring (`ttc_analyse_f2.py`, `vagt_check_run.py`, `vdt_read.py`, `vdt_confirm.py`).

## 2. Schemas relied on (file:line)
- VT navtest dump: `token, s_plan[N,64,6], k_ship[N], dk_HT_s0/s1/SHUF[N,64]` (`vdactrk/chain/verify_nt.py:11-22`, `vdt_read.py` docstring :22-31); veto if `d_k < m*` (`vdt_read.py:148`); m* at `cal["heads"]["HT_s0"/"HT_s1"]["m_star"]` (`vdt_read.py:222-262`, key presence confirmed on `vdactrk/hc40hook/dry/cal.json`). VT-SHUF uses m*_0 (`PREREG_VDAC_TRK.md:65`).
- VA bits dir: `SPEC.json`, `DONE_*of*`, `bits_*_part*.npz` with `token, nc__<arm>, ttc__<arm>, na__<arm>` (`vagt_check_run.py:645-686`); arm names `VA`, `VA-r`, `VA-SHUF`, `VA-GT0` (navtest, :1107-1111) and `HA-s0@0.10` style on HC40 (:1096); survive iff NC > 0 and TTC > 0 (`vagt_checker.py:312`); `CALIB.json` keys `tau_star_0`, `tau_star_1`, `hc40_status`, `navtest_allowed` (:756-790).
- Oracle bits: merged F2 npz keys `nc_d0m, ttc_d0m, nc_a0m, ttc_a0m, token` (`ttc_analyse_f2.py:62-68, 116`); J-ORACLE = true tracked DAC (`tr.dac > 0`) o d0m bits (`ttc_analyse_f2.py:121`).
- Seam row format for CTRL-J-T: `picks.npz` with `token, k_ship, VT, VT_r` read by `vdt_confirm.py build_seams` (:81-127); harness CSV compare `vdt_read.ctrl_t_from_csv` (:465-480), columns `_CSV_COLS` (:459). `export_seam_picks` writes J under its own names AND the VT / VT_r aliases so the pinned chain runs unchanged on J.

## 3. Controls (MEASURED, `logs/test_controls_run2.log`, `logs/CONTROLS_real.json`; 23 / 23 PASS)
| control | result |
|---|---|
| in-process oracle's own controls 1-5 | ALL PASS |
| **CTRL-J-ORACLE** dac_nc_ttc d0m agg32 | +3.825187998, in-process +3.825187998, **|diff| 0.0**, per-token max diff 0.0, switched 708 (703/3) |
| d0m prog | +4.398135652, |diff| 0.0, 5,021 (3,249/104) |
| a0m agg32 | +2.348577721, |diff| 0.0, 1,334 (574/214) |
| a0m prog | +2.805558357, |diff| 0.0, 5,328 (3,041/341) |
| **CTRL-J-REG** (seed 20261130) | agg32: +3.8252 -> +1.6574 (change -2.1677, DAC +1.622 -> -0.445); prog: +4.3981 -> +1.5591 (change -2.8390). Also lower under seed 20261131. |
| **CTRL-J-C1** | agg32 all-pass: 12,146 / 12,146; no-survivor limit, both rankings: 12,146 / 12,146. FLAG: prog all-pass differs on 4,734 (escalation 1). |
| CTRL-J-T | PENDING (no CSV; `ctrl_j_t` tested on synthetic CSVs: PASS, FAIL on other picks, FAIL on a missing token, 1e-6 tolerance, never PASS on a subset). |

**Red runs (each control can fail; all recorded in `logs/test_controls_run2.log`):**
- CTRL-J-ORACLE with compose = OR: FAIL (d0m agg32 +0.006, prog -0.334); VA-only: FAIL (+2.263 / +2.119); VT-only: FAIL (+1.532 / +1.889); NAND: FAIL (-56.241).
- CTRL-J-REG with a reader that ignores VT's bits: FAIL (change 0.0 under both rankings).
- CTRL-J-C1 with checkers that do not pass everything: FAIL (6,085 / 12,146); with compose = NAND: FAIL.
- Note: `logs/smoke_real_schemas_run1.log` holds one FAIL that was MY invalid check (a guessed survive-rate band on a noise field); it was removed, run2 is 4 / 4. `logs/test_adapters_run*.log`: 64 / 64.

## 4. HC40 / R*_J (task item 4)
- **VA writes per-proposal HC40 bits AND the HC40 sub-score table**: `bits --set hc40` (arms `HA-s0@<tau>`, 10-tau grid) + `load_hc40` (C1 dump + `<log>.lab.npz` tr_*). `CALIB.json` carries tau*_0 and `hc40_status`.
- **VT writes per-proposal HC40 bits** (`dk_HT_s0/s1/SHUF`) in the same schema as navtest, from the B6 hook (`run_vdt_chain.sh:88-91`, `hc40hook/HOOK_REPORT.md:15`: `vdt_dump.py --assemble ... --hc40 --assemble-out $RUN/hc40.npz`) and the calibration record from `vdt_read.py calibrate --out`. **Both are the SAME token set**: VAGT's card list (3,482 tokens / 40 logs) was built from VDAC's B6 HC40 dump (`make_hc40_tokens.py:1-4`), and the tracked table is the same `lab/*.lab.npz`.
- So `calib_d7.py` needs NO new parent job. It is CPU-only from existing artifacts once those exist. **Not yet runnable for real**: `hc40.npz` of VT and the VA HC40 bits dir / CALIB.json do not exist yet (VT: B6 hook NOT RUN, `run_vdt_chain.sh:92`; VA: no head). Tested on synthetic fixtures (guards g1-g3 each shown to flip R*_J, BLOCKED on CAL-NULL, refusals), and the real HC40 C1 set + VDAC's DRY HC40 dump pass the loaders (`logs/smoke_real_schemas_run2.log`, k_ship parity and s_plan diff 0.0 on 3,482 tokens).
- Exact command once both exist: `calib_d7.py --vt-cal <VT hc40_cal.json> --vt-hc40 <hc40.npz> --va-calib <CALIB.json> --va-bits-hc40 <HC40 bits dir> --out <dir>/CALIB_D7.json`, then the MM registers the printed sha256 BEFORE `joint_read.py read`.

## 5. Open items / UNVERIFIED
- Real VT navtest dump and real VA navtest bits dir were never available: `load_vt_dump` / `load_va_bits_dir` are tested on synthetic fixtures built from the writers' schemas (and the VT HC40 schema on VDAC's dry file); VA's real bits dir has not been seen.
- `s_plan` of a CPU VT dump is not bit-identical to `trk_c1` (CTRL-PLAN, parents' control); the reader hard-asserts only k_ship equality and records the max abs diff. The joint ranking always uses the banked `trk_c1` logits.
- The four families (sec. 10 / VAGT) are not implemented here: `read_joint` reports PENDING; ADOPT is unreachable until `families_ok` and `ctrl_t_pass` are supplied (tested).
- `cmd_read` takes `--controls <json>` ({name: {"pass": ...}}); the three real-data controls are run by `test_controls.py`, not inside `read`: the MM must pass their verdict (the `controls` object of `CONTROLS_real.json`), otherwise the outcome carries CONTROLS pending and never ADOPT.
- Process note: one tiny edit script (a patch of `load_vt_dump`) was run once WITHOUT the commit gate by mistake; every other python run went through `cgate.py` (free commit 4.0 to 6.1 GB at the gates). No harm observed.
- Not done: the preference clause's singles (`paired_vs` is implemented and tested through `read_joint(singles_picks=...)` only by construction, not by a dedicated test).

## 6. Temp data
Own scratch `F:/vagt_run/tmp/joint_bj1/` (224 KB: `fix/`, `oracle_out/`) deleted at the end by literal path; `__pycache__` in the package deleted.
