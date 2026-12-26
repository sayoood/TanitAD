# BUILD_SSPOOL: trainer + launch gate for PREREG_SSPOOL.md (SS_s0 / SS_red / L2p_s0 / L2p_red, s1 twins)

Status: BUILT AND TESTED ON SYNTHETIC FIXTURES (dev box, CPU). NOT landed, NOT staged, NOT minted. Everything lives under `E:/Projects/TanitAD-artifacts/simscale/build/` (one copy: integration is owed).
Evidence class for every result below: MEASURED (this build, logs in `logs/ssp_suite.log`) unless marked UNVERIFIED.

## 1. What changed (all new files are flat, to land in PK/refe; l2_train.py / l2_common.py / l2_gate.py are NOT edited)

| file (build/work/refe/) | purpose |
|---|---|
| `ssp_common.py` | fold rule (section 2.2), `assert_real_only`, `pool_tokens_sha`, byte-level `union_reasons`, constants (`POD_DEVICE_SUBSTR="A5000"`) |
| `ssp_train.py` | wraps `l2_train` (imports it, edits nothing): `--pool union\|real`, resumable units (`--state-every`, `--unit-steps`, `--smoke-unit`), atomic state + sha256 manifest, resume refused on different argv identity / C1 trunk / device, train-only guard on OOF, regression arms |
| `ssp_controls.py` | CTRL-UNION, CTRL-FOLDMAP, CTRL-OOFREAL, CTRL-LEAK-SS, real-only guard |
| `ssp_union.py` | builds + seals `index_ss.csv` (real lines byte-identical), `--ss-only-from` for CTRL-REPRO-SS |
| `ssp_gate.py` | 4 profiles (`refe_ss_s0red`, `refe_ss_s1`, `refe_l2p_s0red`, `refe_l2p_s1`), checks G-HYG/G-DVB/G-LIVE/G-EVAL/G-CKPT/G-RESUME/G-PODIDX/G-SUITE, DVB table, fold rule, SimScale-reaches-batch test |
| `ssp_pod_check.py` | Q7 pod-index pre-check (row-for-row, frame + data sha256, fold rule, SS real rows == L2p index) |
| `ssp_label_id.py` | CTRL-LABEL-ID runner (425 real tokens, bars NC/DAC/DDC/C 1e-6, EP 1e-3, >=99.5 % proposals; RED arms) |
| `ssp_chain.sh` | pod chain PRE, REPRO, PACE, GATE, TRAIN units, OOF, CV; `DRY=1` prints; never writes tokens; s1 after `S1_GO` |
| `ssp_synth.py`, `ssp_testkit.py` | synthetic union index, test helpers |
| `test_ssp_{train,gate,folds,pod}.py` | tests |
| `launch_gate.py` (patched copy) + `launch_gate_ssp.diff` | 4 hunks: `G-RESUME`,`G-PODIDX` in `CHECKS`; `import ssp_gate`; `PROFILES.update(SSG.profiles())`; `ssp_rules` refusals; `runner=="ssp"` branch in `run_checks` |
| `pin_tests_ssp.diff` (+ `work/pin/`, originals `orig/pin/`) | 9 pin tests: profile count 73 to 77, 4 new names in set literals |

Built record additions (`ssp_train.built_record`): `pool_kind`, `n_simscale_rows`, `n_real_rows`, `n_log_fold_pairs`, `n_multi_fold_logs`, `device_model`, `index_sha256`, `state_every`, `unit_steps`. The pair count exists because Level 2's `fold_of_log` keeps one fold per log and can hide a log split across two folds.

## 2. Priorities and results

**P1 train-only rows + bit-identity.** `ssp_train` on a real-only index vs `l2_train`: every tensor of all 12 models at steps 0/2/4, metrics lines, probe, ctrl_frozen and built fields identical. Sensitivity (must go RED): seed change, `l2_lr_drift`, union index each differ. RED arm for OOF: `ssp_oof_guard_off` lets a SimScale row into OOF and the guard test catches it. New this session: `test_simscale_labels_reach_the_loss_nonzero_effect_and_exact_zero_control` flips SimScale DAC labels; non-zero effect on the trained models, and flipping only fold-2 SimScale rows leaves the `s0/f2` model bit-identical (exact-zero control) while `s0/full` and `s0/f0` move.

**P2 folds.** Rule per card 2.2 (real = Level 2 sealed; shared logs inherit; 1,011 new logs `cv_folds` over themselves). DEVIATION from the card: `l2_gate.py` is NOT edited; `ssp_gate.dvb_reasons` carries the rule, with a parity test against L2's `dvb_reasons` and a test that L2's literal rule refuses the correct union. Regression arms (refold) go RED.

**P3 profiles.** Names derive from (`--arms`, `--seed`, `--pool`). Real `launch_gate.profile_refusals` is clean on all 4 profiles and on the chain's DRY argvs. Resume identity (Q1): N steps vs N/2 + exit + resume + N/2 bit-identical (metrics, state tensors, RNG, checkpoint). RED: `ssp_resume_opt_lost`, `ssp_resume_lr_restart`, `ssp_state_every_ignored`, `ssp_unit_steps_ignored`, `ssp_pool_flag_ignored`. `ssp_resume_rng_lost` is invisible at process level (nothing draws from the RNG); covered by a unit test with a perturbed RNG.

**P4 CTRL-LABEL-ID.** 5-token smoke PASS on 320 proposals (EP worst |d| 1.5e-4); population reproduces the card (425 tokens, 8 logs, 100 oos, src x150). RED `ep_shift` and `dac_flip` both FAIL rc 3. OBSERVATION for clause T: TTC flips 20/320 (6.25 %), all "new 0 / cached 1", all in one token (`38e0353ecca0579e`); the card expected 0.1-0.6 %. 5-token sample only, so no conclusion; the full run is the MM's CPU slot.

## 3. Test results

| test | result |
|---|---|
| `test_ssp_folds.py` | 7 passed, `ZZSSPFOLDS_PASS` |
| `test_ssp_pod.py` | 10 passed, `ZZSSPPOD_PASS` |
| `test_ssp_gate.py` | 28 passed, `ZZSSPGATE_PASS` |
| `test_ssp_train.py` | 16 passed (15 + the label-reach test added last; re-run alone after the add) |
| `test_launch_gate.py --static --no-banked` with my hook | `ZZLG_STATIC_PASS 1180` (the "FAIL profile refusal" lines are a scorer_finetune rehearsal, not mine) |
| pin tests patched | rep, div, vdac, s1zsm, scorer1p6, field_p7 (re-run after the final count fix; output NOT read), scorerft pass; dose passed at the tip, patched dose NOT separately confirmed |
| CTRL-LABEL-ID smoke | PASS; both RED arms FAIL as required |

## 4. Exact pod launch sequence (after landing; the MM, not me, mints tokens)

1. Wait for Level 2's chain to finish (the launch_gate change is a closure change). Land `ssp_*.py`, `test_ssp_*.py`, `ssp_synth.py`, `ssp_testkit.py`, `ssp_chain.sh`; apply `launch_gate_ssp.diff` and `pin_tests_ssp.diff` (re-patch if the tip has moved; count 73 to 77 assumes Level 3 is already counted).
2. Build the union: `python ssp_union.py --l2-index index_l2.csv --ss-index index_l2_ss.csv --out <dir> --check-files`; require `ZZSSP_UNION_OK`.
3. On the pod: `bash ssp_chain.sh` stage PRE (pod_check twice + ss-only index), then REPRO (real, then SS, via unchanged `l2_repro.py`), then PACE (20 gate-mode GPU steps per pool kind).
4. Mint `LAUNCH_TOKEN_<ARM>.json` per profile with `launch_gate.py` using `/workspace/refe/venv/bin/python` (the chain never writes tokens). Run `DRY=1 bash ssp_chain.sh` first to read every command.
5. Chain TRAIN units (about 1 h each, flock + PRIORITY file), then OOF (real pod index only), CV (`l2_cv.py` on the L2p index), then `python ssp_controls.py oofreal`.
6. s1 arms only after `S1_GO`; L2P_S1 also needs `COMP_IS_L2P`.

## 5. UNVERIFIED

- Pod device-name string contains "A5000" (trainer refuses a CUDA device otherwise).
- Pod pace (the card's 0.55-1.0 factor is a guess; PACE stage measures it).
- Pod paths and pod index layout; data-content equality of the pod table vs dev-box arrays.
- Gate subprocess hop with the real C1 (tests use an in-process tiny model); real-C1 G-CKPT / G-RESUME time on pod CPU.
- `launch_gate.py` hook against a later tip.
- Full CTRL-LABEL-ID (425 tokens) not run.
- field_p7 / patched dose pin runs not read (see table).

## 6. Not built

R8 paired OOF table SS minus L2p, navtest-seam parameterisation, family reader, `regret_l2` navtest mode, CTRL-COMP, a pod mint script for the ssp profiles (reuse the Level 3 `pod_mint.sh` pattern).

## 7. Deletions (own temp, literal path)

`E:/Projects/TanitAD-artifacts/simscale/build/pinrun` (about 0.8 GB, re-creatable from git export); earlier this session `build/orig/TanitAD Research Lab`, `build/orig/eval`, `build/orig/refe` (re-exported minimal) and `build/smoke_labelid/work` (empty cache dirs). Scratchpad untouched.

## 8. Deliverable manifest (all in `E:/Projects/TanitAD-artifacts/simscale/build/`, none staged, one copy)

`work/refe/*` (files in section 1), `launch_gate_ssp.diff`, `pin_tests_ssp.diff`, `work/pin/`, `orig/` (read-only tip exports), `run_label_id.cmd`, `smoke_labelid/` (report5.json, two RED reports), `logs/ssp_suite.log`, this file.
