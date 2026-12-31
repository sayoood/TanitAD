# HANDOFF: Level 3 navtest read path (build agent, 2026-12-04)

Card: `level3/PREREG_LEVEL3.md` 4.2 / 5 / 6 + `AMENDMENT_1_LEVEL3.md`. **Built, CPU-tested, DRY-rehearsed. NOT run on real data, no GPU used, nothing staged/committed (REFe override).** Level 2's files were copied, never edited.
**Integration needed (MM):** land the files (the chain's START check verifies `CODE.sha256`); confirm the L3 run-dir layout (below, UNVERIFIED); set `L2N_OUT` to Level 2's real navtest out dir for outcome 7.

## Files (all in `level3/navtest/`)
| file | what |
|---|---|
| `l3_nav_common.py` | copy of `l2_nav_common.py` + `chosen_step` (accepts s1 "NOT TRAINED"), `l3_bank_and_member` (loads `<arm>/full` of an `l3-v1` ckpt as `l3_train.Member`), `top2_margin`, `ctrl_id_x`. Build = `tip/.../refe` (commit 4645be34; env `L3_BUILD`). |
| `l3_select.py` | in-process `REFePlanner` patch (from `l2_select.py`). Per token: C1's forward (pick = seam row), `id` scorer on the captured context, then for each model: `Member.bind()` -> fp32 `trunk_ctx` on the SAME image -> `unbind()` (finally) -> the model's own scorer on C1's 64x20x3 set. CTRL-PATH sample (C1's own adapters through the same bind path, token-hash chosen), trunk-state sha256 before/after. Trunk fp32 only. |
| `l3_nav_seam.py` | wrapper: C1 sha + yaw pins, refuse-if-exists, dev-box GPU lock (`stage2_sft.take_lock`, held over all chunks, job `refe-l3nav`), **chunked + resumable** (`--chunk 500`, `chunk.DONE` with sha256 of outputs; corrupt/partial chunk is redone, verified ones skipped), merge in the banked seam's token order -> `seam.npz`, `seam.proposals.npz`, `l3_dump.npz`, `seam.report.json`. `--dry` prints the command. |
| `l3_nav_arms.py` | `gate` (NULL-CV; s1 absent legal) and `arms` (CTRL-DET + CTRL-ID on devbox, CTRL-ID-X on `--device pod`; CTRL-PATH, CTRL-SWAP-FROZEN, CTRL-N, CTRL-PICK-RECOMPUTE; builds `stage2_l3_s0/_s1` seams in Level 2's format). rc 3 builds nothing. |
| `l3_navtest_read.py` | copy of Level 2's reader: same bars/estimator; s1 absent => F/P2/R PENDING, outcome withheld; **outcome 7** (paired L3_s0 - L2_s0 PDMS, table lookup at each pick, same bootstrap; decisive only if both ADOPT) and the **deployment-cost line** in every verdict (also NULL-CV). |
| `l3_navtest_chain.sh` | adapted Level 2 chain (GATE, START, SEAM+ARMS per pass, SCORE, READ via Level 2's p5c stages). Passes: `s0,s1` or `s0` only; late `s1` with `L3N_LATE_S1=1`. |
| `dry/l3_fixture.py`, `dry/DRYRUN_navtest.log` | 20-token fixture (tiny REFe with random LoRA, fake planner) + DRY log. `tests/tiny3.py`, `tests/test_l3_navtest.py` (11 tests). `CODE.sha256` covers 9 files; regenerate after ANY edit. `tip/` = refe export at 4645be34 (385 MB, re-creatable by the `git archive` command in the brief). |

## Tests (MEASURED, tanitad venv, CPU, behind cgate 4000/3000): `tests/test_l3_navtest.py`, whole file, 11 passed
(a) adapters+scorer equal to C1's reproduce C1's logits/agg32/pick bit-exactly, CTRL-PATH max |dctx| 0.0; (b) a LoRA-only change (scorer = C1's) changes logits/agg32; a perturbed model changes picks; C1 trunk sha unchanged; (c) mutation `skip_adapter_swap` makes (b)'s assertion fail (asserted); (d) chunked run killed mid-way, corrupt chunk redone, resumed merge == one-shot BIT-IDENTICAL (dump, seam, proposals; also reversed merge order, wrong token set refused); (e) CTRL-ID-X on synthetic margins (4 ties PASS, 6 ties FAIL rate, 1 clear miss FAIL, devbox CTRL-ID FAILs on one tie); arms regressions (identity slot holding another model -> rc 3, nothing built; pod mode); gate (NULL-CV rc 10, s1 NOT TRAINED); reader (both arms with outcome 7, s1-absent PENDING, NULL-CV).
**Source mutation (MEASURED):** `mb.bind()` -> `pass` in `l3_select.py`: 1 failed (test b), 10 passed; restored, sha verified.
Re-run: `CUDA_VISIBLE_DEVICES=-1 TMP=<own dir> C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py 4000 3000 -- C:/Users/Admin/venvs/tanitad/Scripts/python.exe tests/test_l3_navtest.py` (needs `navtest/tmp`, `tmp_tests` created by the script).

## DRY (MEASURED, `dry/DRYRUN_navtest.log`): `DRY=1 DRY_STUB=seam,score`, 20 tokens
gate ELIGIBLE -> START PASS (real C1 sha) -> fixture seam through the REAL `l3_select.install` -> ARMS PASS (CTRL-DET, CTRL-ID, CTRL-PATH, CTRL-SWAP-FROZEN) -> harness stand-in -> reader (REHEARSAL, decides nothing). Fixture world must be BUILT WITH THE SAME PYTHON as the chain (`driverl-eval`): built with the tanitad venv (torch 2.11 vs 2.7.1) CTRL-DET failed at ulp level (1.5e-7), i.e. cross-torch bit identity does not hold; on the real run the banked C1 seam was made on the dev box, so CTRL-DET is a real risk if the seam env's torch differs (that is what CTRL-ID-X is for).
Rebuild: `driverl-eval python -I dry/l3_fixture.py build --root dry/world`; then `DRY=1 DRY_STUB=seam,score L3_RUN=dry/world/run L3N_DATA=dry/world/data L3N_CONFIG=dry/world/config.json L3N_FX=dry/world/fx L3N_EXPECT_N=20 L2N_OUT=dry/world/l2out bash l3_navtest_chain.sh`.

## UNVERIFIED
- Run-dir layout `F:/l3_run` (or `L3_RUN`): `l3_seed{0,1}/ckpt/stepNNNNN.pt`, `cv_select_l3_{s0,s1,red}.json`, `markers/DONE_S0` (from `landprep/l3_chain.v3.sh`, not the real run). Ckpt format read from `l3_train.save_blob`/`Member.state` (`models["<arm>/full"]`, `format l3-v1`), exercised only on tiny fixtures; real ViT-L ckpts untested.
- `inputs/PRECISION.json` may not exist for L3: the chain then assumes setting (b) fp32/fp32/tf32 on (card / Amendment 1 sec 2). `--tf32` is only RECORDED at the seam (CTRL-DET needs the banked process's torch defaults), as in Level 2.
- That `trunk_ctx` under the planner's real `calib` (`_calib_for(_log_hint)` when `per_sample_calib`) reproduces C1's captured scoring context on the real model: CTRL-PATH checks it on ~1/50 tokens at run time (fails the stage if not). Real `planner.py` attributes `_log_hint` / `per_sample_calib` were read from source, not run.
- Reader's earlier-control paths (`controls/ctrl_repro.json`, `ctrl_pass_real.json`, `l3_seed*/ctrl_frozen.json`) are Level 2 names; absent => PENDING (provisional, ADOPT withheld).
- Level 2's outcome 7 inputs: `L2N_OUT/read_L2.json` (outcome) and `picks.npz` (`k_s0`); names taken from Level 2's reader/arms.
- GPU time: ~(1 + n_models) trunk passes per token vs 4.9 h MEASURED for C1's seam alone: ~10 h s0-only, ~15 h s0+s1 ESTIMATED. Seam commit 8,000 MB ESTIMATED. Not measured on a GPU.
- Chunk merge relies on harness determinism per token (batch 1, no sampling); proven on the fixture, not on the real harness.

## Commands after training ends (MM)
1. Land `level3/navtest/` (keep `tip/` or point `L3_BUILD`), `sha256sum -c CODE.sha256`.
2. `export L3_RUN=<run dir> L2N_OUT=<level2 navtest out>; bash level3/navtest/l3_navtest_chain.sh` (detach as Level 2's `run_l2_navtest.cmd` does: WMI launch). Waits for `markers/DONE_S0`, gates on `cv_select_l3_s0.json` (NULL-CV ends it without opening navtest).
3. s1 after s0: `L3N_LATE_S1=1 bash level3/navtest/l3_navtest_chain.sh` (second pass with only s1, reader rerun).
4. Pod: `L3N_DEVICE=pod` (CTRL-ID-X) only with navtest frames on the pod.

## Deletions (this agent, literal paths, own folder)
`level3/navtest/dry/world` (55 MB fixture world), `navtest/tmp` (4 MB), `navtest/tmp_tests`, `navtest/tests/tmp`, `__pycache__` outside `tip/`. All re-creatable.
