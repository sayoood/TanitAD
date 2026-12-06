# BUILD ADD175 -- encoder LoRA with a lead-distance loss (card PREREG_V8F_PROOF_ADD175.md, sha256 06f017c4...)

Built and tested on the dev box, CPU only. No GPU, no box 2, no data pull over 1 GB, no training run, nothing shipped or launched. Tier T0, family LONGITUDINAL.
All paths are under `F:/TanitAD-scratch/v8proof/encdist/`.

## Files (sha256, first 16)
| file | sha256 | role |
|---|---|---|
| encdist_core.py | `SHA.txt` (all files) | head, loss, rows, derangement, train step, frozen-weight sha, tiny stand-in ViT, slim frames |
| encdist_train.py | | arms E0 / E1 / EP, `--smoke`, `--selfcheck`, budget gate, resume |
| encdist_clips.py | 4769154dc0227b61 | training clips and rows (card section 3), d1 |
| encdist_reencode.py | | re-encode of the read rows, i0, i1 on real frames |
| encdist_rows.py | | ADD173 stage 2's EGO/label rows, by calling `s2_box2.build()` unedited |
| encdist_read.py | | ADD173's read per arm (path switch only), paired contrast, f1, names, verdict |
| encdist_controls.py | | i0, i1, r1, r2 (d1 re-exported) with regression forms |
| encdist_pack_frames.py | | slim frame files (needed PNGs only) |
| box2_chain_add175.py | | the resumable chain (home layer + box-2 layer), NOT launched |
| make_bundle_add175.py | | builds the box-2 tar |
| tests/test_add175.py | | the tests |
| src/v8f_lora_encoder.py | blob 749fd49780b739ad8029cf967fd944a0b4887f6b | AR-2 LoRA module, copied unedited from the mirror tip `origin/agent/arch-inf-20260803` |
| src/builder/pull_encode_pooled.py | blob 29ec59b103058fc86eec8ac2ea3cdba7b2e0909b | cache builder (pool_field), unedited |
| src/builder/dinov3_fp8_encode_ship.py | blob 210187920696f03d2f9342f76c24f9b98bc6193c | cache builder's encoder, unedited |
| src/test_v8f_lora_device.py | blob 77a41c11235d4b7c18e2d6baa0de734f07dc6683 | reference copy (not run here) |
| ref/S2_SEL.npz | 55c69b6b53b8156e9e0b657b40286eb19ed310a8e1de358aec0d2d71c712c7d5 | ADD173 stage 2's MID 292 / FAR 50 clips, regenerated with `build173_s2.py` unedited (same sha as banked) |
| out/TRAIN_ROWS.npz | b666729e6a877da2723c7c2fe1a6f1c98414f288178ccc4ee5933b21ca6b5166 | 1,200 clips, 34,800 rows (22,055 with a lead), d1 PASS |

Frozen inputs checked: card sha 06f017c4 (matches sidecar); `leadspeed.py` sha 3466cd81 (unedited, asserted in `encdist_clips.py`); DINOv3-L safetensors in the local HF cache sha256 `dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179` = the card's.
Not edited: anything under E:/Projects/TanitAD, `train171.py`, `train173.py`, `s2_box2.py`, `wua_train_labels.py`.

## Tests (CPU; run under cgate 6000 / 1800; pytest --basetemp on C: scratch, deleted by literal path afterwards)
* Run 1 (before the slim-frame and i1-real additions): 27 passed, 1 skipped (the real-weights test, env-gated), 297 s.
* Real-weights CPU check (`ENCDIST_REAL=1`, 1 test): passed, 253 s. 2 real eval-141 frames (clip 01be5919, steps 10 and 40) through the real DINOv3-L on the CPU against box 2's cached pool8x20: rel-L2 0.0280, max abs 0.25, 70.7 % values equal. The PIXEL_SCALE 255 to 256 mutant reads rel-L2 0.0313, 66.0 % equal. The CPU is not the device that built the cache (AR-2: CPU vs the GPU cache reads about 0.03 by construction), so this shows the route is right to 3 %, not the same-device identity. **i0 in its same-device form (max abs 0.0) and its separation from the mutant are untested here and run first on box 2** (chain step s3b).
* Final whole-file run (all files as listed, `ENCDIST_REAL=1`): **29 passed, 0 failed, 0 skipped**, 449 s (`FINAL_TESTS.txt`, `out/pytest_final.out`). File shas: `SHA.txt`.

What the tests assert, each regression arm reading FAIL:
* head and loss against a hand computation of BCE + Huber(delta 0.1) on gap/30; no-positive batch is BCE only; micro-batch accumulation equals the full-batch gradient.
* clip-level derangement has no fixed point; EP rows receive other clips' labels; the sampler is a pure function of (seed, step).
* d1: pass on disjoint lists; FAIL when a MID, FAR or eval clip (by id and by sha256) or a duplicate is in the training list. Selection excludes MID/FAR/eval, orders by sha256, caps at 29 even in t.
* r1: pass; FAIL for `optimizer_without_lora`, `unfreeze_backbone`, `frozen_B`, and for a leaking lr-0 control. Frozen-state hash equals the plain model's hash.
* r2: pass (grad > 0 at weight 1, exactly 0.0 at weight 0); FAIL for `detach` and `weight_ignored`.
* i0 same-device (max abs 0.0) and off-device (rel-L2 <= 1e-3) forms, the 200-row-per-bin requirement; i1 passes when the mutated constant breaks i0 and FAILS when i0 is deliberately blind.
* training: loss finite, inline r1 at step 10 runs, saved file holds LoRA + head only, resume from step 3 equals the uninterrupted run, budget gate refuses over 8 GPU-h or with no smoke report.
* re-encode: `.f16` layout (.npy float16 `[N,160,D]`) equals the fp8 widening exactly; a trained arm differs from E0.
* read: on a synthetic work dir, ADD173's `train171` / `train173` load the arm's tokens through the path switch; paired contrast reads E1 over E0 with lower bound above 0; f1 reads FORGETS when E1 loses the speed channel; names and the verdict table (ENCODER-LEARNS-DISTANCE, -FORGETS, PARTIAL, NOT, EP-LIFTS, ROUTE) follow card sections 6 and 7.
* slim frames decode to the identical pixels as the full v2ep.

Not tested (stated): the real ADD173 read on real tokens (needs box-2 rows), the GPU path, real s/step and memory (the smoke on box 2 measures them), gradient checkpointing on the real encoder, `encdist_rows.py` (a thin call of `s2_box2.build()`, needs box 2's cache), the home layer of the chain beyond `--dry-run` (it printed the commands only; its three done-files from that dry run were deleted).

## Builder's choices (the card leaves these open)
1. Training rows: t >= 10 (the read's rows start there); per clip all such frames with a defined label (lead in range, or none) capped at 29 evenly in t; a clip qualifies if it has at least one lead row at t >= 10. Result: 1,200 clips, 34,800 rows, 63 % with a lead; scan reached position 2,901 of 4,427.
2. Batch = 8 clips x 4 rows (clip-grouped, so a step reads 8 frame files, not 32); a pure function of (seed, step) so a resume is exact.
3. EP: row i of a clip takes the label of row floor(i / n_j * n_d) of the clip d(j); d is one random cycle through all clips (rng 7), so no clip keeps its labels.
4. The loss of a micro-batch is divided by the whole batch's row and positive counts (exact accumulation); micro-batch = 8 frames (the builder's batch shape, AR-2 Amendment 3).
5. Weights are bf16 as the cache builder loaded them; the LoRA branch is fp32 (the module's design); the head is fp32. Training tokens are NOT quantised (card). Gradient checkpointing on by default (`--no-grad-ckpt` to turn off).
6. AdamW weight decay 0.01 on every trained tensor; warmup 100 steps linear, cosine to 0 over the 3,000 steps; the head init uses the global RNG seeded by the arm's seed, the LoRA A init the module's private generator.
7. Re-encode applies the adapters UNMERGED (the trained function) through the builder's route: batches of 8 (last padded), fp32 field to the CPU, the builder's `pool_field` 8 x 20, then fp8; stored widened to float16 in `DEP2_MID.f16` / `DEP2_FAR.f16` (exact).
8. `kX` is E0 only, read as the card's second i0 clause: E0's seed-0 delta within 0.01 of ADD173 stage 2's MID cell. ADD173's own `kX` (linear read vs ADD170's 146-clip cell) is not applicable to 292 clips and is not gating, as in ADD173 stage 2. The build controls kL2, kO2, kF (float32 form, as ADD173 stage 2 decided), kM2, kE2 are taken from ADD173's own build outputs.
9. f1: ridge on the read's own PCA-64 pooled features, 5 clip-disjoint folds, speed = `egoh[:,10]`, yaw rate = `egoh[:,32]`; paired clip bootstrap of the R^2 difference; FORGETS if the point difference is below -0.05 for either.
10. Contrast: full out-of-fold R^2 of the token read (EGO ridge + boosted residual) per read seed, same bootstrap resamples (`A1.boot_w`, B 2,000) for all arms.
11. Frames: shipped as slim files (the needed PNGs only, identical bytes); expected ~5 MB per training clip instead of 37 MB (ESTIMATED), about 8 GB in all instead of about 55 GB.
12. Not decided by the card and named as a blocker, not invented: where the 1,504 clips' v2ep frames come from. The production builder (`pod_build_b1_epcache.py`, recipe in `chain_v8f_lora_ar2.sh` `devbuild_cmd`) needs the staged raw roots of those clips; the dev box holds the staged roots only for the first 600 train clips and the eval 141. The home layer STOPs with that message if `v2ep_train` / `v2ep_read` are absent.

## How earlier box-2 jobs were shipped and launched (read from run_s2.sh, mk_v8f_job.py, waitjob.sh, chain_v8f_lora_ar2.sh)
Alias `ssh tanitad-box2` (BatchMode); lock `C:/Users/Admin/box2_ship/BOX2_BUSY.txt` taken with noclobber, renamed `BOX2_BUSY.<tag>_queue-end_<stamp>.txt` at the end; bundle shipped by `sftp`/`scp` with md5 checked on both sides, untarred with `tar -xf`; job = a CRLF `.cmd` (`call D:\tanitad\env.cmd`, `%RUNSAFE% "%PY%" -I script`) written with chr(92) backslashes and started by `powershell -NoProfile -File D:\tanitad\launch.ps1 -Job <cmd> -Log <log>`; polled by script for a marker line and a changed boot time; pulled md5-checked; the box-2 work dir deleted by literal path only after the pull is verified.

## Run recipe (NOT executed; the coordinator launches on the PI's go)
Preconditions: no `BOX2_BUSY.txt`; DINOv3-L in box 2's HF cache (the cache builder used it there); `D:` free space: slim frames ~8 GB + tokens 4 arms x ~2 GB float16 + work ~4 GB before the cached copies are deleted + LoRA files; **realised GPU time is checked before every GPU step against the 8 GPU-h stop**.
A. Dev box, labels (done): `encdist_clips.py --out out` (already run; TRAIN_ROWS.npz above).
B. Frames and bundle (dev box, CPU): build `v2ep_train` and `v2ep_read` under `C:/Users/Admin/wua_work/add175/` with the production builder for `out/FRAMES_NEEDED.txt` (1,200 clips) and `out/READ_CLIPS.txt` (304 clips) -- blocker 12; then `python -I make_bundle_add175.py` -> `C:/Users/Admin/wua_work/add175/encdist.tar` (+ .md5). The ADD173 tools it carries (`wua_a1.py`, `wua_a1_perm.py`, `probe169.py`, `train171.py`, `train173.py`, `s2_box2.py`) are copied unedited.
C. Ship and launch (home layer, one command, detached from model turns):
   `cd F:/TanitAD-scratch/v8proof/encdist && C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I box2_chain_add175.py home`
   (`--dry-run` prints every command, runs none). It: takes the lock (noclobber); packs and ships the slim frames (`scp -r`); ships the tar and checks its md5; writes `chain.cmd` and launches `D:\tanitad\encdist\code\box2_chain_add175.py box2` through `launch.ps1`; polls every 60 s for `STOP.txt`, `done/ALL.done` or a box reboot; pulls; releases the lock. Run it under `nohup`/background; its stdout is the log. Home done files: `C:/Users/Admin/wua_work/add175/done/`, home STOP: `.../add175/STOP.txt`.
D. Box-2 layer steps (all inside `D:\tanitad\encdist`, done files `done/<step>.done`, failure `STOP.txt`; rerun resumes):
   s3a_rows (ADD173 stage 2 rows, kM2, kE2; cached-token copies deleted after) -> s3b_i0_i1 (E0 re-encode vs the cache, same device, plus i1; STOP if either fails) -> s3c_selfcheck (r1, r2 on the real encoder) -> s4_smoke (50 steps; prints s/step, peak memory, forward s/frame; projected GPU-h = 3 x 3,000 x s/step + 4 x 6,361 rows x s/frame; **STOP if over 8**) -> s5_E0, s5_E1_s0, s5_EP_s0, s5_E1_s1 (each arm's `budget_gate` = realised + projected must stay <= 8 h; inline r1 at step 10; `--resume` makes an interrupted arm continue from its 250-step checkpoint) -> s6_reencode_E1_s0, _EP_s0, _E1_s1 -> `ALL.done`.
   Expected s/step comes from the smoke; the card's ESTIMATE is about 1/30 of the encoder passes of the AR-2 projection, so it is not quoted as a number here.
E. After the pull (home, CPU): for each arm in E0, E1_s0, E1_s1, EP_s0 (tokens at `.../pull/run_all/tokens/<arm>`):
   `python -I encdist_read.py read --arm <arm> --run <RUN> --work <WORK> --refs <REFS> --code <dirs of unedited ADD173 tools>` where WORK holds `ROWS2_*.npz`, `LAB2_*.npz` (pulled from box 2) and the tokens are at `<WORK>/../tokens/<arm>` (a path switch); REFS = `RESULT_ADD169.json`, `RESULT_ADD170.json`, `add164/{POOL-MID,EVAL-FAR}/a1/RESULT_A1_s0.json`, `add171/ARM_{MID,FAR}-DEP-8x20.json` as in ADD173 stage 2's bundle. Put `controls/i1.json`, `controls/selfcheck_r1r2.json`, `controls/TRAIN_CLIPS.json` (from `out/`) and `PULL2.json` in RUN, then `python -I encdist_read.py assemble --run <RUN> --work <WORK> --refs <REFS> --s2-result C:/Users/Admin/wua_work/add173/s2box2/RESULT_ADD173_S2.json`. Each read is a CPU job of the ADD173 kind (minutes to an hour each; gate max(5.5 GiB, need + 2 GB) under cgate; ADD173 stage 2's MID arm peaked above 8 GB).
F. Cleanup after md5-verifying the pull: delete `D:\tanitad\encdist` on box 2 by literal path, log (path, size); delete the dev-box `bundle`, slim and v2ep scratch under `C:/Users/Admin/wua_work/add175` once the LoRA files are banked.
G. Banking: the three LoRA + head files (`run/<arm>/lora_head_<arm>.pt`, tens of MB each) to HF `tanitad-v8proof-fork-bank` under `encdist/` with hub sha256 verified; never in git.

## FIX-I0 (coordinator, 2026-12-05, after i0 FAILED on box 2; disclosed)
* MEASURED (box 2, `run/tokens/E0/reencode.json`, `DIAG_I0.json`, `DIAG_I0B.json`): i0 FAIL, MID rel-L2 1.53e-3 / FAR 1.95e-3, max abs 0.25, frac equal 0.9991 / 0.9986, same device. 334 of 342 clips EXACT (max abs 0.0). All 23 differing rows of 6,361 are frames 96-99 of 100-frame episodes, i.e. the cache builder's final partial batch of 4; the re-encode padded that batch to 8. The GPU result of a frame depends on the batch SIZE, not on the other frames in it (every other row is exact under arbitrary grouping).
* Fix: `encdist_reencode.py` encodes rows in an episode's final partial batch at its true size (T mod 8, T from the cache file); all other rows unchanged. sha256 7d2a4428... (was the build's). Same function for every arm, so E0 and E1/EP stay comparable.
* Tests after the fix: 28 passed, 1 skipped (the real-weights CPU form, ENCDIST_REAL unset), `tests/test_add175.py` whole file.
* i0 is re-run with its committed bar unchanged (same device, max abs 0.0). The card is not edited.
* i0 re-run after FIX-I0 (box 2, 01:08Z): PASS, MID 5,625 and FAR 736 rows max abs 0.0, rel-L2 0.0, frac equal 1.0 (`run/tokens/E0/reencode.json`). i1 then FAILED because its clean leg still padded the final batch (FAR 200 rows rel-L2 3.7e-3); its mutant leg was caught (rel-L2 0.029). Fix: i1 uses the same `encode_clip_rows` as the re-encodes, sha256 da71f105...; tests 28 passed, 1 skipped. i1 re-run, bar unchanged.
* FIX-SMOKE-DEV (2026-12-05 01:3xZ): the s4 smoke stopped rc 1 (labels on the CPU, model on cuda): `smoke()` called `run_training` without `device=`, so it used the default "cpu" for the labels. The arms pass `device=a.device` (line 201). Fix: the smoke passes `device=device`. No other change.
* Smoke 1 (01:38Z, MEASURED): 3.59 s/step median, peak 1,187 MB, projected 9.15 GPU-h > 8 -> STOP as committed. Gradient checkpointing was on (the default). It changes cost only (recomputes the forward), not the loss, gradients or data, so the coordinator turns it off (`--no-grad-ckpt` on the smoke and the arms) and re-measures; the 8 GPU-h stop is unchanged and still decides.
* Smoke 2 (01:47Z, MEASURED, `--no-grad-ckpt`): 2.00 s/step median, peak 4,226 MB, projected 5.19 GPU-h <= 8 -> OK; the arms run (E1_s0, EP_s0, E1_s1), realised GPU time checked before each.
* Note ADD175_N1 (third encoder seed E1_s2, `PREREG_V8F_PROOF_ADD175_N1.md` sha256 81cd8f61..., PI "Third seed first"): chain ARMS += ("E1", 2) (box2_chain_add175.py 518c59e3...), `n1_assemble.py` (writes RESULT_ADD175_N1.json, restores RESULT_ADD175.json), job `n1.cmd`; ALL.done of row 253 set aside as ALL.done.row253. Launched on box 2 2026-12-05 ~08:55Z under the box-2 lock.

## N2 (note ADD175_N2, `PREREG_V8F_PROOF_ADD175_N2.md` sha256 7503bca7..., 2026-12-05): does E1's distance survive the 4 x 10 grid v8F trains on?
* Re-encode: `encdist_reencode4.py` (new file; `encdist_reencode.py` untouched). The ONLY change from the 8 x 20 route is the pool: the builder's `pool_field(f, 4, 10)` through `encode_clip_rows` (true-size final batch, FIX-I0), then fp8. Outputs `run/tokens/<arm>/DEP4_MID.f16`, `DEP4_FAR.f16` ([N, 40, 1024] float16 widening of fp8) and `reencode4.json`; the `DEP2_*` files are never written. i0-4x10 compares E0's rows with the cache's `pool4x10` (same device, max abs 0.0); i1-4x10 (`--i1`, runs BEFORE any re-encode and stops with rc 9 on failure) re-encodes the first 200 rows per bin clean (i0 must PASS) and with the mutation (8 x 20 fp8 tokens averaged 2 x 2 on the host; i0 must FAIL), -> `i1_4x10.json`.
* Read: `n2_read.py` re-points ADD173's `train171` / `train173` (unedited, through `encdist_read.setup`) at `../tokens/<arm>/DEP4_*.f16` with arms `MID-DEP-4x10` (40 tokens, LIN_REF `POOL-MID|DEP-4x10` of RESULT_ADD170) and `FAR-DEP-4x10` (LIN_REF `EVAL-FAR|DEP-4x10` of RESULT_ADD169). Per-arm outputs go to `run/read4/<arm>/` and `run/preds4/`; `assemble` writes `run/RESULT_ADD175_N2.json` and records the sha256 of RESULT_ADD175.json and RESULT_ADD175_N1.json before and after (exit 9 if they differ).
* N2 reading (code = `n2_read.reading`): a seed counts when its E1-minus-E0 lower bound is above 0 at BOTH read seeds (as in N1). N2-LOST < 2 counting seeds; N2-WEAKENS >= 2 counting seeds and, for all counting seeds, the 4 x 10 contrast below half of the same seed's 8 x 20 contrast (RESULT_ADD175_N1.json) at both read seeds; else N2-SURVIVES, unless f1 reads FORGETS on any E1 seed (reported as N2-FORGETS: the note's table has no row for it).
* Deviations / builder's choices (stated): (1) ADD171 banked no 4 x 10 arm, so train173's `beside` reference files are the 8 x 20 ADD171 ARM jsons copied under the 4 x 10 names to `run/ref171_n2/`; the `beside` numbers in `read4/*/ARM173_*.json` compare with ADD171's 8 x 20 cells and no verdict reads them. (2) r1 / r2 / d1 / ADD173-build controls are taken from RESULT_ADD175.json (nothing they test changes with the pool size); i0 / i1 are the 4 x 10 ones. (3) E0's read reproduction check is the arm's own kX (linear read against ADD170's `POOL-MID|DEP-4x10` cell) reported in the result; the 8 x 20 seed-0 reproduction check of row 253 does not apply to this grid.
* Run: `n2_chain.py` (resumable, done files `done_n2/`, realised GPU stop 1.5 h, writes `N2_DONE.txt` / `N2_STOP.txt`), launched by `n2.cmd` through `launch.ps1`, under the dev-box lock `C:/Users/Admin/box2_ship/BOX2_BUSY.txt`; watcher `watch_n2.sh`.
* Tests: `tests/test_add175_n2.py` (10: 4 x 10 route and layout on the tiny encoder with an independent reference, 8 x 20 files untouched, the mutation caught and a no-op mutant not caught, the host average, the three readings plus FORGETS, byte-identity of the earlier results through a synthetic assemble). Existing `tests/test_add175.py` baseline unchanged.
