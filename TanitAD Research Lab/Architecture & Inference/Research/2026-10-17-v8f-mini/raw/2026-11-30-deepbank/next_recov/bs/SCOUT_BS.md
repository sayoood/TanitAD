# SCOUT_BS: B-s, the along head's own supervised loss (build agent, 2026-12-10; CPU only, synthetic batches only, nothing trained, nothing staged)

Tree: `tree_bs/stack` (copy of `tree_l2b/stack`; `taniteval` read from `tree_l2b/taniteval` by PYTHONPATH). Only ONE source file changed (the trainer); the model file is untouched (`tree_bs/.../v8f_mini.py` sha256 = tree_l2b's). Hashes: `bs/TREE_BS_DIFF.json`.
All paths below under `F:/TanitAD-scratch/rollhist/deepbank/`. Evidence class for every number: MEASURED (artifact named) unless marked UNVERIFIED.

## 1. What the read's `dv` is (source)
* `next_recov/offset_replay.py:61`: `dp, dh, dv = M.pre_offsets(own pose at t0, st.frame_pose5, own_v=float(st.d["v"][t0]))`, recorded at the FINAL pre-roll re-base of the MODEL kind (`:56-57`), t0 = the window's NOW.
* `pre_offsets`, `read/..../lever3/read/inputs/build/v8f_t1_eval_reader_rule_rzgfhq.py:719-725` (the `BUILD` of the argv of record; path `F:/TanitAD-scratch/rollhist/lever3/read/inputs/build/`): `v = own_v; return ..., v - float(logged_pose[3])`.
  So **dv = own speed at NOW minus the LOGGED speed at the same route point (m/s)**; positive = the own state is faster than the logged human. Not a knot of a trajectory and not a frame-dependent quantity (a scalar speed).
* The secondary read uses it as `r = median|dv_hat| / median|dv|` (`PREREG_L2_BHD.md:61-62`); `dv_hat` is `along_head(h)` (`tree_l2b/.../v8f_mini.py:987-991`; the plan adds `dv_hat * t`, `:1018-1019`).
* Sign: the head must output **-dv**. The prereg already says "sign of mean dv_hat against the sign of -mean dv" (`PREREG_L2_BHD.md:90`).

## 2. The label dv_tgt
`dv_tgt = kin3_logged[:, 0] - kin3_own[:, 0]` = LOGGED speed at NOW minus the window's OWN speed at NOW = **-dv**, in m/s. Source:
* `v8f_mini_train.py:4059` (`asup_v = b["kin3"][:, 0].float().clone()`, taken BEFORE any stage, like `level_stage` `:2326-2331`): the logged v0. `kin3[:,0]` = v0 = `v[2j]` of the logged track (`v8f_mini_data.py:351-355`).
* After the stages the batch `b` the loss receives holds, on a swapped row, the bank record's own kin3: `v8f_dagger.py:618` (`new["kin3"][rows] = rec["kin3"]`), the own T1-kin state at the matched route point r' (the same state the read re-bases onto, `st.d["v"][t0]`). `along_sup_labels` (`v8f_mini_train.py:1849-1863`) = `v_logged - b_post["kin3"][:, 0]`.
* Both window kinds: **swap** rows = `dag.last["sel"]` (`v8f_dagger.py:818`), label = logged minus bank-own; **logged (unswapped) rows** = `kin3` unchanged, label exactly 0.0, in the mask only under `--along-sup-windows all`.
* Masked where absent: a non-finite label has `ok` False and dv_tgt 0.0 (never NaN).
* It does NOT use the speed_v1 label `gt` (the plan target): that profile is a rate-limited recovery, not the instantaneous speed gap the read measures. Equality with the read's dv is the brief's requirement (rule 4).
* UNVERIFIED (needs the real bank): that the bank's `kin3[:,0]` equals `st.d["v"][t0]` of the read to float tolerance. Same quantity by construction (the bank records the T1-kin own state; kin3 is rebuilt from it, `swap_rows` `:616-620`); a one-line check on the real bank belongs in the launch kit (section 7).
* **dv_tgt never enters a model input**: (1) the model file contains neither `along_sup` nor `dv_tgt` (test `test_c_the_label_never_enters_a_model_input`); (2) `asup_y/asup_ok` are loop locals passed to `AlongSup.add` AFTER `model.loss` has returned (`:4132`), never put in `b`; (3) the head's input is O's read `h` only (`v8f_mini.py:987-991`). The label reads `kin3` (a legitimate model input, read exactly as before) and the bank: labels may use ego and the logged future (PI ruling 2026-08-03). Test (3) proves an extra batch key changes the loss by exactly 0.0.

## 3. The patch (`tree_bs/stack/scripts/v8f_mini_train.py`, hop trace)
| hop | file:line |
|---|---|
| argparse `--w-along-sup` (float, default 0.0), `--along-sup-windows {swap,all}` (default swap) | `:220`, `:223`; `ALONG_SUP_WINDOWS` `:68` |
| G-DVB entries (every flag needs one) | `FLAG_CHECKS` `:141`; both also in `WM_ONLY_DEFAULT_DESTS` |
| namespace -> stage `AlongSup` (None at w = 0) | `make_along_sup` `:1907`; in `main` `:3808` |
| refusal: w > 0 needs `--along-head on`, `--dagger-p > 0`, `--dagger-mode swap`; refused with LoRA / wm-only / recover / t2-bank; a window kind beside w 0; a stage differing from the argv | `bad_along_sup` `:1913-1944`, called from `declared_vs_built` `:1955`, gate call `:3809` |
| levers in selfcheck.json and summary.json (only when w > 0: a flag-off record keeps its key set) | `:3917` |
| hook on `model.along_head` captures `dv_hat` with its graph | `AlongSup.attach` `:1881`, attached after every probe `:3990` |
| label from the logged kin3 (before stages) and the post-stage kin3 | `:4059`, `:4097` |
| the loss line: `total += w * masked_mean(smooth_l1(dv_hat, dv_tgt))`, own key `along_sup`; `along_sup_n` = rows carrying it | `AlongSup.add` `:1892`, call `:4132`, log `:4173` |
| backward | `:4136` `T["total"].backward()` |
Every other term is the model's own object (test `test_b_add_puts_w_times...`). The term backpropagates through `h` into O's trunk as well as the head (the plan loss does too); see the open choices.

## 4. MEASURED test table
(`bs/evidence/run_final.out`: 24 passed in 125 s on CPU = 11 new + 13 `test_v8f_along_head.py`; mutants in `bs/MUTANTS_RESULT_BS.txt`: control GREEN, 7 of 7 RED)
| test | result |
|---|---|
| a. w 0.0 + `--along-head on`, 3 steps, the same bank: the L2B tree's own trainer vs tree_bs: every logged number (total included), key set, levers keys | PASS, equal bit for bit (the `sec` field excluded) |
| b. every `along_head.*` parameter has a non-zero gradient from the new term alone; `head_o.2.*` and `prior.*` read exactly 0.0; an all-false mask gives term 0.0 and head gradient exactly 0 | PASS |
| b2. `add` puts `w x term` into the total, every other term is the model's object, a second `add` without a loss is refused | PASS |
| c. dv_tgt hand-computed on a synthetic window, swap and all kinds (incl. a NaN label -> ok False, y 0.0); on a REAL DAgger swap of the fixture bank it equals logged minus the bank record's own v0 | PASS |
| c2. the model file never sees the label; an extra batch key moves the loss by 0.0 | PASS |
| d. gate refusals (no head, no swap, `add` mode, window kind beside w 0, negative w, built != declared, no stage, LoRA) + the REAL trainer refuses `--w-along-sup 0.5` without the head and without a swap | PASS |
| e. end to end through `main` (swap and all windows): `along_sup` finite in every log line, `along_sup_n` > 0, `levers.along_sup` in summary and selfcheck, head's last layer left its zero init; `all` carries 16 of 16 rows | PASS |
| e2. a spy on the loop's own label call: on unswapped rows the logged speed captured before the stages equals the post-stage speed exactly; on swapped rows the label is logged minus own (added after the first mutant run left M7 uncaught) | PASS |
| mutants (`run_bs_mutants.py`, `MUTANTS_RESULT_BS.txt`): M1 delete the loss line, M2 zero the mask, M3 flip the sign, M4 drop the levers record, M5 hook not attached, M6 window kind ignored, M7 logged speed lost | control GREEN (11 passed); all 7 RED; trainer sha256 restored (== 53c953b9...) |
| f. `test_v8f_along_head.py` on tree_bs | 13 passed |

## 5. Magnitude, to set w
* Term at w = 1, synthetic batches, step 1-4 (`bs/evidence/e2e_swap_train_log.jsonl` / `e2e_all_train_log.jsonl`; w = 0.5 run, `along_sup` is the unweighted term): swap windows 0.69 - 2.58 (n = 2-8 of 16 rows), all windows 0.96 / 0.22; total 44-52 there. A synthetic bank is NOT the real distribution (reference only).
* The real distribution: the T9r read records (dose 0.5 control, aged, `next_recov/bhd/replay/REC_T9r_s0.npz` and `_s1`, 1,271 windows each, `dv` = own minus logged). dv_tgt = -dv: median |dv_tgt| 1.359 / 1.369 m/s, p90 4.35 / 4.16, mean dv_tgt +0.456 / +0.244. At dv_hat = 0 the mean smooth_l1 is **1.484 / 1.429** (median 0.86), MSE 6.9 / 6.6. These are EVAL-time (aged P30) gaps, not the training swap's gaps (UNVERIFIED as a training distribution; the training label is the bank's own state at r'). (`REC_BHD_s0.npz` was a 32-window partial of the running read and is not used.)
* The training loss keys, `C:/Users/Admin/lever3/runs/BHD_s0/train/train_log.jsonl`, last 50 lines (steps 550-3000; `bs/evidence/magn.json`): total 22.7 at step 3000 (mean over the 50 lines 50.2), ckpt 0.79, goal 0.09, lat 0.14, **lon 0.88**, cons 0.14, **ade 3.38**, fde 9.09, acc 0.54, wm 184, grad_norm 80 (mean). Swap share per log interval 1285 / 3194 = **40.2 %** (dose 0.5; 1319 label-replaced at step 3000).
* So at w = 1 the term starts ~1.45 on the swapped rows: about 6 % of the total (22.7 at step 3000, ~3 % of the early mean), and about 0.4x of ADE. Since the term is the masked MEAN over the swapped rows, it does not shrink with the swap share; its gradient share on the batch does not either (all of it lands on the head and the trunk's h).

## 6. Open design choices and recommendation
1. **w**: the unit is m/s of speed error, the plan terms are metres. The head must go from ~0.01 m/s (silent, L2B read) to ~1.3 m/s. Recommend **w = 1.0**: the term (~1.45 at dv_hat 0, falling toward ~0.3 when the head fits) is O(ADE), so it is not swamped by wm = 184 or the plan terms, and its effect on the plan is bounded (dv_hat * t is the shift; smooth_l1 caps the gradient at 1 per row beyond 1 m/s). A smaller w (0.1-0.3) is a plausible fallback if the trunk's O quality (ADE/lon) moves; the MM can choose one arm of the card at w = 1 with the T9-dose control (B-hd). UNVERIFIED: the right w; no GPU arm has run.
2. **windows**: recommend **swap** (default). Only swapped rows have a gap; `all` adds ~60 % unswapped rows with label exactly 0.0, which teaches "stay silent whenever the own speed equals the logged one" and is the same as an inference-time prior to stay silent: with a head input of vision only (O's read h) the head must tell a swapped own state from a logged one from `h`; the zero rows give the contrast for that. Without them the head sees only swapped rows in the loss and a head that outputs a constant -0.3 m/s (the mean) on every row is a degenerate fit that the plan loss would then have to cancel on the unswapped rows. This is a real argument for `all`; recommended arm: B-s at `swap` first (the brief's default, tests green on both), and `all` as the first follow-up if dv_hat is a constant offset. Both run end to end; one flag.
3. Head-only vs trunk gradient: the term trains the shared trunk (O's read) as well. A `h.detach()` variant would train only `along_head.*`; not built (the head's input then cannot adapt, so the head might stay unable to read the gap). Flag for the MM.
4. smooth_l1 beta = 1.0 m/s (torch default): L2 below 1 m/s, L1 above; |dv_tgt| p90 ~4 m/s so most gap rows are in the L1 regime.
5. Under `--dagger-label speed_v1` the plan target of a swapped row is a rate-limited RECOVERY profile (not a constant-speed shift by dv_hat): the head's shift `dv_hat * t` over 6 s is a different shape. The label equals the read's dv by design; whether the plan loss and this term fight (the plan loss pulls the swapped plan toward the speed_v1 profile, the term toward -dv) is measured only by the GPU arm.

## 7. What the launch kit must add (not done here)
* G-DVB: the kit's checker needs an entry for BOTH flags (`FLAG_CHECKS` already has `alongsup:w_along_sup` / `alongsup:along_sup_windows`; the kit's own declared-vs-built list must carry the same, and the argv must NAME both flags: a default of 0.0 is how a wired mechanism silently does nothing). `launch_gate.py` was not touched (read only).
* The GPU smoke (G-LIVE) probe extended with the term: on the real bank batch, w > 0 reads `along_sup` finite and > 0, `along_head.2.weight` gradient non-zero from the term alone, a zero mask reads exactly 0.0 (the tests above on synthetic data are the template: `test_b_*`). A post-training zero-gradient gate on `along_head.*` (Adam state present) is the standing rule for this defect class.
* One real-bank check: bank `kin3[:,0]` equals the bank pose speed of the same record (the read's `st.d["v"][t0]`) to float tolerance.
* The kit's pinned-file list changes (the trainer sha256 changes; `pin edit moves profile fingerprints`): re-run the launch_gate tests.
* A new trainer sha256 and a new test file go to the lander; the tests expect `L2B_TANITEVAL` (default path above) and `tree_l2b/stack/scripts/v8f_mini_train.py` for test (a) (it skips when the L2B trainer is absent).
