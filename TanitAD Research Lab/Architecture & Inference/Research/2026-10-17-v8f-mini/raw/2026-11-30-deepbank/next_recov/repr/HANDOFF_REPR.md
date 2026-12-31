# HANDOFF_REPR (H-ST-OFFSETREPR-1 build) -- written 2026-12-03 21:42 local (dev-box clock)

State
* Feature point: `stack/tanitad/models/v8f_mini.py:990-992` (tree `F:/TanitAD-scratch/rollhist/read/tree`): the INPUT of `V8FMini.head_o`,
  `h = read_o(cond, sc, pad).flatten(1)`, shape [B, 1024] (n_q 4 x d 256). The O head reads no other tensor. Hook: forward-pre-hook on head_o, registered on the class at the final model re-base.
* Smoke (3 clips, 27 windows) DONE: keys all in REC_T6_s0; own/logged/gt/dpos equal to REC_T6_s0 to 4e-5 / 0 / 0 / 2e-5 (batch-size float noise); features finite, [27, 1024].
* Probe `repr_probe.py` built; selftest v0 (features at 10x the real scale) read BLOCKED on C2 (0.867 < 0.90, planted signal diluted), so the synthetic scale was set to the real column scale
  (sd ~0.18) and BOTH selftests were relaunched (detached): `selftest/SELFTEST_carries.json`, `selftest/SELFTEST_blind.json` (stdout `selftest/st_*.out`). Each takes ~25 min (about 95 HGB fits). Expected: carries -> REPR-CARRIES, blind -> REPR-BLIND.
* Real replays NOT started: the memory gate (two readings 60 s apart >= 12.5 GiB free commit) never opened in 46 min (free commit read 5-8 GiB). The runner is ALIVE and waiting
  (python PIDs 49168 / 56540, `repr_run.py`, log `run_repr.out`); it runs T6_s0 then T6_s1 (about 10-14 min each, kill guard < 1.0 GiB, 6 retries 600 s apart). Records land in `repr/REPR_T6_s{0,1}.npz`.

Next command (after `run_repr.out` ends with `ZZ REPLAYS DONE ZZ` and both REPR_T6_s*.npz hold 1271 windows)
```
cd F:/TanitAD-scratch/rollhist/deepbank/next_recov/repr
C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I repr_probe.py --rec REPR_T6_s0.npz REPR_T6_s1.npz --banked ../replay/REC_T6_s0.npz ../replay/REC_T6_s1.npz --out RESULT_REPR_PROBE_T6.json --arm-label T6
```
(about 25-40 min of CPU; start it only with free commit >= 3 GiB; CUDA_VISIBLE_DEVICES=-1.) Then write `ROW_DRAFT.md` from the JSON (name, M with CI, e_y, e_x, M / 0.767, controls, the card's scope sentence).

If the runner died: relaunch `repr_run.py T6_s0=<stage>/I10T6_RR50E1P30_s0/argv.txt T6_s1=<stage>/I10T6_RR50E1P30_s1/argv.txt` (stage = `F:/TanitAD-scratch/rollhist/deepbank/read/work/stage`).
T7 (argvs exist only after training): `repr_run.py T7_s0=<argv> T7_s1=<argv>`, then `repr_probe.py --rec REPR_T7_s0.npz REPR_T7_s1.npz --keys-from ../replay/REC_T6_s0.npz ../replay/REC_T6_s1.npz --out RESULT_REPR_PROBE_T7.json --arm-label T7`.

Design notes to carry into the read (none changes a card bar)
* The card pools both seeds (2,542 windows, features of two different networks in one regressor); the per-model fits are written beside (`per_model_beside`) and name nothing. If pooled and per-model disagree, say so.
* C2's planted column is the feature column with the largest spread (the card says "one column"). C1 permutes train and test targets separately inside each fold. If M >= 0.20 but its lower CI is not above C1's upper CI the probe prints UNNAMED (the card gives no name there).
* C3 for T7 has no banked record: it checks the window keys equal the T6 records and reports no Pearson.
* No deletions made. Own temp left: `repr/out_T6_s0_smoke/` (small), `repr/smoke/`.

## UPDATE after PREREG_REPR_PROBE_AM1.md (supersedes the pooled-regressor notes above)
* repr_probe.py now implements AM1: M and C1/C2/C4 fit per network (PCA-64 + HGB in 5-fold GroupKFold by clip per seed), OOF predictions concatenated, R2 pooled, clip bootstrap over both seeds' windows.
  C2 plants z-scored e_psi in each network's largest-sd column before its PCA. Name REPR-UNRESOLVED (counts as BLIND) when M >= 0.20 and M's lower CI <= C1's upper CI.
  Beside: `per_seed_beside` (R2 + CI), `per_seed_sides` / `seeds_straddle_boundary`, `old_single_regressor_beside`, Ridge per network.
* Synthetic set is now two networks with different random bases. Old selftests killed (own PIDs 59864/28956/52192/15704); relaunched detached: carries PID 79076, blind PID 66088
  -> selftest/SELFTEST_carries.json, SELFTEST_blind.json (stdout st_*.out, stderr st_*.err). Expected REPR-CARRIES / REPR-BLIND. NOT yet read.
* Replay runner unchanged and still waiting on memory (PIDs 49168/56540). Real probe command is the same as above (it now applies AM1).
