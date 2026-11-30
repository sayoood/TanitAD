# LEVER3 MM handoff (2026-11-28 ~14:50Z)

Card `PREREG_V8F_LEVER3.md` FROZEN sha256 4c019b01... (PI "Yes, build and run", 2026-11-28).

## Running (detached, WMI CreateFlags 0x08000200)
* `build/run_tenk.cmd` -> `l3_build.py tenk --prefetch 2`, tars staged on `E:/TanitAD-scratch/lever3/dl`, clips to `C:/Users/Admin/lever3/cache_union/train/clips`. Log `build/tenk.log`; per shard `build/state_tenk/<shard>.done.json`; end: `state_tenk/TENK.done` + `build/tenk.rc`. Pace about 10 MB/s in total, so it ends around 20:30Z. Resumable per shard: relaunch the same .cmd.
* `build/run_corpus.cmd` -> `l3_build.py corpus` from `F:/TanitAD-scratch/speedread/cache/train/clips` (read-only, not ours). End: `state_corpus/CORPUS.done` + `build/corpus.rc`. Resumable per clip.
* A session waiter (`build/wait_build.sh`) exits when both rc files exist.

## Done and verified
* SHARDS.json: 42 tars, 208,760,043,520 B, hub LFS sha256 each. The tenk job checks each tar's sha and deletes it after its repack (logged in `DELETIONS.log`).
* Control b1, per clip, in `repack_bytes` (the self-test catches a planted byte, a dtype change and a missing key).
* p10: `E:/Projects/TanitAD-artifacts/sfresh_inputs/inputs/p10/p10_prior.pt` (14a062a9). Equal bitwise to the prior inside UE_s0/A, UE_s1/A and UE_s2/A (`p10id/*.json`, b5).
* Init checkpoints `C:/Users/Admin/lever3/init/UE_s{0,1}/A/ckpt_last.pt`, hub sha verified (2fd4b747, f13df8ce).
* Labels inputs: `labels/in/corpus/` (lead d4336a44, speed bab41adf, v9 83e30bd3 + manifest.json 7faeec88; first three from box 2 read-only) and `labels/in/tenk/labels/` (hub sha verified).
* Lean merge tool `build/dscale10k_merge_lean.py` (d13538e1, from 89d40399 by `mk_merge_lean.py`; it changes memory use only). The union v9 npz it wrote is md5 9881b170 / sha256 c630dab0: control b2 for v9 PASSES (byte-identical to the pod's). The first run stopped because the corpus v9 needs its `.manifest.json` beside it (now copied).
* Tree: `C:/Users/Admin/lever3/tree_cdb` = git archive 97fe0a56 stack+taniteval (RH's tree_cdb).

## Update ~15:25Z
* **The card of record is v2:** `PREREG_V8F_LEVER3_V2.md`, sha256 707c5225. v1's b2 FAILED for native_tracks_union.pt: its sha differs from the pod's at equal size, because torch.save writes a machine-dependent serialization_id (`build/TRACKS_RESAVE_PROBE2.json`). v2 checks that file by content (`build/tracks_content_check.py`; PASS, `build/B2_TRACKS_CONTENT.json`).
* **Labels done in `C:/Users/Admin/lever3/merged`:** v9 9881b170, lead 73693175, speed fd808a26, all equal to the pod's; tracks content-equal.
* **The corpus repack is DONE** (4,512 clips, `state_corpus/CORPUS.done`). The 10k part is at 7 of 42 shards at about 7.3 min per shard, with an ETA near 19:20Z.

## Next, in order
1. (done) Labels re-merged; b2 read as above.
2. After both repacks: `python -I build/l3_manifest.py` writes `cache_union/train/manifest.jsonl` + meta.json and `build/MANIFEST_RECORD.json`. It must PASS, with 14,512 rows and 0 n_frames mismatches.
3. Kit agent (Sonnet, running): `lever3/kit/` holds b3, the bank kit, the gate kit, arm_run and l3_chain. It reports back with REPORT.md / HANDOFF.md.
4. Then: banks s0 and s1 (CPU), mints, then the D3K_s0, D9K_s0, D3K_s1 and D9K_s1 arms under the GPU lock. Next, an amendment naming the eval cache sha before any rollout, then the reads.
5. Delete at the end, by literal path: `labels/in/corpus/v9_labels_train.npz` (a copy of strat1's), `E:/TanitAD-scratch/lever3/dl` (empty after the build), and `PREREG_V8F_LEVER3_DRAFT.md`.

## Update 2026-11-28 ~23:10Z
* **Cache root is E:** (AM2 1b6af165): `E:/TanitAD-scratch/lever3/cache_union/train/clips`, 14,512 clips. The tenk job ended rc 0 at 21:06Z ("TENK ALL DONE 10000 clips"). The move of 9,618 clips from C: ended with 0 bad (`build/move_record.json`). The E: download staging (5,242,885,309 B) and the empty C: cache dir were deleted (logged in DELETIONS.log).
* **Manifest:** `build/l3_manifest.py` is running (started 22:55Z, ~2,000 clips per 4.5 min). It must PASS: `build/MANIFEST_RECORD.json`, 14,512 rows, 0 n_frames mismatches.
* **AM3 frozen** (`PREREG_V8F_LEVER3_V2_AM3.md`, sha256 11122f83): the seven read inputs by sha256. Row 206's runs read `D:/tanitad/cache` on box 2. The dev-box eval cache is equal on all 141 clips (`build/EVAL_CACHE_IDENTITY.json` PASS, clip digest 48113048). The tracks, grid and join files are equal too. The pre-roll grid was copied from box 2 to `read_inputs/grid_p30.json` (0a59f173).
* **Chain launcher written:** `kit/l3_chain_loop.py` + `kit/run_chain.cmd`. It runs l3_chain.py and retries a bank refused for free commit every 10 min, for up to 36 h. It exits 10 at the first gate step (mint next). Markers: `C:/Users/Admin/lever3/done_l3/LOOP.rc`, `chain.log`, and `C:/Users/Admin/lever3/done_l3_loop.rc`.
* **A read-package agent (Sonnet) is running.** It builds `lever3/read/`: AM3 input check, rollout argv (H_RQ50KE1 form fresh, ADD143 aged form), readers and a dry run gated on free commit >= 12 GB.
* **Next:** manifest PASS -> launch run_chain.cmd via WMI -> banks (~5.5 h each, ESTIMATED) -> exit 10 -> `l3_chk.py prep|mint` for each arm (C-MERGE needs ~8 GB free commit, DS10K_TMP) -> `l3_gpu_smoke.py` under the GPU lock -> relaunch run_chain.cmd for the arms.
* **2026-11-28 23:31Z:** manifest PASS (14,512 rows, 0 bad, 0 n_frames mismatches; manifest sha256 86024091, `build/MANIFEST_RECORD.json`). The chain launched detached (WMI pid 24344), step join running. The pre-AM2 `.before_cacheE` backups (5 files) were deleted: each equals its landed blob. Hold `hold_lever3_b` (28 new, 2 append, 6 rewrite) is landing. The mirror's local ref was fast-forwarded by CAS e5194ea4 -> 97e4c938 (the remote tip, a descendant).

## Update 2026-11-28 23:56Z: bank memory
* **Bank s0 started 4 shards at 23:42Z, and each held 3.46-3.49 GB private** (MEASURED at 9 min), not the 1.7 GiB per shard of the 20-clip estimate. Free commit fell to 0.7 GB at 23:51Z. The MM killed shards 2 and 3 (own processes, taskkill /T: PIDs 69392 and 34272 with their children). Free commit went back to 8.4 GB. Shards 0 and 1 keep running (ESTIMATED end ~05:10Z).
* **`kit/bank_gen.py` patched:** `--max-par 2` (default) and `--commit-per-shard-gib 3.6`. Each shard start waits until free commit >= 5.1 GiB, and the shard argv and count are unchanged. Simulation `kit/sim_bank_sched.py` PASS: at most 2 running, finished shards skipped, a low reading delays a start.
* **The running bank_gen keeps the old code.** It will report shards 2 and 3 failed, and the loop will exit 1 at bank_s0. A one-shot detached waiter `kit/relaunch_after_s0.py` (log `C:/Users/Admin/lever3/done_l3/relaunch_after_s0.log`) then relaunches the chain, and only if shards 0 and 1 are complete and exactly 2 and 3 failed. Otherwise it writes `done_l3/RELAUNCH_NOT_DONE.txt`.
* **New ETA (ESTIMATED from 0.080 s/window/shard):** bank s0 shards 2+3 ~05:15-10:45Z, bank s1 in two waves ~10:45Z-21:45Z on 11-29, then the mints.
* **Read package pass 2 is done** (agent hand-back, 58 passed, 3 skipped). It built the aged engine (`read/l3_aged.py`, copies of the fork's readers in `read/ref/`), STRATEGIC at 30/50/80 m, the C5 age-cost pairs, and the RH dumps (`read/rh_dumps/`, 614 files, sha256 equal to box 2's: `read/rh_dumps_BOX2_VERIFY.json`).
* **Not run** because free commit was below 12 GB: `read/plumb_rh.py` (RH as both arms, must read 0) and the 3 skipped engine tests. Run them when free commit is >= 12 GB (after the banks): `pytest -q test_l3_read.py` (the whole file) and `python -I read/plumb_rh.py`.

## Update 2026-11-29 05:05Z: bank s0 done, smoke gap found and fixed, hold C
* **Bank s0 shards 0+1 ended 02:21Z** (wall 9,580 s, MEASURED 0.039 s/window/shard: twice as fast as the estimate). The waiter relaunched the chain at 02:23Z (`done_l3/relaunch_after_s0.log`), and the patched bank_gen ran shards 2+3 two at a time. Shard 2 ended rc 0 at 04:59Z; shard 3 was ending at 05:01Z.
* **Per-shard memory is 4.33-4.37 GB near the end** (3.46 at 9 min). `kit/bank_gen.py`: the default is now 4.4 GiB, the precheck needs one shard + 1.5, and a shed valve was added. With 2+ shards running, free commit < 1.5 GiB kills the youngest shard and re-queues it, with no start for 30 min. `kit/sim_bank_sched.py` A+B PASS.
* **The box is crowded by other sessions** (05:01Z): safehead dump 5.5 GB (it holds the GPU lock), 3x wua_train_a1 at 2.3 GB, rulefc build_store 1.6 GB. Free commit read 0.37 GiB at 05:00:51Z. Bank s1 will likely run one shard at a time: ESTIMATED 4 x 2.6 h, so it ends ~15:30Z.
* **The GPU smoke found a real launch blocker before any arm ran:** the trainer's K-B3 reads `DAGGER_EVAL_GRID` (`v8f_mini_train.py:52-54,557`), which lives outside stack/taniteval, so the tree lacked it. The pod hit the same gap on 11-21 (ROLLHIST AM4). **AM4 frozen** (`PREREG_V8F_LEVER3_V2_AM4.md`, sha256 96eda506): the file was added from commit 97fe0a56's own blob c489b553 (sha256 659c3b65 = AM3's grid). `kit/l3_tree_prep.py` now expects that path: OK 3,408/3,408 (`kit/tree_ok.json`, prior `tree_ok.json.before_am4`).
* **The dry root's 20-clip cache was gone** (its junction pointed at the deleted b3/repack). `kit/dry_slice_rebuild.py` copied the 20 clips from the union cache, md5-checked against the manifest (`kit/DRY_SLICE_REBUILD.json`, 87,002,484 B), into `C:/Users/Admin/lever3_dry/slice_cache`.
* **GPU smoke:** `kit/smoke_guarded.py` (detached via `kit/launch_smoke_wmi.py`) waits up to 12 h for the lock to be free and free commit >= 5 GiB. It kills itself below 2 GiB, before the bank's 1.5 GiB valve. Record: `C:/Users/Admin/lever3_dry/runs/D3K_s0/gpu_smoke/SMOKE_GUARD.json`.
* **Hold C** (56 new, 1 append, 3 rewrite: bank_gen, l3_tree_prep, tree_ok): the first try stopped on one dropped number (the old 1.7 GiB default). It is kept in the docstring as history, and the hold was rebuilt and is re-landing.
* **Next:** loop exit 10 after bank s1 -> `l3_chk.py prep|mint` per arm (the mint's G-DAGGER needs each arm's own selfcheck: that is the trainer `--selfcheck-only` run, which the K-B3 fix unblocks) -> arms.
* **Gate input still to produce, per arm (found 05:05Z):** the mint reads `runs/ARM/selfcheck/selfcheck.json`, the trainer's `--selfcheck-only` record of the arm's real stage-B argv with its real bank (G-DAGGER). No kit step writes it on the dev box: the dry mint read G-DAGGER FAIL for exactly this reason. Route: the same rh_selfcheck path as `l3_gpu_smoke.py`, on the real root under the GPU lock, written to `runs/ARM/selfcheck/`. Wait for the dry smoke's output layout (`gpu_smoke/sc/`) before wiring it.
* **05:08Z, the real seed-0 selfcheck replaces the dry smoke.** The dry smoke passed the grid check after AM4 and then stopped on K-B3: the trainer refuses any PARTIAL bank (`v8f_dagger.py:330`; the trainer never passes allow_partial). A 20-clip dry bank can therefore never pass, by design.
  * The batch-64 check is now the real G-DAGGER selfcheck. `kit/render_s0_early.py` rendered `runs/D3K_s0/argv.json` (sha256 aa9fc35e) and `runs/D9K_s0/argv.json` (45c8926d) with bank s0's sha, using the chain's own calls (`kit/RENDER_S0_EARLY.json`). Recheck both shas after the chain's render step.
  * `l3_gpu_smoke.py --sc-dir` writes the trainer's selfcheck to `runs/ARM/selfcheck/` (the mint's input). D3K_s0 is running under the guard: record `C:/Users/Admin/lever3/runs/D3K_s0/gpu_smoke/SMOKE_GUARD.json`.
* **05:10Z D3K_s0 selfcheck PASS** (`runs/D3K_s0/selfcheck/selfcheck.json`; smoke record `runs/D3K_s0/gpu_smoke_selfcheck/`). declared_vs_built PASS, dagger_probe and acc_probe pass. K-B2: ckpt 2fd4b747 = init. K-B3: 14,512 bank clips = train clips, 0 eval overlap, eval sources grid 141 + bank header 141. Wall 105 s; min free commit 3.04 GiB (from 8.77), so it took about 5.7 GiB of commit.
* **But the selfcheck cannot answer the card's batch-64 GPU item:** its probes run on the CPU (`live_check(model.cpu(), ...)`, v8f_mini_train.py ~3368-3371), and the MEASURED GPU peak was 64 MiB. Card section 3 item 6 commits "a GPU-memory smoke on the RTX 4060 at batch 64".
  * `kit/l3_gpu_step_smoke.py` runs the TRAINER in-process on the arm's argv with only `--out` (scratch, deleted and logged), `--steps 6` and `--fit-join` dropped. Dropping it means the existing join is loaded instead of rewriting `merged/join_union.npz`, which bank s1 reads.
  * It is running under the guard (`--script l3_gpu_step_smoke.py`). Record: `runs/D3K_s0/gpu_smoke/GPU_SMOKE.json`.
* ⚠ **The arm argv carries `--fit-join`:** each arm rebuilds the join from the 2 GB v9 union and rewrites `merged/join_union.npz` at start (v8f_mini_train.py:3103-3111). The arms therefore must not run while a bank generator reads that file: keep the chain's order (arms after both banks).
* **05:14Z, the GPU step smoke was killed by its guard** (free commit 0.56 GiB at 108 s; record `runs/D3K_s0/gpu_smoke/SMOKE_GUARD.json`, trace `smoke_memtrace.txt`). Trace: 9.84 -> 3.5 GiB in 24 s (model + bank load, as the selfcheck's ~5.7), ~3 GiB for 80 s, then a 2 GiB drop in 2 s at 108 s (likely the first GPU step). The batch-64 VRAM question is still OPEN; no OOM was seen.
  * ⚠ On Windows the NVIDIA sysmem fallback can spill VRAM into system memory instead of raising OOM. So read `peak_reserved_mib` against `total_mib` (7,107 MiB free at start): a peak above it means it does NOT fit.
  * Guard bug fixed: the lock names the INTERPRETER pid (a child of the venv launcher), so the kill left this smoke's own lock behind (pid 59932 dead). It was removed by literal path and logged. The guard now matches the job name and requires the named pid dead, tested on a live and a dead pid. It also keeps a killed scratch's small logs before deleting the scratch.
  * Bank s1 runs 2 shards (shard 0 started 05:03:20Z, shard 1 at 14.3 GiB free). ESTIMATED end ~10:25Z (2 waves x 2.6 h + merge).
* **After the loop exits 10 (banks done), in order:**
  1. Check `runs/D3K_s0/argv.json` and `runs/D9K_s0/argv.json` still equal `kit/RENDER_S0_EARLY.json` (aa9fc35e / 45c8926d). The D3K_s0 selfcheck is bound to that argv.
  2. GPU step smoke, D3K_s0: `python -I kit/launch_smoke_wmi.py D3K_s0 C:/Users/Admin/lever3 --script l3_gpu_step_smoke.py --timeout-s 3600`. It needs ~8 GiB free commit with no bank running. PASS means peak_reserved < VRAM. OOM or a peak above VRAM means LEVER3-BLOCKED: report to the PI, batch unchanged.
  3. Selfchecks for D9K_s0, D3K_s1, D9K_s1: `launch_smoke_wmi.py ARM C:/Users/Admin/lever3 --sc-dir C:/Users/Admin/lever3/runs/ARM/selfcheck` (~2 min, ~5.7 GiB each). Move each `gpu_smoke` to `gpu_smoke_selfcheck` before the step smoke of that arm, if one is run.
  4. `l3_chk.py mint ARM` for the 4 arms (C-MERGE ~8 GiB, DS10K_TMP). Then relaunch `kit/run_chain.cmd` via `kit/launch_chain_wmi.py` -> the arms (each rebuilds the join at start: `--fit-join`).

## 2026-11-29 08:10Z -- bank s1 shard 1 SHED
- ~08:04Z: free commit fell to 1.0 GiB (other sessions jobs; 2 shards running), the valve killed shard 1 at 181,600/246,266 windows (74 %). Shards write only at the end, so shard 1 restarts from zero; no start before ~08:34Z.
- shard 0: 184,000/246,239 at 08:03Z, ~17.5 windows/s (s0 ran ~26) -> ends ~09:02Z. Each shard ~3.9 h at this pace; order 1, 2, then 3 -> bank s1 ESTIMATED ~16:30-17:00Z if no further shed.
- waiter re-armed: fires on loop rc change, a SECOND SHED line, REFUSED or rc=[1-9].
- next steps unchanged (argv check, GPU step smoke, 3 selfchecks, 4 mints, chain relaunch).

- 2026-11-29 09:35Z: shard 0 rc=0 (492,478 records, 09:03Z). shard 1 restarted ~08:59Z (~18.7 windows/s -> ~12:30Z). shard 2 started ~09:05Z, SHED ~09:15Z after ~10 min (cheap). Free commit 0.67-1.64 GiB with ONE shard running: the box is full (safehead_train 4.9 GB, launch_studio 3.1 GB, validate_read_drive_injection 2.5 GB, test_vdt 2.2 GB, ...). Bank s1 ESTIMATED 16:30Z if a second shard fits, ~19:30Z if shards run one at a time. Waiter bo80ugcg7: loop rc change, REFUSED, rc=[1-9]. Hold D LANDED ed2ac19e (step smoke, guard lock fix, early render).

## 2026-11-29 21:25Z -- bank s1 DONE; post-bank sequence running
- bank s1: 1,970,096 records, sha256 0692e1acecdce5fa61e3e0644000147b82171421b6eef7d991ebf6d4f1dbfad4, coverage 0.7987, RH-PILOT-CHECK and L3-BANK-CHECK PASS, total wall 58,464 s (ended 21:17Z). Chain render + verify_b4 PASS for all 4 arms; loop exit 10 at gate_D3K_s0 (no token) as planned.
- seed-0 argv unchanged vs RENDER_S0_EARLY.json: D3K_s0 aa9fc35e, D9K_s0 45c8926d. D3K_s1 cc28075f, D9K_s1 2399c3a6.
- kit/post_bank_seq.py launched detached 21:22Z (kit/launch_seq_wmi.py): 1 step smoke D3K_s0 (start >= 11.5 GiB free commit, kill < 1.5; FIT = PASS and peak_reserved <= free_before) -> 2 selfchecks D9K_s0, D3K_s1, D9K_s1 -> 3 mints (each at >= 10 GiB) -> 4 chain relaunch. Stops at first failure. Record ROOT/POST_BANK_SEQ.json, ROOT/POST_BANK_SEQ.done.
- the earlier killed step smoke record kept under runs/D3K_s0/gpu_smoke_step_killed1.
- at 21:22Z the GPU lock was held by another session (refe-ens-ens_ens1, since 19:49Z) and free commit was 7.6 GiB: the smoke waits (lock-wait 12 h).
- keep kit/tmp_cmerge until the arms finish (the mint and run steps set DS10K_TMP there).

## 2026-11-29 22:55Z -- gate PASSED for all four arms; chain running, D3K_s0 waits for the GPU lock
- post_bank_seq.py ended CHAIN_LAUNCHED 22:44:48Z (ROOT/POST_BANK_SEQ.json, banked as POST_BANK_SEQ_20261129.json).
- batch-64 step smoke D3K_s0 (6 trainer steps, real argv minus --fit-join/--out/--steps): PASS, FIT. RTX 4060 free_before 7,107 MiB of 8,187; peak_alloc 860 MiB, peak_reserved 1,162 MiB; trainer 6.46 s for 6 steps. MEASURED, GPU_STEP_SMOKE_D3K_s0.json.
- selfchecks D9K_s0, D3K_s1, D9K_s1: PASS on every field (declared_vs_built PASS, dagger and acc probes PASS).
- tokens minted by the gate checker for all four arms (runs/ARM/gate/gate_gatetok.json); each binds merged/join_union.npz at sha256 4d3d5169...a597.
- chain: gate_D3K_s0 PASS 22:44:48Z, arm_D3K_s0 started; arm_run.py waits up to 24 h for the GPU lock, held by another session (refe-ens-ens_ens1, re-taken 21:53Z). Arms run D3K_s0 (3,000 steps) -> D9K_s0 (9,000) -> D3K_s1 (3,000) -> D9K_s1 (9,000).
- --fit-join makes every arm's trainer rewrite merged/join_union.npz. np.savez stamps entries 1980-01-01 (MEASURED, numpy 2.5.1), and the arm's data flags, tree and code equal the chain's join build (code dated 11-21), so the bytes should stay at the gated sha256. Insurance copy: ROOT/keep/join_union.gated.npz (107,394,606 B, same sha256). Delete it once D9K_s1's token check has passed.
- waiter kit/watch_chain_join.sh: exits on a join rewrite with another sha256, on the chain rc file, on a dead chain, or at 48 h; matching rewrites go to ROOT/keep/JOIN_REWRITE_CHECK.txt.
- still to delete after the arms (own temp): C:/Users/Admin/lever3_dry (2.3 GB, via l3_dry_root.py remove), kit/study_tests_l3 (56 KB), labels/in/corpus/v9_labels_train.npz (252 MB; a re-mint would need it), kit/tmp_cmerge, ROOT/keep/.
- next after the chain: read package checks (pytest -q test_l3_read.py whole file, read/plumb_rh.py, RH_s0 dry run) at >= 12 GB free commit, then the four reads.

## 2026-11-30 06:20Z -- all four arms TRAINED; read sequence launched, waiting for memory
- chain DONE 04:56:02Z (LOOP exit 0). Each arm: TOKEN-OK, summary done, full budget. D3K_s0 3,000 steps 1,419 s; D9K_s0 9,000 steps 4,947 s; D3K_s1 3,000 steps 1,747 s; D9K_s1 9,000 steps 5,791 s (MEASURED, ARMS_TRAINED_20261130.json, with ckpt sha256s). Checkpoints only on C:/Users/Admin/lever3/runs/ARM/train/ckpt_last.pt (87 MB each): bank them (private HF or the repo LFS route) before any delete.
- every --fit-join rewrite of merged/join_union.npz (4 of 4) kept the gated sha256 4d3d5169 (ROOT/keep/JOIN_REWRITE_CHECK.txt). ROOT/keep/join_union.gated.npz can now go (own copy, logged when deleted).
- TEST DEFECT found and fixed: test_run_refuses_on_memory_guard_and_missing_checkpoint (read/test_l3_read.py) was written before the checkpoints existed; with them present it started a REAL full D3K_s0 fresh rollout with the AM3 re-hash patched off. Killed at 2,144/2,399 of its first phase (~3 items/s on CPU); output deleted (inadmissible). The test now patches ckpt_of to a path that cannot exist and blocks subprocess.run; mutant without the ckpt_of patch goes RED at the block, fixed passes.
- read/read_seq.py launched detached 06:12Z (read/launch_read_seq_wmi.py): pytest whole file (no skip allowed) -> plumb_rh.py -> 8 rollouts (aged first; kill below 1.0 GiB free commit, partial deleted, retry, 3 kills max) -> stage -> aged read -> frozen readers -> decide per age. Each step waits for >= 12.5 GiB free commit (12 h max). At 06:15Z free commit was 6.15 GiB (other sessions' jobs), so it waits. Record read/READ_SEQ.json, done file read/READ_SEQ.done. Waiter read/watch_read_seq.sh.
- after READS_DONE: apply the section-6 names from read/RESULT_AGED.json (primary aged D9K - D3K, TACTICAL ade_tac_m, floor = D3K seed spread) and read/RESULT_FRESH_DECIDE.json / RESULT_AGED_DECIDE.json; check work/plumb_read fresh outputs read 0 too; four families with STRATEGIC in full.
- 2026-11-30T05:15:47Z note on the entry stamped 06:20Z just above: its times are local (UTC+1) written as Z. In UTC the read sequence launched 05:12Z, free commit read 6.15 GiB at 05:13Z, and the entry was written 05:14Z. Since then: hold F landed 8b2f5e2f (ls-remote verified); ROOT/keep/join_union.gated.npz deleted (logged), JOIN_REWRITE_CHECK banked as JOIN_REWRITE_CHECK_20261130.txt for the next hold.

## 2026-11-30T07:01:07Z (MM)
- Read attempt 1 stopped at its first step (06:36Z): 58 passed, 3 skipped. The 3 engine tests skipped on their own 12 GB guard after another session's training job (vdt_train.py, about 14 GB with its workers) started 3 s into the run. Records: read/READ_SEQ_attempt1.*.
- Checkpoints banked: private HF dataset Sayood/tanitad-v8f-rollhist-runs, lever3/runs_20261130/<ARM>/ckpt_last.pt; remote LFS sha256 = local for all 4 (BANK_CKPTS_HF_20261130.json). Local copies kept (the read needs them).
- Deleted (DELETIONS.log): C:/Users/Admin/lever3_dry (2,413,278,689 B; records first copied to dry_records/), labels/in/corpus/v9_labels_train.npz (264,220,433 B; source re-hashed), kit/tmp_cmerge, scratchpad am5mut.
- Card Amendment 5 (PREREG_V8F_LEVER3_V2_AM5.md, sha256 dc85ea58), frozen before any rollout: adds the fresh STRATEGIC read of D9K - D3K on eval-141 (the package had none), resets strat_roll_read before it, sets the s5 group key to the model name, and adds l3_names.py (section 6, applied mechanically) as the driver's last step. test_l3_read.py 75 passed, 3 skipped; mutants red.
- Landed: 604fc468 (hold G: bank record, dry records, driver retry), c654d73d (hold H: Amendment 5).
- read_seq.py relaunched 2026-11-30T07:01:07Z with --wait-s 108000; waiter bng3j8t1y watches it. Free commit 3.2 GiB (needs 14 for the tests, 12.5 for each later step).
- NEXT on READS_DONE: check read/NAMES.json against RESULT_AGED.json / RESULT_FRESH_DECIDE.json by hand, report the 4 families (STRATEGIC in full) + U, C, F with tier, estimator and floor, update GOALS_AND_CLAIMS and the registry, then RULE ZERO. On a STOP: diagnose from read/read_seq_*.log.
- Amendment 5's header time (07:40Z) is wrong; the freeze is commit c654d73d at 07:00:26Z. Note: PREREG_V8F_LEVER3_V2_AM5_TIME.md (to land with the next hold).
- 2026-11-30 13:40Z read attempt 2: tests 78 passed 0 skipped (14.47 GiB free), then STOP_PLUMB: l3_aged.py imported rh_read without putting RH_READ on sys.path (the tests found it through l3_read). Fixed in l3_aged.py; new isolated-import test, mutant red; whole file 76 passed + 3 memory-skipped. Note: PREREG_V8F_LEVER3_V2_AM5_IMPORT.md. Records read/READ_SEQ_attempt2.*, read/read_seq_*_attempt2.log.
- read_seq.py relaunched 2026-11-30T13:47Z (unchanged, --wait-s 108000); waiter b0534v6tm. Same NEXT as above.
- 2026-11-30 14:39Z read attempt 3: tests 79 passed 0 skipped, then STOP_PLUMB with two read-package faults: frozen_cmds passed pairs without the I10 folder prefix (readers found no data), and n4 control n1 fails by construction on the aged group (no fresh run to check). Both fixed; plumbing now also runs decide + l3_names on its own output and writes plumb_full.json. Note PREREG_V8F_LEVER3_V2_AM5_PLUMB3.md. Whole file 79 passed + 3 memory-skipped; three mutants red.
- read_seq.py relaunched 2026-11-30T14:49Z (unchanged); waiter be7lawgow. On the next STOP_PLUMB read read/plumb_full.json first.
