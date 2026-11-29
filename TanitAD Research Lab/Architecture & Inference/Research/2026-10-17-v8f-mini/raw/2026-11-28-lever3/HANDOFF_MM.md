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
