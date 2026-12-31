# HANDOFF ADD176 reads (steps 7-9), written 2026-12-10 ~13:20Z by the build agent
Nothing committed, pushed or landed. Frozen cards, pinned files, landed files untouched. All new files: `F:/TanitAD-scratch/v8proof/add176/reads/` (R below).

## 1. Banked (priority 1, DONE)
4 checkpoints pulled by sha256 (pod sha = RUN_RECORD = FULL_RESULT) to `C:/Users/Admin/v8proof_runs/A176_<RUN>/` and banked PRIVATE, hub-verified, on `Sayood/tanitad-v8proof-fork-bank` under `add176/<RUN>/` (8 files each, BANKED.txt = PULLED.txt) + `add176/FULL/FULL_RESULT.json`:
INT_s0 b0cbb38fc6a5 / CTLr_s0 aff2d48fc629 / INT_s1 6b871b921e42 / CTLr_s1 4ceefc845dde (full sha in each BANKED.txt). Script: `R/pull_a176.sh`.
Evaluated files = cfg-stripped exports (`a176_cfg_export.py`: drops `wm_aux`, `w_wm_aux`, every tensor bit-equal, same as the CTL runs): `C:/Users/Admin/v8proof_reads_a176/exports/<RUN>/ckpt_cfgstripped.pt`; table `R/A176_SHA.json` (5b2b07c3).

## 2. Box-2 chain (priority 2) - BUILT, SMOKED, LAUNCHED (waiting for the box-2 lock)
* `R/add176_eval_reencode.py` (984e2afb): eval-141 4x10 re-encode, per arm E0 / E1_s0, from the same v2ep frames the source eval cache came from, route = encode_clip_rows (true-size final batch) + pool_field(4,10) + fp8, source clip with ONLY pool4x10 replaced; writes `D:/tanitad/add176/cache_E0|cache_E1_s0` + `ADD176_EVAL_CACHE.json` (arm, LoRA sha, per-clip md5, stats, c5).
* **Smoke on box 2 (1 clip each, 2026-12-10 13:13Z, lock held and released, temp deleted):** E0 vs source cache max abs 0.0, rel-L2 0.0 (exact, same device); E1_s0 rel-L2 0.395, c5 true. So CTLr's eval tokens equal CTL's cache byte-for-byte on that clip.
* `R/box2_a176_queue.py` (8f78f86f): re-encodes (resumable) -> identity check of each cache -> 4 rollouts INT_s0, CTLr_s0, INT_s1, CTLr_s1 via box2_rhacc_queue (unedited). Argv verified equal to ADD156's `AC_CTL_s0/argv.json` except `--eval-cache` (INT -> cache_E1_s0, CTLr -> cache_E0).
* `R/drive_a176.sh` (1a8caf2f), started 13:15Z via `R/run_drive_a176.cmd` (WMI, detached, pid 48648): waits for box 2 BOX2_BUSY absent 15 min, ships (sha + content + `--dry` must list 4 runs, 0 ckpt missing), then `chain_rhacc.sh a176_q rhacc10k`, then pulls dumps to `C:/Users/Admin/v8proof_reads_a176/fam/pull/AC_<RUN>` (sha-verified), pulls both identity files to `fam/pull/cache_E0|E1_s0.ADD176_EVAL_CACHE.json`, deletes box-2 run dirs and shipped ckpts (log `R/DELETIONS_A176.log`).
* **Markers:** `R/drive_a176.out` -> `ZZA176-DONE` / `ZZA176-STOP <why>`; `R/chain_a176_q.out` (ZZRHACC-END); box 2 `D:\tanitad\logs\a176_q.log` (QUEUE-COMPLETE), `D:/tanitad/rhacc10k/STOP.txt` on a stop (read it, fix, delete it, relaunch the drive: `CL='cmd /c F:\TanitAD-scratch\v8proof\add176\reads\run_drive_a176.cmd'` via WMI as in `next_arms/run_a182_reads.sh`). Re-encode logs `D:/tanitad/rhacc10k/logs/a176_reencode_<ARM>.log`.
* Caches (2.9 GB each) are KEPT on box 2 until row 256 lands (re-encode ~20 min GPU each; D: had 33 GB free).

## 3. Reads (priority 3) - BUILT, tested on synthetic inputs only
* `R/run_a176_reads.sh` (ef3bc2eb) after `ZZA176-DONE`: copies ADD156's AC_CTL_s0/s1, AC_CTLb_s0 dumps (sha-verified) into the pull, `read_acfam_a176.py` (e07741f5, derived from read_acfam.py 3ea258be by counted replacements; pairs INT-CTLr primary, INT-CTL, CTLr-CTL, floor CTLb-CTL; four families incl. STRATEGIC), headway U/C/F for the 3 pairs + floor (`headway_read_r2.py`), `assemble_a176.py` (519ac7c9) -> `C:/Users/Admin/v8proof_reads_a176/RESULT/{RESULT_A176.json,VERDICT_A176.md}`. Markers `ZZA176READS-DONE|STOP`. Run detached.
* **Exact next command:** `bash F:/TanitAD-scratch/v8proof/add176/reads/run_a176_reads.sh` (after `ZZA176-DONE` in drive_a176.out).

## 4. Tests: 28 passed (R: `test_a176_queue.py` 12, `test_a176_eval_reencode.py` 5, `test_assemble_a176.py` 8, `test_read_a176.py` 3; python `-I -B -m pytest`, venvs/tanitad). Deliberate-regression arms: wrong-encoder eval cache (INT on E0 cache, CTLr on INT cache, wrong LoRA, unshifted E1, shifted E0, md5 change, missing clip, failed clip, dropped frame) reads RED; wrong ckpt sha -> `CKPT-SHA` refusal with the matching-sha control passing that stage. The reads and the live queue were never run on real dumps.

## 5. Decisions the card did not fix (check these)
1. Eval cache identity thresholds: E0 must be within rel-L2 0.05 of the source cache, E1_s0 at least 0.10 (smoke: 0.0 and 0.395); LoRA sha a13d99db565b...df42 checked.
2. Headway cells U, C, F counted as family cells in the "separated worse" test (D1 in assemble); the name with them excluded is printed beside. "Better" = upper bound < 0; "beyond the floor" = |D| > |floor D| on the same cell; no floor value never supports INT-HELPS.
3. Name is INT-INVALID unless q3, strategic, headway controls ALL_PASS and both eval-cache identity checks pass.
4. Spread arm and strategic s5 group stay CTL (ADD156 convention); floor headway read uses `--spread-seeds 0,1` (the ADD156 floor_fix).
5. Eval caches kept on box 2; encode script placed in the kit folder so the temperature rule's `rhacc10k` match covers it.
6. **Not built: the mechanism read** (T0 ADD155 A1 lead-gap probe at L2/L3, INT vs CTLr, 30-60 m); it names nothing. Precedent `anticopy/read2/frozen_probe_read_a157.py`; needs the INT eval tokens (box-2 cache).
7. **Note:** FULL_RESULT c1b = PASS false (E1_s0 pod re-encode vs box-2 hashes not equal, both bins); c1 not exact (AM1). Report beside, as AM1 states.
