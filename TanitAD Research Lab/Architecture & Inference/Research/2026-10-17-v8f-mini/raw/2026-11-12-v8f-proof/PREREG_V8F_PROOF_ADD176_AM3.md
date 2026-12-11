# PREREG ADD176 AM3 — frames are decoded once, outside the GPU lock; the projection uses the encode3 rate

**Status:** frozen by the coordinator on 2026-12-06, after the AM2 driver stopped on its GPU rule before block 1 (14:19:17Z). It comes before any pre-decoded frame, any encode3 run, any block-1 token, and any run or read.

It amends `PREREG_V8F_PROOF_ADD176_AM2.md` (sha256 268075021f5a4243…) sections 2 to 4, carrying out its section 5 lever ("pre-decoding frames outside the lock"). The STOP thresholds (18.5 GPU-h and 40 GPU-h), the disk and control STOPs, the arms, the argv, the caches, the reads and the names are unchanged. AM1 and the parent card unchanged.

## 1. What happened (MEASURED, pod `add176/logs/full.log`, `logs/full_encode.log`, `full/c1r2.json`, `/workspace/SHARING.md`, `/sys/fs/cgroup/cpu.stat`)
* c1r2 passed: E0 and E1_s0 encode2 tokens equal block 0's CTLr and the smoke INT tokens on all 100 clips (max abs 0.0), and the dropped-frame regression read red (rc 2).
* The overlap removed most of the lock overhead. Lock held minus timed loop: E0 27 s and E1_s0 10 s per 100 clips, against 70 s in the smoke (AM2 table).
* **But E0's timed loop ran at 39.53 frames/s**, against 69.59 (block 0, E0, encode 1) and 66.62 (c1r2, E1_s0, encode2, 49 minutes later). The gate read rate 4.434 s per clip pair; realised 0.63 h + projected 18.55 h = **19.18 GPU-h > 18.5**, and the stage stopped as the card says.
* **Cause, as far as measured:** CPU contention inside the lock. The pod's CPU quota is 7.65 cores (`cpu.max` 765000/100000) and is throttled in 621,159 of 3,117,379 periods (19.9 %) since the container started. Another session's CPU-only test ran 12:34Z to about 13:50Z (SHARING line 198), across the E0 run (12:40 to 12:44Z). In encode2 the two decode workers run while the lock is held, in the same quota as the thread that drives the GPU. ⚠️ That this was the cause of E0's slow loop is INFERRED (same window, same quota), not isolated.

## 2. The change (operational: the tokens must not change)
* **New step `add176_predecode.py`, outside the GPU lock**, after a block's build and before its GPU steps. Per clip it runs exactly encode2's `load()` decode (`torch.load` of the v2ep, the `n_cache_frames` check against the manifest, `decode_cache_frames` of all frames) and saves the decoded frame tensor as is (same dtype and shape) to a per-block folder on the pod's container disk. Each clip is decoded once and serves both E0 and E1_s0.
* **New encode script `add176_encode3.py`**, beside encode2, which is not edited. Its only change: `load()` reads the pre-decoded tensor (and checks its frame count against the manifest) instead of decoding. Prefetch, writer thread, `encode_clip_rows`, its inputs, the pool and the dtype are unchanged.
* **New driver `add176_full3.py`**, beside full2. From block 1 on: build, predecode, E0, E1_s0, then delete that block's pre-decoded folder (logged with its size). Blocks done stay as they are.
* **Disk:** predecode starts only if free space on its disk is at least the block's ESTIMATED decoded size plus 50 GB; otherwise STOP. The size per frame is measured in c1r3 and recorded.
* The code sha256s are recorded in `add176/full/AM3_LAUNCH.json` before block 1, by the launch step, never by hand.

## 3. Controls (before block 1; any failure is a STOP)
* **c1r3 (identity)**: as AM2 c1r2, with `add176_predecode.py` + `add176_encode3.py`. The 100 smoke clips are staged and built again, pre-decoded, and encoded with E0 and E1_s0. They must equal, max abs 0.0 on every clip, block 0's CTLr tokens (E0) and the smoke INT tokens (E1_s0).
* **Deliberate regression:** one frame dropped from one clip (at load, as in AM2) must FAIL.
* **c5** holds as in AM1 for every block that encode3 writes.

## 4. The projection (AM2 section 4, with encode3)
* **Realised:** all lock-held time so far (block 0, c1b, c1r2 and c1r3 included), plus everything after.
* **Projected:** remaining clips at the lock-held rate of encode3 runs only, plus the 4 fine-tunes at the smoke-measured rate. Before block 1 the gate uses c1r3's rate. From block 2 on, it uses the cumulative rate of blocks 1+.
* ⛔ **c1r3 runs once, and its rate decides the gate before block 1.** It is not re-run in search of a lower number. The predecode step is not timed into the GPU budget (it holds no lock).
* **Thresholds unchanged:** STOP at 18.5 GPU-h or 40 GPU-h.
* **ESTIMATED:** remaining clips ≈ (18.55 − 1.1) h × 3600 / 4.434 s ≈ 14,170. If the timed loop returns to about 68 frames/s with about 5 % lock overhead, the rate is about 3.1 s per pair, and the total is about 0.63 + 0.12 (c1r3) + 12.2 + 1.1 ≈ **14.1 GPU-h**.
* **What would make this wrong:** if the slow E0 loop came from the GPU itself (another process on it, clocks) rather than our CPU work, predecode does not help, and c1r3's rate shows it.

## 5. If the projection still exceeds 18.5 h
* The stage stops, and the PI is asked about the budget, with c1r2's and c1r3's measured rates and the contention record. ⛔ The thresholds are not raised by the coordinator.
