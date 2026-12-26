# PREREG ADD176 AM2 — the encode overlaps CPU work with the GPU; the GPU projection uses the overlapped rate

**Status:** frozen by the coordinator on 2026-12-06, after the full stage stopped on its GPU rule before block 1. It comes before any overlapped encode, any block-1 token, and any run or read.

It amends `PREREG_V8F_PROOF_ADD176_AM1.md` (sha256 1fd65bf98f636bfd…) section 5, the compute estimate only. The STOP thresholds (18.5 GPU-h and 40 GPU-h), the disk and control STOPs, the arms, the argv, the caches, the reads and the names are unchanged. Parent card unchanged.

## 1. What happened (MEASURED, pod `add176/logs/full.log`, `/workspace/SHARING.md`, `logs/*_encode.log`)
* Block 0 (369 clips, 37,239 frames) encoded with E0 and E1_s0. Both caches were written, and c1r passed with 0 mismatches.
* At the gate before block 1 the driver read: realised 0.50 h + projected 18.76 h = **19.26 GPU-h, above the 18.5 h stop.** The stop fired as the card says.
* **Cause.** The GPU lock is held longer than the timed encode loop. The extra time is about 7.2 ms per frame, so it scales with frames and is not a fixed start-up cost:

| encode | frames | timed loop | lock held | extra | extra per frame |
|---|---|---|---|---|---|
| smoke E0 | 10,087 | 144.9 s | 215 s | 70 s | 6.9 ms |
| block 0 E0 | 37,239 | 535.1 s | 802 s | 267 s | 7.2 ms |
| block 0 E1_s0 | 37,239 | 549.5 s | 854 s | 305 s | 8.2 ms |

* In `add176_encode.py` the following run per clip, in sequence, while the lock is held and the GPU is idle:
  * the frame-file load and the CPU frame decode;
  * two loads of the `cache_union` clip;
  * the INT clip write and its md5 and sha256.
* AM1's 14.2 h estimate used the timed-loop rate (69.6 frames/s). The lock-held rate is 43.6 to 46.4 frames/s, so the estimate was low by the CPU share. This is an estimating error in AM1, and is stated as such.

## 2. The change (operational: the tokens must not change)
* **New encode script** `add176_encode2.py`, beside the original, which is not edited.
  * A CPU prefetch loads and decodes the next clips' frames while the GPU encodes the current clip.
  * A writer thread does the reference compare, the INT clip write and the hashes.
  * The encode call `encode_clip_rows`, its inputs, the pool and the dtype are unchanged.
* The driver uses it from block 1 on. Block 0 stays as encoded.
* The code sha256s are recorded in `add176/full/AM2_LAUNCH.json` before block 1, by the launch step, never by hand.

## 3. Controls (before block 1; any failure is a STOP)
* **c1r2 (identity).** On the pod, the 100 smoke clips are re-encoded with `add176_encode2.py`, with E0 and with E1_s0. They must equal, with max abs 0.0 on every clip:
  * E0: block 0's banked CTLr tokens of the same clips (which c1r already tied to the smoke tokens);
  * E1_s0: the smoke-stage INT tokens.
* **c5** holds as in AM1 for every block that `add176_encode2.py` writes.
* **Deliberate regression:** the same check with one frame dropped from one clip must FAIL.

## 4. The projection (AM1 section 5, made exact)
* **Realised:** all lock-held time so far, block 0 and c1b included, plus everything after.
* **Projected:** the remaining clips at the lock-held rate measured on blocks encoded with `add176_encode2.py` only, plus the 4 fine-tunes at the smoke-measured rate.
  * Before block 1, the gate uses the c1r2 run's lock-held rate.
  * From block 2 on, it uses the cumulative rate of blocks 1+.
* **Thresholds unchanged:** STOP at 18.5 GPU-h or 40 GPU-h.
* **ESTIMATED:** if the overlap brings the lock-held time to the timed loop's time, the total is about 0.5 + 2 x 1.43 M frames / 69 frames/s + 1.1 = **13.1 GPU-h**.
* **What would make this wrong:** the CPU decode may be slower than the GPU encode on this contended 7.65-core quota. Then the overlapped rate sits between 45 and 69 frames/s, and the gate decides with the measured rate.

## 5. If the projection still exceeds 18.5 h
* The stage stops. The next lever is pre-decoding frames outside the lock, ahead of each block (disk permitting).
* Only after that, the PI is asked about the budget. ⛔ The thresholds are not raised by the coordinator.
