# PREREG_VDAC_TRK AMENDMENT 2: the head-training pool is restricted to 50 % (card section 10, option (c)) (MM, 2026-11-28)

**Status:** a dated amendment to the FROZEN card `PREREG_VDAC_TRK.md` (sha256 `099a429f...`), after AMENDMENT_1 (`c3b31c29...`). It is frozen by sha256 in `AMENDMENT_2.sha256`.
- **Made before any head trains and before any frame is downloaded.** No head, dump, calibration or navtest number exists.
- **PI 2026-11-28 (AskUserQuestion): "50% pool (Recommended)".**

**Why (MEASURED, `FRAME_COST.json`, B1's `vdt_frame_cost.py`).**
- The full training pool (1,152 `label_store` logs minus HC40; 99,657 frames; 200 archives) streams 1,242 GB at the measured 12.53 MB/s, about 27.5 h.
- It extracts to 78.9 GB, against 82 GB free on F:. It does not fit.

**What changes (execution only; no bar, grid, arm, rule, calibration set or outcome changes):**
1. **The heads' training logs** are the 524 logs of `POOL50_logs.txt` (sha256 `228af37c...`).
   - These are the 85 OpenScene camera archives with the most labelled frames per archive byte, taken best first until the cumulative share of the pool reaches 0.50.
   - Built by `pool50.py`, which uses exactly `vdt_frame_cost.py`'s greedy order. Result: 49,841 frames, share 0.5001, 490.4 GB to stream, 0 overlap with HC40.
   - HC40, navtest and everything outside POOL50 stay excluded from the labels. The trainer asserts this.
2. **The recipe stays as written:** 10,000 updates at batch 8 (HT-SHUF: 2,000).
   - 80,000 draws exceed one epoch of 49,841 frames, so the sampler runs about 1.6 epochs.
   - Each epoch is a fresh shuffle drawn from the seed's generator, with drop_last.
   - B1 must show this: in a test, the trainer reaches update 10,000 without exhausting its loader.
3. **Reported with every result:** the heads saw 50 % of the available navtrain label pool.
   - A failed outcome names the full pool as one of its candidate next levers, besides HB, if HC40's calibration gain is positive but small.

**Frames to stream (PI-approved):**
- the 85 POOL50 archives, 490.4 GB;
- HC40's 36 archives, 219.4 GB, needed by B2's dump and B4's labels.
- Together ≈ 710 GB, about 16 h at the measured rate, with about 42 GB extracted kept on F:.
- Navtest frames are already local (`E:/Projects/TanitAD/data/refe_navtest/frames`, 136 logs × 4 cameras).
