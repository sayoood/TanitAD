# navtest t0 − 0.5 s frames: extraction result (MM, 2026-12-01)

**What ran:** `extract_nt_prev.py` (sha256 f78c5086…7ec), 03:15:38Z → 08:38:21Z (19,181 s, 32 archives, background priority, behind `cgate.py 3000`).
- Source: the 32 OpenScene test camera archives.
- Output: `F:/vagt_run/forecast_frames/navtest_prev/` (546 stored zips, 1.7 GB). Re-creatable from the archives.

## Result — MEASURED (`MANIFEST.json`, `extract.log`, `probe/miss_probe*.out`)

| quantity | value |
|---|---|
| navtest tokens paired (all 4 cameras within 120 ms of t0 − 0.5 s) | 12,146 / 12,146 (0 pairing misses) |
| frames not already in the shared t0 zips (wanted) | 8,424 |
| extracted | **8,400** |
| missing | **24 = 6 tokens × 4 cameras, in 4 logs** |
| tokens with all four t0 − 0.5 s frames | **12,140 / 12,146** |

The extractor exits `ZZNTPREV_INCOMPLETE` (rc 1). That is the correct exit: not every wanted frame exists. The extraction itself is complete.

## The 24 missing frames were never released (two independent sources)
1. **Not in any of the 32 test camera archives.** All 32 were scanned in full. The loop stops early only when nothing is left to find, and here something was.
   - Path layout is not the cause: the prev zips for the same 4 logs × 4 cameras hold 12–23 other extracted frames each.
2. **OpenScene's own scene pickle skips that keyframe.** For all 6 tokens, frame i − 1 is at **−1.0 s**, not −0.5 s (dt −999 to −1,001 ms; `probe/miss_probe2.out`).
   - These 4 logs have 1–5 such gaps each.
   - The nuPlan DB holds the 10 Hz image (e.g. −514 ms), but OpenScene's 2 Hz release does not.

The tokens:

| log | token prefixes |
|---|---|
| `2021.06.03.12.02.06_veh-35_00233_00609` | 10290037, 210a1c9c |
| `2021.06.03.17.06.58_veh-35_02943_03220` | da01de71 |
| `2021.06.28.15.02.02_veh-38_02398_02848` | 0536ffc8, ea789512 |
| `2021.06.28.16.29.11_veh-38_03263_03766` | e7d6dc36 |

For 5 of the 6, the −1.0 s frame IS on disk: it is another navtest token's t0, in the shared zips.

## Consequences
- **HIST (PREREG_HIST) is unaffected.** `ttc_dump_hist.py:38` (DT_LO/DT_HI = 0.45–0.55 s) already treats such a history as MISSING, which falls back to a0m and counts toward the reported fallback share.
- **The forecast-arm card must pre-register the 6-token rule before any data is read.** The candidates:
  1. t0 frame duplicated (zero observed motion);
  2. the −1.0 s frame with dt = 1.0 s (5 of 6 only);
  3. score these tokens with C1's pick.

  Whichever is chosen, n = 6 is reported. ⛔ Do not choose after seeing the arm's numbers.
