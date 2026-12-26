# navtest t0 − 1.0 s frames: extraction result (MM, 2026-12-01)

**What ran:** `extract_nt_prev10.py` via `run_prev10.cmd`, 10:52Z → 11:50Z (3,476 s; all 32 test camera archives scanned; background priority, behind `cgate.py 3000`).
- Output: `F:/vagt_run/forecast_frames/navtest_prev10/` (546 stored zips, 1.5 GB). Re-creatable from the archives.
- Records: `run10/` (MANIFEST.json with every missing frame, extract and chain logs, tokens_prev10.json.gz).

## Result — MEASURED

| quantity | value |
|---|---|
| tokens paired (all 4 cameras within 120 ms of t0 − 1.0 s) | 12,146 / 12,146 |
| frame sources | 34,104 shared t0 zips · 6,896 t0 − 0.5 s zips · 7,584 to extract |
| extracted | **7,560 / 7,584** |
| missing | **24 = 6 tokens × 4 cameras**, in the same 4 logs as at t0 − 0.5 s |
| tokens with **all three** frames (t0, −0.5 s, −1.0 s) | **12,134 / 12,146** |

## The 24 are the SAME unreleased images as at t0 − 0.5 s (`probe/miss_probe10.out`: ZZSAME)
- The images missing at t0 − 0.5 s are identical (log, camera, file) to the images missing at t0 − 1.0 s: 24 in each set, 24 shared, 0 only in one of them.
- ⇒ Six unreleased OpenScene keyframes explain every gap.
  - Each gap keyframe K is the t0 − 0.5 s frame of the token at K + 0.5 s.
  - It is also the t0 − 1.0 s frame of the token at K + 1.0 s.
- The two token sets are disjoint (6 + 6 = 12 tokens). Each of the 12 lacks exactly one history frame.

| log | lacks t0 − 0.5 s | lacks t0 − 1.0 s |
|---|---|---|
| `2021.06.03.12.02.06_veh-35_00233_00609` | 10290037, 210a1c9c | 8615a4df, 8d90099a |
| `2021.06.03.17.06.58_veh-35_02943_03220` | da01de71 | d65373ac |
| `2021.06.28.15.02.02_veh-38_02398_02848` | 0536ffc8, ea789512 | 09779eb4, f4e2ec6e |
| `2021.06.28.16.29.11_veh-38_03263_03766` | e7d6dc36 | e343f38a |

## For the forecast-arm card
- Its missing-history rule covers **12 tokens** (0.099 % of navtest), each missing one of its two history frames.
- The rule is pre-registered before any arm number exists. Whichever rule is chosen, n = 12 is reported.
