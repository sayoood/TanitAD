# Forecast arm, three input frames: what is on disk (MM, 2026-12-01)

**Why now:** PREREG_HIST read HISTORY-WEAK (register row H-HIST-ORACLE-1, landed 9e57441f). Its §4 rule gives the forecast arm's head **three** frames: t0, t0 − 0.5 s, t0 − 1.0 s. `PRED_FRAMES_PROBE.md` and `NTPREV_RESULT.md` covered t0 − 0.5 s only.

## Navtest (the 12,146 read tokens): local extraction, no download

`extract_nt_prev10.py`: the t0 − 0.5 s tool with the target moved to t0 − 1.0 s, written as a new file so the banked run's hash stays valid.

**Controls, run before the real plan (MEASURED, plan-only):**
- with the t0 − 0.5 s zips as "present", it wants **24 frames over 16 zips for 6 tokens**, exactly the banked gap (`NTPREV_RESULT.md`);
- without them, it wants **8,424 frames for 2,106 tokens**, exactly the banked run.

**Plan at t0 − 1.0 s (MEASURED):**
- pairing misses: 0;
- frame sources: 34,104 in the shared t0 zips, 6,896 in the t0 − 0.5 s zips;
- **to extract: 7,584 frames for 1,896 tokens**, over 544 log × camera zips.

**Run:** launched detached 10:52Z (dev-box 11:52) as `run_prev10.cmd`.
- It runs behind `cgate.py 3000` at background priority, on CPU only.
- Output: `F:/vagt_run/forecast_frames/navtest_prev10/`.
- Logs: `extract_prev10.log` and `prev10_chain.log`.
- ESTIMATED ~5 h, from the t0 − 0.5 s run (19,181 s for 8,424 frames, same 32 archives).
- When it ends, MANIFEST.json lists every missing frame and token. These are OpenScene release gaps, as at t0 − 0.5 s.

## Trainval (POOL50 training, HC40 calibration): `probe/pred_probe10.py` → `probe/pred_probe10.out`

A predecessor is on disk only if it is itself a VDAC-TRK key: the fetch took key frames only. The rules are those of `pred_probe_split.py`.

**CONTROL:** the t0 − 0.5 s counts reproduce `pred_probe_split.py` exactly (HC40 2,860 / 3,482, POOL50 41,361 / 49,841): **PASS**.

| set | keys | t0 − 0.5 s | t0 − 1.0 s | both (3-frame ready) |
|---|---|---|---|---|
| HC40 | 3,482 | 2,860 (82.1 %) | 2,388 (68.6 %) | **2,330 (66.9 %)** |
| POOL50 | 49,841 | 41,361 (83.0 %) | 35,059 (70.3 %) | **34,199 (68.6 %)** |
| all | 53,323 | 44,221 (82.9 %) | 37,447 (70.2 %) | **36,529 (68.5 %)** |

**Consequences for the forecast-arm card (inputs, not decisions):**
1. **Without a download**, a three-frame arm trains on 68.6 % of POOL50 and calibrates on 66.9 % of HC40. The two-frame arm would get about 83 % of each.
   - The subset is set by frame availability, not by the label.
   - The card must still declare it as a training-pool restriction.
2. **Full coverage needs the trainval camera archives again.**
   - At most 99,912 frames are missing (4 cameras). This is an upper bound: a frame shared by two keys is counted for each.
   - The archives were streamed, not stored (680 GB stream, `PLAN.json`), so getting these frames means a fresh stream. That is a **PI go**.
3. **Missing history at navtest** (release gaps): the card pre-registers one rule before any arm number is read.
   - The candidates are those in `NTPREV_RESULT.md`: repeat t0, use the nearest earlier frame with its true dt, or fall back to C1's pick.
   - That rule now covers the t0 − 1.0 s gaps that the running extraction will list.

⚠️ **What HIST does NOT license:** HIST measured an oracle built from GT centres. It says nothing about how much a LEARNED head gains from a third frame.
- The rule picks three frames for the card. The arm's own read decides whether they help.
- The a0m → d0m residual is not reachable by kinematic history (closure ρ < 0 for h1m and h2m). The lever for that residual is a context-conditioned learned forecaster, not more frames.
