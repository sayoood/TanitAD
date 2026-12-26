# PREREG_VAGT_FORECAST ERRATUM 1: the HC40 history population is 2,247 by the card's own CTRL-FRAME (MM, 2026-12-01)

**Status:** an erratum to the FROZEN card `PREREG_VAGT_FORECAST.md` (sha256 `12f583f7…`), frozen by sha256 in `ERRATUM_1_FORECAST.sha256`.
- **Written before any head number exists.** No forecast head is trained. VAGT HA-SHUF is still training, and no VAGT or VDAC-TRK dump, calibration or read has run.
- **It changes no rule.** It corrects a count that the card quoted from a probe, by applying rules the card already states: §4's missing-history rule and §6's CTRL-FRAME (each history image within 60 ms of t0 − 0.5 s / t0 − 1.0 s).

## 1. The correction (MEASURED, B-F1 `vagt/forecast/build/hist_frames.py`)
- §0 item 5 and §5 quote **2,330** three-frame-ready HC40 tokens. That number is `probe/pred_probe_vagtpool.py`'s, whose rule on the 27 no-DB HC40 logs is **pickle order**: a token is ready if its predecessor key, one or two places earlier in the log, is a fetched key frame.
- B-F1 applies CTRL-FRAME and finds **83 tokens in 18 no-DB logs** whose pickle-order predecessor is NOT at t0 − 0.5 s / t0 − 1.0 s: the log's own logged ego future shows no frame at the required offset, which is a scene boundary inside the log.
- Under the card's rules these 83 are **MISSING**, so they take the parent HA-s0 bits at tau\*_0, exactly like every other token without history.
- ⇒ **HC40 population for tau\*_F and the HC40-only arms:** `build/HC40_F_READY.txt`, **2,247 tokens**, sha256 `90cd479bf28811cb5264ff592d71cf1c5f56758f4c9b48a8ed29b43195d29ddf`.
  - It is a strict subset of the probe list `build/HC40_F_PROBE_RULE.txt` (2,330, sha256 `911efe81…`, kept for provenance): all 83 removed tokens are in no-DB logs; 0 are added.
  - The missing-history fallback n on HC40 becomes 3,482 − 2,247 = **1,235** (was 1,152).
- **Unaffected:**
  - the training keys, `build/HF_POOL_KEYS.txt`, **15,571** keys over 237 logs, sha256 `91903bac9ab48c0c8095ae0e8f236f798bf035ad362b092daf3bc1395f80c1f9`. All 239 pool logs are DB logs and are checked by timestamp; the controls against `pred_probe_vagtpool.out` PASS.
  - navtest: the loader sweep over 12,146 tokens gives 12,134 READY and 12 MISSING, the same tokens as `NTPREV10_RESULT.md`. The maximum image offset is 23.5 ms. The swapped-slot regression is caught on every token (`build/NAVTEST_SWEEP.json`).

## 2. Ego-pose source on the no-DB HC40 logs (a recorded fact, not a rule change)
- The OpenScene pickles of those logs are not stored locally. B-F1 therefore takes each history frame's ego pose from the HC40 label store's **logged ego future** of the predecessor frame, inverted.
- It is the same measured quantity (logged ego poses), so §2's admissibility is unchanged.
- **Check (MEASURED):** on DB logs this route agrees with the DB `ego_pose` table to within 5 mm and 1 mrad over 614 comparisons. `ego_source` is recorded per record.

## 3. Build status at this erratum
B-F1 and B-F2 are built; 30 tests PASS (MM re-run, CPU).
- `hist_frames=0` is the parent head bit for bit.
- `e_time` and `W_ego` receive non-zero gradients, the trunk receives exactly 0.0, and the ego-term mutation goes RED.
- CTRL-FRAME (with its swapped-slot regression) and CTRL-REP-ID are implemented.
- Built added parameters: **1,792**, equal to the card's estimate.
- Still to build: B-F3 (launch gate), B-F4 (dump, VA-F-SHIST map, VA-TRK3), B-F5 (reuse of B-J1).
