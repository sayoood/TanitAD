# PREREG_VAGT_FORECAST ERRATUM 2: build-time readings pinned before any head number (MM, 2026-12-02)

**Status:** an erratum to the FROZEN card `PREREG_VAGT_FORECAST.md` (sha256 `12f583f7…`), after ERRATUM_1 (`f3b563ec…`). It is frozen by sha256 in `ERRATUM_2_FORECAST.sha256`.
- **Written before any forecast head is trained.** No head exists, and no VAGT or VDAC-TRK dump, calibration or read has run.
- **It moves no bar, arm or rule.** It fixes how the build reads three points the card left open, and records one INHERITED fact.

## 1. Readings fixed now (MM decision, made from the build, not from data)
1. **VA-TRK3 association is chained frame to frame:**
   - Hungarian with the 2 m gate and class equality matches t0 ↔ t0 − 0.5 s, then t0 − 0.5 s ↔ t0 − 1.0 s, all in the t0 ego frame after the measured ego-motion alignment;
   - an agent's velocity is the least-squares line through its 2 or 3 matched centres;
   - an unmatched t0 detection keeps HA-s0's own velocity.
   - The card said "Hungarian on BEV centres (2 m gate)" without the pairing order. Chaining is the standard tracking-by-detection form. VA-TRK3 is HC40-only and attribution-only, so this reading cannot touch a navtest bar.
   - Code: `build/dump/trk3.py`.
2. **Two operating points in one arm:** on a MISSING-history token, the parent HA-s0 agents act at **tau\*_0**; HF's agents act at **tau\*_F**. This is card §4's missing-history rule.
   - Built as `forecast_dump.py finalize`: a per-token logit shift that keeps the agent set unchanged and is tested.
   - The MF-T reader stays a one-threshold reader.
3. **Training length as built:** 1,946 steps per epoch × 2 epochs = **3,892 updates**, the floor form. The card's "about 3,894" was ESTIMATED, and §3 said "the gate prints the built schedule".

## 2. Recorded fact (INHERITED, not re-verified; descriptive only)
- C1's training bank is, per the P5-C card, the P7 bank minus a 116-log session reserve.
- Against that reserve, **3 of the 40 HC40 logs (131 keys) are outside C1's training set** (`level2/FEASIBILITY_LEVEL2.md` §4).
- So VAGT's D9 disclosure ("HC40 likely in-sample") holds for 37 of 40 logs.
- Every HC40 number under this card reports the 131 out-of-sample keys as a separate descriptive stratum. They decide nothing, and no threshold uses them.

## 3. Build status at this erratum (MM re-run 2026-12-02: 116 tests PASS, CPU)
| item | files (`vagt/forecast/build/`) | state |
|---|---|---|
| B-F1 | `hist_frames.py`, `HF_POOL_KEYS.txt`, `HC40_F_READY.txt` | built, tested |
| B-F2 | `forecast_head.py` | built, tested |
| trainer | `forecast_train.py` | built, tested; `--vagt-hist-frames 0` reproduces the parent trainer bit for bit |
| ZG | `zg_forecast.py` | built, tested (W_ego-state removal FAILS) |
| B-F3 | `gate_stage/` (3 profiles, G-DVB entries and regression arms for the 4 flags + the keys sha, `vagt_gate_forecast.patch`, `test_profile_pins.patch` 62 → 65) | STAGED, not applied. `MINTABLE_HF` is empty until the GPU slot; the patch lands only after the running arms finish (closure change) |
| B-F4 | `dump/forecast_dump.py`, `dump/trk3.py`, `dump/run_forecast_dump.sh`, `SHIST_PARTNER_MAP.tsv` (sha `17ab6b09…`) | built, tested on synthetic fixtures; the real-frame paths are UNVERIFIED until the first real smoke |
