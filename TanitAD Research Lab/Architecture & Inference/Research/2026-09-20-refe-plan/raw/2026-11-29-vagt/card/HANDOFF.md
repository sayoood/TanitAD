# HANDOFF: VAGT-TRK pre-registration card DRAFT (2026-11-29)

## State
- The card DRAFT is written. It is NOT frozen, registered, landed or staged (no git used).
- Nothing was trained, launched, dumped or computed. CPU reads and greps only.
- No job is running. No temp files were created, so nothing needed deleting.

## Artifacts (all under `E:/Projects/TanitAD-artifacts/vagt/card/`, the only copies)
- `PREREG_VAGT_TRK_DRAFT.md`: the card, §0-§16.
- `OPEN_DECISIONS.md`: D1-D13, each with the card's default.
- `HANDOFF.md`: this file.

## Exact next steps (MM)
1. **Settle D1 (map in the NC/TTC at-fault logic: a PI ruling) and D2 (the G guard vs the oracle's DAC cost)** first. Each one changes bars or arms.
2. Settle D3-D13. Edit the card. Write `PREREG_VAGT_TRK.md` + `.sha256`. Register H-VAGT-TRK-1 in `GOALS_AND_CLAIMS.md`.
3. **Run gate F2 (CPU, before any GPU go):** a `ttc_dump.py` d0 variant with the MF-T logic and the head's BEV range, checker nc_ttc, both rankings. Bar: CI-lo > 0 and point >= +0.8. Fail => F2-STOP.
4. **Build B1-B5 (card §14):**
   - land `vagt/build/*` and the gate diff;
   - add `--vagt-label-derange`;
   - register the per-arm specs `refe_vagt_f8_s0 / _s1 / _shuf`;
   - write `vagt_dump.py`, `vagt_check_run.py` and `vagt_read.py`.
5. **Run the real-C1 G-LIVE smoke.** It needs the forbidden paths `F:/safehead_cache` and `F:/vdactrk_frames`, so the MM or an authorised agent runs it. Measure s/step, which sizes the GPU ask (D10).
6. **Ask the PI for the GPU go,** queued after ENS and VDAC-TRK s0 / shuf / s1 and their dump.
7. **HC40 prerequisites** (VDAC-TRK B6 chain):
   - G-FWD, then `hc40_dump.npz`, then `hc40_mc_run.py` + `sh_label`;
   - the MM then selects `HC40_VAGT_TOKENS.txt` (D4).

## Key facts a fresh context needs (MEASURED; paths in the card §0)
- **Gate F outcome 2** (decided by d0, `agentlab/GATE_F.json`):

  | cell | agg32 | pdac*p_ep |
  |---|---|---|
  | d0 | +2.262 | +3.341 |
  | a0 (constant velocity) | +0.740 | +0.319 |

  pdac*p_ep switches about 9.5k of 12,146 tokens.
- **Even the oracle moves DAC the wrong way:** nc_ttc|agg32|c DAC -0.074 [-0.145, -0.016].
- **The built checker reads map-derived `_ego_areas` and INTERSECTION** (`vagt_checker.py:207/262/268`).
- **The trainer has no shuffle/derange flag.** `REGISTERED` pins seed 0 only. The profiles are `mintable: False` with `CARD = NONE`.
