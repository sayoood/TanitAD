# HANDOFF: the forecast-arm card (MM, 2026-12-01 ~11:45Z)

**Task:** write and freeze, by sha256, `PREREG_VAGT_FORECAST.md`: VAGT's FORECAST-LIMITED arm, named in `ART/vagt/card/AMENDMENT_D7_JOINT.md` §6.4 and §6 (last bullet).
- ⛔ Freeze it BEFORE any VT or VA head PDMS exists. At 11:45Z none does: VDAC s1 and VAGT shuf queue behind ENS1 (~17:40Z).
- Then no D7 result can shape it.
- Pre-registration design belongs to the MM (Opus), not an agent.

## Inputs already settled (MEASURED, landed)
1. **Frame count = THREE** (t0, t0 − 0.5 s, t0 − 1.0 s), set by PREREG_HIST §4 HISTORY-WEAK (row H-HIST-ORACLE-1, 9e57441f).
   - The card cites that rule. It does not re-decide the count.
2. **HIST's caution, to be stated in the card's §0:** kinematic history of ≤ 1 s reaches NONE of the a0m → d0m residual (closure ρ < 0).
   - So the arm's realistic target is the **a0m level** (an observable velocity), not d0m. D7 §6.4's phrase *"the forecast is the measured dominant residual"* oversells it: that residual needs a context-conditioned learned forecaster.
   - The card's bars must be set against a0m cells (+2.349 agg32 / +2.806 prog, dac_nc_ttc), never d0m.
3. **Navtest frames:**
   - t0 − 0.5 s is done (`NTPREV_RESULT.md`: 12,140 / 12,146; 6 tokens are OpenScene release gaps).
   - t0 − 1.0 s is DONE at 11:50Z (`NTPREV10_RESULT.md`): **12,134 / 12,146 tokens have all three frames**.
   - The 12 gap tokens (6 per offset) come from the same 6 unreleased keyframes.
4. **Trainval coverage without a download:** 3-frame-ready keys POOL50 34,199 / 49,841 (68.6 %), HC40 2,330 / 3,482 (66.9 %) (`probe/pred_probe10.out`).
   - The card declares this training-pool restriction.
   - Full coverage = a fresh archive stream (~680 GB). That needs a PI go; the go has NOT been given.
5. **The missing-history rule is pre-registered here, once, for both offsets.** The candidates:
   - repeat t0;
   - the nearest earlier frame with its true dt;
   - C1's pick for that token.

   Report n either way.

## Still to read before writing (in this order)
- `ART/vagt/card/PREREG_VAGT_TRK.md`: VA's head, its trunk (frozen), its MF-T bits and its calibration (HC40). The forecast arm keeps all of these except the input frames.
- `AMENDMENT_D7_JOINT.md` §1–§6: the composition with VT, and the bars P1, P2, G and R. The forecast arm is read composed with VT, under these same bars.
- `ART/vagt/card/MM_DECISIONS.md`, `OPEN_DECISIONS.md`.

## Card must carry
- §0: a disclosure of everything the MM has seen, including HIST.
- Arms: the forecast arm itself, a seed replicate, a **shuffled-history control** (history frames from another token; it must lose), and a **repeat-t0 control** (zero motion; it must equal the single-frame VA head within noise, or the arm is not using history).
- The launch gate (`launch_gate.py` G-DVB entry for any new flag).
- Four metric families.
- Outcomes in precedence order, each naming its next arm, with the context-conditioned learned forecaster as the named next lever for the residual.

**Never touch:** frozen cards (PREREG_*, AMENDMENT_*), `ttcveto/mft/*`, `vagt/confirm/*`, `vdactrk/confirm/*`.
