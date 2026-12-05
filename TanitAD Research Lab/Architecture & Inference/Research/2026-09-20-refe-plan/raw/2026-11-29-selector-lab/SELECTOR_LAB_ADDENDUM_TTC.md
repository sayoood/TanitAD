# SELECTOR LAB addendum: TTC / agent-aware checker ceilings (MM 2026-11-29, DESCRIPTIVE, T1)

MEASURED, CPU, `partB2_ttc.py` / `partB3_agent.py` (same loaders, pick rule and estimator as `partB.py`: veto = ORACLE tracked checker, all vetoed -> C1 pick; paired log-cluster bootstrap, 10,000 draws, seed 20260927, 136 logs). Control: the nc_dac rows equal PART_B `both|*` to < 1e-9. Rankings were fixed before the run. No navtest tuning.

C1 pick failure rates (T1, 12,146 tokens): NC 1.16 %, DAC 1.78 %, **TTC 4.67 %**.

| oracle checker | rank among survivors | dPDMS x100 [95 % CI] | dEP | dTTC | n switched |
|---|---|---|---|---|---|
| nc_dac | agg32 | +2.340 [+1.927, +2.791] | +2.55 | +0.42 | 336 |
| nc_dac | g0prog | +2.823 [+2.370, +3.305] | +3.91 | +0.21 | 4812 |
| ttc | agg32 | +2.450 [+1.959, +2.965] | +0.97 | +4.63 | 562 |
| ttc | pdac*g0prog | +2.663 [+2.172, +3.182] | +1.48 | +4.63 | 2782 |
| ttc | pdac*p_ep | +3.633 [+3.071, +4.227] | +4.08 | +4.63 | 9526 |
| nc | agg32 | +0.808 [+0.567, +1.061] | +1.10 | +0.38 | 140 |
| nc_ttc | agg32 | +2.466 [+1.966, +2.989] | +0.98 | +4.63 | 565 |
| nc_ttc | pdac*p_ep | +3.650 [+3.082, +4.251] | +4.10 | +4.63 | 9528 |
| dac_ttc | agg32 | +4.027 [+3.465, +4.628] | +2.44 | +4.58 | 741 |
| dac_ttc | g0prog | +4.586 [+3.998, +5.212] | +3.78 | +4.58 | 5030 |
| dac_ttc | p_ep | +5.529 [+4.949, +6.156] | +6.16 | +4.58 | 10095 |
| nc_dac_ttc | agg32 | +4.043 [+3.479, +4.647] | +2.46 | +4.58 | 743 |
| nc_dac_ttc | p_ep | +5.545 [+4.965, +6.176] | +6.18 | +4.58 | 10095 |
| nc_dac_ttc_c | p_ep | +5.597 [+5.013, +6.228] | +6.18 | +4.58 | 10095 |

Realistic i.i.d. errors on the TTC bit only (NC & DAC oracle), dPDMS x100, mean of 5 seeds:

| e_miss / e_fa | agg32 | g0prog | p_ep |
|---|---|---|---|
| 0.1 / 0.0 | +3.53 | +4.03 | +3.94 |
| 0.1 / 0.1 | +3.49 | +3.98 | +3.86 |
| 0.25 / 0.0 | +3.11 | +3.59 | +2.73 |
| 0.25 / 0.1 | +3.06 | +3.53 | +2.64 |
| 0.5 / 0.0 | +2.74 | +3.21 | +1.68 |
| 0.5 / 0.1 | +2.68 | +3.14 | +1.57 |

**Reading.**
- TTC is the largest single safety lever and was never in FILTER_ORACLE, which sized only the multiplicative zeros NC and DAC.
- A TTC oracle alone is worth +2.45, three times the NC oracle (+0.81).
- NC & TTC is about equal to TTC alone, so NC failures are almost all TTC failures too: one agent-aware checker covers both.
- Behind a TTC-aware checker, ranking by progress pays (+3.63 vs +2.45), so this is the route to progress without safety loss.
- With the NC & DAC oracle, a TTC bit that misses half the TTC failures still adds about +0.4.
- **Next arm:** realistic agent checker (t0 agents + forecast), `E:/Projects/TanitAD-artifacts/ttcveto/` (in progress).
- **Caveat:** an oracle is not a checker. Errors here are i.i.d.; real perception errors are correlated.
