# R10-SCR sealed navtest read (MM, 2026-12-10): ADVERSE

PI go: "Yes, run the read", shortly before 06:00Z 2026-12-10. It covers one read of R10-SCR (`nt-r10scr-s0`) at step 21,837, A1X-C's sealed read step (rulings D1/D2).
Read kit: `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-07-r10-arm-read/` at 36e701ca (rulings D1-D8(e)). Card: `PREREG_R10SCR.md`, sha256 feb3359a.
Evidence class: MEASURED. Tier: T1-family (NAVSIM v1.1 PDMS, non-reactive open loop, backend B_POD: RTX A5000 roll plus the pod CPU scorer).

| file | what |
|---|---|
| `R10_R10SCR_VERDICT.json` | the sealed verdict (status OK, outcome **ADVERSE**, every control PASS, no failed controls) |
| `PI_ROWS_R10SCR.md` | every separated-worse row (51), rendered from the verdict, and the four metric families per inference seed |
| `F_INF_A1XC.json` | the inference-seed floor from A1X-C's two reads (F_inf 0.0709 PDMS points) |
| `families/` | the paired four-family reads, R10-SCR minus A1X-C, at seeds 0 and 1 |
| `scores/` | per-token NAVSIM v1.1 sub-scores of R10-SCR at both inference seeds (12,146 tokens each) and their count guards |
| `diag_progress*.json` + `diag_progress.py` | CPU mechanism check: the length of the selected plan per token, R10-SCR vs A1X-C |
| `all_read.log`, `pod_r10_nt.out` | the dev read log and the pod driver's markers |

## Result

* PDMS 81.89 / 81.86 (seeds 0 / 1) vs A1X-C 84.10 / 84.03: paired delta -2.204 and -2.162. Both are separated at log level (136 logs) and drive level (44 drives). That is about 31 times F_inf.
* Sub-scores x100: EP -7.63 / -7.54 (separated worse, so the guard fails). NC +0.89 / +0.72 and TTC +1.98 / +1.62 are separated better. DAC is not separated.
* CAP guard fails on all_tokens, cap1, cap3_turn, cap3_turn_left and cap5_e_leaving.
* Four families, separated worse at both seeds: ADE +0.78 m, speed MAE +0.49 m/s, cross-track +0.15 m, TAC lon-correct -18.4 points. STRATEGIC and distance keeping are UNAVAILABLE on the NAVSIM bridge.

## Mechanism (MEASURED, CPU)

The selected 4 s plans are 2.71 m shorter than A1X-C's (17.40 vs 20.12 m). They are shorter by more than 0.5 m on 76 % of tokens. 4.7 % are near-stationary (under 1 m), against 1.3 % for A1X-C. R10-SCR drives slower: it traded progress for collision and TTC margin.

## Not attributed yet, and the next lever

The slower plans come either from the inference selector (the scorer's eval-mode rank key) or from the decoder (the scorer's gradient reaches it; q is not detached).
The discriminating experiment costs no training: read this checkpoint with A1X-C's rank key at eval. It needs a PI go for the pod GPU (about 1.8 h).
The card's named next arm down-weights EP. It assumes a safety-side failure, but the measured failure is on EP, so it is not run before the attribution read.
