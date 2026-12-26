# Which lever is next for plan selection? The measured record, and one correction (MM 4a3d05, 2026-12-13)

**Written before any SCR-REWEIGHT data exists.** It changes no sealed bar, estimator or outcome row. It replaces one thing: the *named next arm* of two R10-SCR cards.

## 1. The correction
* `PREREG_R10SCR_SELFIX.md` and `PREREG_SCR_REWEIGHT.md` name "a listwise / pairwise ranking loss for the heads in place of the pointwise BCE" as the next training arm (MODEL_REGISTRY sec. 23 repeats it).
* That contradicts our own plan and our own measurements, which I did not check when I wrote those cards:
  * `REFCV10_PLAN.md` L2, Risks: "Per-term pointwise heads, never a rank loss".
  * `PREREG_R10SCR.md` sec. 1: "one new pointwise BCE loss term (never a rank loss)".
  * REFe trained two ranking losses, and both lowered the score (sec. 2, rows T and P).
  * The published gain of a margin-rank loss is +0.2 PDMS (DiffusionDriveV2, 2512.07745 Tab. 8 M1 -> M2, on a reduced-epoch base; PUBLISHED, read via `2026-09-05-diffusiondrive-v2-analysis/RESULT.md`). Our lever bar is +1.0.
* **Ruling: the ranking-loss arm is WITHDRAWN as the next arm. It is not proposed to the PI.** It is not refuted on refc: nobody trained it there.

## 2. What each trained selector did (MEASURED; delta PDMS x100 against its matched control)
| attempt | trained part, loss | delta PDMS | NC / TTC | EP | source (GOALS row) |
|---|---|---|---|---|---|
| REFe SFT-4 B u400 (REFe's first PDM-trained scorer) | scorer only, per-term | **+3.79** [3.05, 4.54] | +0.81 / +1.94 | +4.50 | `D-REFE-SFT-4` |
| L7-NS-0 to L7-NS-3 | re-rankers on A1's frozen fan | -0.46 to +1.41, no bar met | TTC up (NS-0) | down (NS-0) | registry sec. 18 |
| L7-NS-4 Stage A | trained head on frozen query | CV +1.35 / +1.44; A-FAIL (bar 2.0) | | held-out cell 0/0 separated worse | `D-L7NS4-STAGEA-1` |
| **R10-SCR** | heads + decoder + trunk, pointwise BCE, online labels | **-2.20 / -2.16** | +0.89 / +1.98 (s0) | **-7.63** (s0) | `D-R10SCR-READ-1` |
| REFe Level 2 | scorer stack on frozen trunk, pointwise per-term | -2.68 at best (OOF) | +0.2 / +0.5 to +0.9 | **-7.1 to -10.1** | `H-REFE-LEVEL2-1` |
| REFe Level 3 | the same through a LoRA trunk | -2.65 at best (OOF) | +0.2 / +0.5 to +0.8 | **-7.3 to -9.2** | `H-REFE-LEVEL3-1` |
| REFe SCORER-FT **T** | ranking loss (EP pairs + gate pairs) | **-0.90** [-1.20, -0.59] | -0.77 / -2.11 | +0.94 | `H-SCORERFT-1` |
| REFe SCORER-FT **P** | ranking loss anchored on the pick | **-2.55** [-3.05, -2.09] | -1.27 / -4.07 | +0.64 | `H-SCORERFT-2` |

Tiers differ: REFe's rows are navtest PDMS after its tracker, or out-of-fold navtrain (Levels 2 and 3); refc's are NAVSIM v1.1 PDMS, non-reactive open loop. Signs compare; sizes do not. One training seed per arm, except Level 2 (two) (H-ESTIM-SEED-1).

**The pattern.** After the first scorer (SFT-4), every further scorer training slid along one trade: pointwise losses bought safety with progress (three of three), ranking losses bought progress with safety (two of two). None improved both. The published selector shows the same trade: on DiffusionDrive, V2's selector alone moves EP 82.2 -> 86.8 but NC 98.2 -> 97.2 and TTC 94.7 -> 92.2; only the version with reinforcement learning holds all three (2512.07745 Tab. 9, PUBLISHED, via the same analysis). *Why* is a HYPOTHESIS: the scorers do not separate safe from unsafe plans well enough near the boundary (`D-REFE-SAFETYMISS-1`), so any loss only moves the operating point.

## 3. New reading: R10-SCR's scorer never ranked well, even in training
From the trainer log (`R10SCR_INRUN_PICK.json`, 251 logged rows of 16 training clips; in-sample, training-forward fan, never a navtest number):
* Its pick scored 77.5 in the first rows, then 84 to 88. Over steps 18,740 to 24,956 it averages **86.9 [85.9, 87.9]** (bootstrap over logged rows), against **98.9** for the best surviving plan: 12.0 points left on the table on data it trains on.
* The later bins do not rise steadily (86.5, 88.2, 86.5). So the miss is not a train-to-test gap, and more steps of the same loss are unlikely to close it.
* The log does not hold A1X-C's own pick on the same clips, so this says nothing about which key is better in training.

## 4. What follows, per SCR-REWEIGHT stage A outcome (committed before its data)
| stage A outcome | next step |
|---|---|
| PASS | unchanged: freeze the weights, ask the PI for the one navtest confirm read |
| NULL / ADVERSE | the heads stay out of S3. **No scorer-loss arm is proposed.** Next score lever: L6, below |
| NULL_NO_HEADROOM | unchanged: the limit is the fan, which also points to L6 |

**L6: reinforcement fine-tuning of the plan generator** (`REFCV10_PLAN.md` L6; DiffusionDriveV2 stage I), as a 1-epoch pilot with the safety guard. It changes the plans themselves, not the choice among them, so it does not sit on the trade of sec. 2.
* For: +2.1 PDMS on DiffusionDrive (PUBLISHED, derived from 2512.07745 Tab. 9, with the same selector on both sides: TTC +2.6, NC +1.1, DAC +0.9, EP +0.7). *Corrected 2026-12-13, RETR-2026-12-13-L6FACTS: this line first said "mostly EP and DAC".* refc's decoder uses DiffusionDrive's mechanism (`R8-DD-CONFORM-1`).
* Against: REFe's RL on its *scorer* gained +1.16 PDMS but was stopped by its safety guard, TTC -1.00 (`D-REFE-RLS1-R0`). The guard travels with the pilot.
* Scoring cost, ESTIMATED: Thor labels 149 plans in 1.50 CPU-s per clip (MEASURED, `PREREG_R10SCR.md` S2). 80 plans per clip over 99,400 clips cost at most that, so **at most 41 CPU-h**, about 4 h on 10 workers. The plan called this "large"; it is not.
* Not known: the GPU cost per step (no smoke run exists). The rollout and the truncated loss exist for refcv7 (`stack/tanitad/rl/ddv2_rl.py`, `ddv2_refcv7.py`); not built are the refcv8+ binding, the NAVSIM reward hook and the gate profile. *Corrected 2026-12-13, same entry.*
* **Design: done** (`../2026-12-13-r10rl-design/`): a training-free probe first, the pilot only if the probe passes. The probe is built, not run; next are its missing inputs and the PI's go.

## 5. What this note does not say
* It is not evidence that a ranking loss fails on refc; it is a prior, from another model, against spending about 38 Thor-h (12,478 steps at R10-SCR's MEASURED 11.0 s/step) on it.
* It does not rank L6 above R10-BEV, which is training now, or above S3, which tests the hierarchy.
