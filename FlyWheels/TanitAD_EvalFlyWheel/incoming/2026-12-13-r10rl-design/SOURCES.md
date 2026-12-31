# SOURCES for DESIGN_R10RL.md and PREREG_R10RL_DRAFT.md

Mirror tip `8de223e7`. Paths are repo paths unless they start with `raw/` (this folder). GOALS / REG lines = the 2026-12-13 tip copies of `Project Steering/GOALS_AND_CLAIMS.md` and `MODEL_REGISTRY.md`.
Short names: LAB = `TanitAD Research Lab/Architecture & Inference/Research`; EVAL = `FlyWheels/TanitAD_EvalFlyWheel/incoming`.

## A. New CPU reads for this design (MEASURED 2026-12-13, post hoc, exploratory, no bar)
Inputs: A1's banked fans (`l7ns4_work/redump`, seed 0) and banked NAVSIM v1.1 sub-scores of all 149 candidates (`l7ns2_work/scores_*`), dev box. Scripts `raw/fan_reach.py`, `raw/dir_policy.py`. A1 EMA-12,478, not A1X-C. Checks: emitted pick = argmax of the key on 100 % of tokens; PDMS formula reproduced to 4e-8; own / oracle on the bank 85.98 / 99.01 = the L7-NS-4 card's values.

| number | value | where |
|---|---|---|
| sample (2,089 tokens): pick / fan mean / 10th best / best | 89.77 / 53.41 / 97.71 / 99.65 | `raw/reach_sample_s0.json` |
| bank (5,000 training tokens): the same | 85.98 / 49.00 / 96.21 / 99.01 | `raw/reach_bank.json` |
| best in-fan plan within 1 m of the pick (largest gap over 4 s) minus pick, sample / bank | +4.21 / +4.53 | `local."1.0".H_local` |
| the same within 0.5 m / 2 m, sample | +1.28 / +7.21 | same |
| 43 % of the oracle gap | 4.206 / 9.882 | arithmetic |
| fan failing NC or DAC, sample / bank | 38.4 % / 42.2 % | `fan_fail_gate` |
| top 16 failing NC or DAC, sample / bank | 10.2 % / 14.1 % | `top16_fail_gate` |
| median distance to the 3 nearest fan members, top 16 | 0.38 / 0.42 m | `nn4.median_nn_dist_m` |
| groups with EP-only spread: median spread | 0.0094 PDMS = 0.9 points | `raw/dir_policy.json` `groups` |
| groups where a safety term moves: median spread | 0.909 PDMS | same |
| share of signal from EP-only groups, released / proposed | 0.230 / 0.002 | `adv.std_bar0.95_vetoTTCFalse` / `adv.ctr_bar0.95_vetoTTCTrue` |
| TTC-only failures with a negative signal, released / proposed | 0.0 / 1.0 | same |
| net push to longer plans, released / proposed | +0.181 / -0.013 | same |
| groups with any signal, released / proposed | 42.1 % / 44.9 % | same |
| one-step direction, oracle, sample | +7.15 [5.70, 8.78] | `oracle_dir_gain` |
| one-step direction, ridge 1e3 from frozen query, sample (held-out logs) | +0.72 [-0.14, +1.80]; TTC +2.73, NC +1.12, EP -1.26, DAC -0.19 | `ridge1e3` |
| the same, 5-fold by log on the bank | +0.46 [-0.07, +0.98] | same |
| the same with shuffled labels | -1.27 [-2.00, -0.67] | same |
| gain against training logs 25 / 50 / 100 / 200 | -0.42 / -0.06 / +0.50 / +0.72 (mean of 5 draws; 1 draw at 200) | `curve` |

Limits: fan neighbours stand in for sampled chains; the bar is a constant 0.95, not the human's score; intervals are log-cluster bootstraps over 200 (bank) and 30 (sample) logs; three fitters tried, the best quoted (boosted trees +0.63, ridge 1e4 +0.39).

## B. Published (checked today on the banked PDF `2512.07745`, sha256 `076ce47e...`, p. 13 Tab. 9)
| row | NC | DAC | TTC | C | EP | PDMS |
|---|---|---|---|---|---|---|
| DiffusionDrive, own classifier | 98.2 | 96.2 | 94.7 | 100 | 82.2 | 88.1 |
| DiffusionDrive + V2's selector | 97.2 | 97.0 | 92.2 | 100 | 86.8 | 89.1 |
| DiffusionDriveV2 | 98.3 | 97.9 | 94.8 | 99.9 | 87.5 | 91.2 |

RL step with the selector design held = row 3 minus row 2: +2.1 PDMS, NC +1.1, DAC +0.9, TTC +2.6, EP +0.7 (derived). The plan's "EP +5.3, DAC +1.7" = row 3 minus row 1.

| number | class | source |
|---|---|---|
| stage I: 10 epochs, batch 512, lr 2e-4, 20 anchors x 4, 10 labels, gamma 0.8, veto on NC or DAC, bar = human's score, one decoder layer | PUBLISHED / PUBLISHED-CODE (INHERITED here) | LAB `2026-09-05-diffusiondrive-v2-analysis/RESULT.md` sec. 1.2, 1.3 |
| published NAVSIM RL gains +0.35 to +2.7 | PUBLISHED, INHERITED here | GOALS 16241 |
| ranking-side steps trade, 8 of 13 generator-side rows do not | PUBLISHED, INHERITED here | GOALS 16242; LAB `2026-10-18-ep-rl-lit/REPORT.md` sec. 2 |

## C. Earlier runs (MEASURED by others, INHERITED here)
| number | source |
|---|---|
| A1X-C navtest 84.10 / 84.03 (84.06); F_inf 0.0709; read step 21,837 | REG 6237, 6303; GOALS 18149 |
| target 88.1; LEVER-PASS | LAB `2026-12-04-refcv10-plan/REFCV10_PLAN.md` sec. 4.1 |
| R10-SCR -2.20 / -2.16; its weights under A1X-C's key 84.11 / 84.08 | REG 6303, 6304 |
| all later selector trainings | EVAL `2026-12-13-selection-ledger/SELECTION_LEVER_LEDGER.md` sec. 2 |
| top 16 holds 10.48 of 13.02; the pick is always in it | GOALS 18027 |
| trained head on the frozen query: CV +1.35 / +1.44, A-FAIL | GOALS 18041 |
| DDv2 port on refcv5-v2: spread 37.5 to 2.45 m; RL minus control +0.0056 [-0.0, +0.0123]; seed 1 diverged; chain 6.1 / 11.8 m from the deployed fan | LAB `2026-09-15-ddv2-rl-prep/RESULT.md` sec. 1, 5, 7.2 |
| refcv7 A0: stopped at 159 / 2,000; parameter distance 0.077 to 5.09; veto share 0.634; positives 1.8 % | LAB `2026-10-04-refcv7-ddv2-rl-posttrain/RESULT_RL_DIAG.md` sec. 2, 3 |
| refcv7 A0 timing: 31.54 s/step; forward 6.855, rollout 2.15, gradient 9.493 s; 32 windows, 468 chains, 10 labels | same folder, `SPEC_RL_A1.md` sec. 9; `SPEC_RL.md` D-1, D-11 |
| A1 settings: lr 5e-5, clip 2.0, KL 0.04, warm-up 100; never run | `SPEC_RL_A1.md` sec. 2 to 5; `HANDOFF.md` |
| the script's old gate pass was issued by hand | GOALS 16608 |
| REFe RL-S1 R0: +1.16, TTC -1.00, 58 of 59 | GOALS 16820 |
| veto alone improved feasibility; constant reward is a veto-only arm | GOALS 6207, 6201 |
| a fan floor can be raised by collapse | GOALS 6261 |
| label cost 1.50 CPU-s per 149 plans; 99,400 pool tokens; cache about 42 GB | EVAL `2026-12-04-r10scr-build/PREREG_R10SCR.md` sec. 8 S2, S4 |
| R10-SCR 11.018 s/step with 10 workers | REG 6300 |
| A1X-C-type step without labels 9.03 s | REG 6320 (R10-WPS's own run, same base; a stand-in for A1X-C) |
| 13,827,880 parameters in the 4-layer decoder copy | GOALS 18042 |

## D. Code facts (read at `8de223e7`)
Executed on the dev-box CPU with a tiny random refcv8-type build (20 base + 8 allocated candidates), `raw/hop_check.py`, `raw/hop_check.json` (MEASURED): H1 `TypeError ... unexpected keyword argument 'cand_src'`; H2 `anchor_state` gives 20 candidates where the fan has 28; H3 `_r8_phi` and the split index are `None` after a forward, and decoding the same state without `phi` raises nothing but changes the output (same-`phi` repeat: exactly 0.0). The modulation and control heads were perturbed by hand because a fresh build has them at 0, so the size of the change means nothing. Everything below was read, not executed.
| fact | file:line |
|---|---|
| sampler, decoder pass, detach after each layer | `stack/tanitad/refs/refc.py` 2988, 2858, 2932 |
| `cand_src` / `x0_offset` passed to the sampler | `refc.py` 3741 |
| `_r8_phi` set / cleared; split index cleared | `refc.py` 3545 / 4090; 4092 |
| control and confidence heads share `q` | `stack/tanitad/models/refcv6_diffusion.py` 304, `emit` 334 |
| `control_norm` (4.0, 3.0) m/s2 | `refc.py` 571 |
| rank key | `stack/tanitad/refs/refc_v3.py` 1176, 3144 to 3185, 3212 |
| capture hook, anchor state, x0 function, trainable list | `stack/tanitad/rl/ddv2_refcv7.py` 151, 180, 193, 68 |
| log-probability, advantage, veto value | `stack/tanitad/rl/ddv2_rl.py` 154, 444; 231; 102 |
| labeller entry, stale-label refusal | `stack/tanitad/refs/refcv10_labeller.py` 194; docstring |
| labels wired into the trainer | `refcv10_scorer.py` 304, 321; `stack/scripts/refc_v3_train.py` 3372, 7480 |
| R10-SCR gate profile (model for `r10rl`) | `stack/scripts/launch_gate.py` 1237 |

## E. ESTIMATED (with the arithmetic)
| number | how |
|---|---|
| frozen forward 3.4 s per 16 clips | 6.855 / 2 |
| labels 1.4 s per step | (11.018 - 9.03) x 101 / 149 = 1.35 |
| rollout and gradient 0.4 to 1.0 s | A0: 11.64 s for 32 x 468 x 10 chain-steps; ours 16 x 80 x 2 = 1/58, plus the KL pass on 149 candidates and fixed overhead |
| 5,675 steps, 1,419 updates | (99,400 - about 8,600) / 16; / 64. 8,600 = 100 x 99,400 / 1,154 logs |
| 9.5 h (8 to 13) | 5,675 x 6 s (5 to 8 s) |
| variants 8.5 / 4.7 / 24 / 11 to 13 h | the same model: 51 plans; half the clips; 746 plans; 10 labels at +1 to +2 s |
| plan shift at 4 s | sigma x 4^2 / 2 |
| about 3.4 M parameters in one layer | 13.83 M / 4 |
| sessions and line counts | judgement |

## F. HYPOTHESIS
* Pilot effect on navtest 0 to +1.5 points.
* Centring the advantage and adding TTC to the veto prevents REFe's trade on the generator side.
* More training clips raise the direction gain. The curve rises up to 200 logs; the pool has 1,154, which is beyond the 2x limit for extrapolation.
