# v8F flagship: deep review against the original goals (2026-12-23)

Asked by the PI on 2026-12-23. Reading version: `index.html` in this folder (built by `build.sh`). This file holds the verdicts and the source of every load-bearing number. Register state read: commit 4ff8cc83. Zero GPU; no new measurement was made for this review.

## Verdicts

| question | verdict | basis |
|---|---|---|
| World-model approach suitable for driving? | **NOT PROVEN** | The matched with/without ablation failed its bar (`H-MINI-WM-1`, T0). The world model as plan ranker by goal distance failed (`H-V8F-BETA-1`, T0; also with the true goal). Its states explain nothing of the planner's errors (`H-V8F-PROOF-286`, T0). A planner on imagined gaps is slightly worse than constant-speed extrapolation of the lead (`H-V8F-PROOF-91`, T1-kin). By design v8F does not read its world model at inference. |
| Hierarchy valid? | **PARTLY PROVEN, T1-kin** | Six seeds, equal capacity (`H-V8F-PROOF-287`): lateral and tactical rows separated better, critical windows separated better, ADE6 on all windows NOT separated, longitudinal no difference. Holds at night (`-289`) and on unseen intersections (`-290`), not on highway. NAVSIM: `H-HIER-1` UNDECIDED by PI ruling of 2026-12-21, neither refuted nor passed. |
| Original goals | **NONE MET** | T2 read NOT-DOMINANT (`D-V8F-T2-DOM-1`); v8F has no NAVSIM read; no end-to-end Thor latency for v8F (`H-V8F-PROOF-98` is a pod-GPU proxy after the encoder). |
| JEPA literature | **SUPPORTS, conditionally** | See the literature table. No capacity-matched, multi-seed hierarchy-against-flat result in simulated driving with camera feedback was found. |

## Load-bearing numbers

All MEASURED (ours) unless marked PUBLISHED. Intervals are 95 %; the estimator is the one named in the register row.

| number | tier | source |
|---|---|---|
| M2b − M1 (with − without the H-JEPA auxiliary), 6 s ADE −0.0713 [−0.1548, +0.0100] / +0.0302 [−0.0244, +0.0846] m | T0 | `H-MINI-WM-1`; `MODEL_REGISTRY.md` §17 |
| World model as ranker − planner: +2.084 / +2.225 m; with the true goal latent about +1.2 m | T0 | `H-V8F-BETA-1` |
| Imagination audit: 0 of 45 decided rows IMAGINES, 9 COPIES, 36 UNREADABLE | T0 | `H-V8F-IMAG-1` |
| Imagined-gap planner − extrapolation, four bases: +0.013 [+0.004, +0.024] unsafe rate | T1-kin | `H-V8F-PROOF-91` |
| DAG − FLATDAG, six seeds: critical ADE6 −0.195 [−0.340, −0.046] m; all windows −0.092 [−0.199, +0.016]; cross-track −0.165 [−0.240, −0.090] m; heading −1.76 [−2.44, −1.19] deg; joint manoeuvre error −0.104 [−0.154, −0.059]; speed −0.087 [−0.219, +0.044] m/s | T1-kin | `H-V8F-PROOF-287` |
| Night heading −1.755 [−2.829, −0.833] deg; unseen roads −2.689 [−5.042, −0.369]; intersections −5.871 [−9.266, −2.873]; highway +0.894 [−1.034, +3.800] | T1-kin | `H-V8F-PROOF-289`, `-290` |
| A quarter of the clips +0.1108 [−0.1505, +0.3822] m; an eighth +0.4311 [+0.1627, +0.6845] m (critical windows, 6 s ADE) | T1-kin | paper v12, data-efficiency section |
| Crawl share against P10 +0.4073 / +0.4041; lateral rows better at both seeds | T2, 48 scenes, 93 starts | `D-V8F-T2-DOM-1` |
| Tactical shuffle on R10-H −21.48 / −20.65 PDMS; oracle 4 s goal +1.349 / +1.197 | T1-family, navtrain sample; the goal is a T0 oracle | `D-R10S3-MECH-READ-1` |
| R10-H − A1X-C on navtest −0.26 / −0.34 PDMS, log interval includes 0 | T1-family, one training seed | `D-R10S3H-NAVTEST-READ-1` |
| Veto-only RL 85.19 / 85.04, +1.107 [+0.808, +1.420] / +1.015 [+0.740, +1.320] | T1-family, one training seed | `D-R10RL-VETO-NAVTEST-1` |
| REFe P6 91.20 [90.41, 91.98]; best of its 64 proposals 97.90; regret 6.70 [6.14, 7.30]; 355 of 384 zero picks are selection failures | T1-class; the best-of-64 is an oracle ceiling | `D-P6-SELQ-1` |
| A1 fan headroom 10.09 PDMS; scorers without a future missed their bars (L7-NS-0, L7-NS-2, R10-SCR, SCR-REWEIGHT stage A: +1.01 mean, seed 0 not separated) | T1-family; headroom is an oracle ceiling | `E-NS-HEAD`, `L7-NS-0`, `L7-NS-2`, `D-SCRRW-A-READ-1` |

## Four metric families

This review makes no new read. LONGITUDINAL, LATERAL and TACTICAL are quoted above from `H-V8F-PROOF-287`. STRATEGIC is NOT A CONTRAST there: both arms carry the same strategic level and differ only in what the operative level reads. PDMS rows are not a substitute for the families; each named read carries its own.

## Literature, checked against the banked PDFs

| work | number used | place |
|---|---|---|
| ActWorld-JEPA 2611.16579 | 87.1 (neither module), 90.5 (plan-conditioned futures), 94.1 (plus re-ranking) PDMS; the v1 selector was calibrated with aggregate navtest feedback | Table 5; pp. 1 and 17 |
| WA-JEPA 2608.20974 | 91.8 PDMS; 91.7 against 91.1 EPDMS without future supervision; V-JEPA 2 start 89.5, DINOv3 83.8 EPDMS; HUGSIM 0.4462; its 10 seeds vary inference only | Tables 2, 3, 4, 7 |
| Auto-JEPA 2607.29031 | 91.3 PDMS; 52.6 with the intent replaced by a fixed codebook entry; EPDMS 89.1 holds under the updated evaluator only (85.6 under the first one) | Tables 1, 2, 3 |
| AD-E2E-JEPA 2609.34085 | 80.2 to 85.4 EPDMS | p. 1 |
| Drive-JEPA 2601.22032 | V-JEPA 2 86.1, DINOv2 76.1, own video pretraining 89.0 PDMS | Table 5 |
| DriveVLA-W0 2510.12796 | 28.8 % lower ADE at 70 M frames | Table 3 |
| HWM 2604.03208 | flat 98 M 35 / 15 %, hierarchical 94 M 78 / 61 % | Table 16 |
| H-JEPA 2610.06805 | 39.3 / 73.3 / 63.3 % for 2 / 3 / 4 levels; separate flat model 18.0 % | Table 1 and its text |
| Orbis 2 2607.15898 | mIoU 49.39 against 47.16; FVD 209 against 185; FVD slope 47.9 against 96.6 | Table 8 |
| Drive-HWM 2609.03572 | 93.8 / 93.0 / 90.2; the text gives 93.3 for the full model | Table IV |
| Mind the Gap 2607.12547 | 38.7 / 52.7 / 64.0 % | pp. 3 and 5 |
| Plan Where You Land 2612.04158 | 9.6 / 24.1 / 50.0 % | Table 2 |
| Forward Proposals, Backward Anchors 2612.19224 | 19.2 / 69.0 / 96.3 % | Table 1 |

Our own encoder test reads the other way for static scene content: DINOv3 better than V-JEPA 2 on 9 of 9 point estimates, 6 separated (`E-DEC-68`, T0). It is not a planning test.

## Plan

1. **World model as plan scorer** (`H-V8F-WMSCORE-1`, proposed). Bench: REFe P6's 64 proposals with stored true sub-scores. Arms: imagined future per proposal; the same head without a future; imagined futures with proposals exchanged; motion extrapolation only; true future frames as the ceiling. Bar: at least +1.0 PDMS on held-out navtrain logs at two training seeds, interval above 0, better than the head without a future, no safety term separated worse; then one navtest read. PASS: the world model enters the flagship. FAIL with a passing ceiling: train encoder and predictor with the planning loss. FAIL of the ceiling too: the claim leaves the paper until the data ladder of step 4 shows a gain. Cost is not measured; a timing trial comes first.
2. **Hierarchical driving score**: veto-only RL seed 1 (PI go of 2026-12-23), the same recipe on the hierarchical build, a predicted 4 s goal point, drivable area. Bars 88.1, then 91.2.
3. **Speed control in the hierarchy**: speed targets relative to current speed, stop perception, encoder fine-tuning with distance and closing-speed losses. Bar: speed and along-track better than flat, three seeds, highway not worse; T2 crawl share no worse than P10.
4. **Join and scale**: one flagship; data ×1, ×3, ×10 and a size ladder; with and without the world model at each rung; V-JEPA 2 against DINOv3 on planning.
5. **Dominance proof**: navtest, NAVSIM v2, T2 and HUGSIM, Thor end to end, data curve against a published baseline, hierarchy-off control at the final scale (PI decision), three training seeds, four families.

Every GPU step waits for its own PI go (power pause of 2026-12-21). The hierarchy stays in every driving arm.

## Owed

* Paper v12 still prints the all-windows interval [−0.168, −0.025] and the name `HIER-DOMINATES`; row `H-V8F-PROOF-287` holds the re-read. Owner: the v8F coordinator session.
