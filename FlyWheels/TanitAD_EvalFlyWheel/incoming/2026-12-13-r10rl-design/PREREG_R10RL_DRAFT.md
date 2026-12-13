# PREREG R10-RL: one epoch of reinforcement fine-tuning of A1X-C's plan generator

**DRAFT, NOT SEALED.** Written 2026-12-13, before any R10-RL code, probe or run exists. The MM seals it, or not. Items marked **[MM]** or **[PI]** are open. Design and reasons: `DESIGN_R10RL.md`. Numbers: `SOURCES.md`.

## 1. Question and the one lever
Does one epoch of policy-gradient training of **only the last decoder layer** of A1X-C, on NAVSIM v1.1 PDMS, raise navtest PDMS while the rank key stays frozen?

* **Start and control:** A1X-C (`nt-a1x-cont-s0`), EMA weights at step 21,837. This is the sealed read step: 84.10 / 84.03 on navtest.
* **Trained:** the `gen` copy of `layers.3`, `adaln.3`, `r8_mod` slot 3 and `cascade.control_heads.3`. Nothing else.
* **Frozen:** the trunk and every other module, including a `rank` copy of the same layer that emits the confidence. **[PI]**
* **Inputs at inference:** vision, nav, measured ego motion. Unchanged. Labels and the human plan exist only at training time. No goal input and no situation-classifier output is added.

## 2. Fixed settings
| item | value |
|---|---|
| data | 99,400 navtrain pool clips minus **RL-HOLD**: 108 logs = 15 whole drives, drawn before any run (`PREREG_R10RL_STAGE0.md` sec. 3). One pass |
| candidates | top 16 by A1X-C's rank key + 4 random of the rest; G = 4; 80 chains per clip |
| chain | the deployed 2-label ladder; gamma 0.8 |
| exploration | additive, 2 scalars per sample and step; the dose chosen by stage 0 |
| advantage | reward minus group mean, **not** divided by the standard deviation; negatives set to 0; -1 where NC < 1, DAC < 1 or TTC < 1 |
| who may be positive | plan PDMS at least the human plan's PDMS, **and** NC, DAC, TTC each at least those of A1X-C's plan for the same candidate |
| loss | REINFORCE + 0.04 x KL to A1X-C over all 149 candidates. No imitation term |
| optimiser | AdamW, lr 5e-5, 100 warm-up updates, cosine, weight decay 0, clip 2.0, 64 clips per update (4 x 16) |
| read weights | EMA, decay 0.998, at the last update. No other checkpoint is read for the verdict |
| seeds | training seed 0; inference seeds 0 and 1 |

## 3. Stage 0: the probe. No training
**Sealed separately on 2026-12-13 as `PREREG_R10RL_STAGE0.md`. That file is binding; this section is kept as the draft it came from.**

Population: the 2,089-token selection sample, plus 20,000 pool tokens outside RL-HOLD for the fit in L1.

| id | measurement | pass |
|---|---|---|
| **P0 parity** | zero exploration reproduces A1X-C's 149 plans on 64 clips | bit-identical. Dropping `phi`, the split index or the offset must each break it |
| **R1 signal** | share of the 20 groups with any non-zero advantage | at least 30 %, at one of the three doses |
| **R2 reach** | mean of (best of 16 samples of the **picked** candidate) minus (its A1X-C plan). An oracle, never a capability | at least **+2.0**, both inference seeds. The smallest dose that passes R1 and R2 is used |
| **L1 direction** | predict from frozen features which of 8 small moves of the pick helps; apply the best predicted move, or stay; score it with the real simulator | gain at least **+1.0**, log CI-lo above 0 on the sample |

* L1's method is fixed now: ridge (penalty 1,000), boosted trees (80 rounds) and a 1-hidden-layer network (width 256); inputs = last-layer query at the pick, the plan, 4 rank-key gaps; fitted on pool tokens only. Moves at 4 s: +-0.75, +-1.5, +-3.0 m along, +-0.4 m across. It passes if **any one** of the three passes at a Bonferroni-corrected interval (98.3 %).
* Curve: fits on 5,000, 10,000 and 20,000 tokens.
* Known starting point, on A1 (post hoc, in-fan moves, 5,000 tokens): ridge +0.72 [-0.14, +1.80]. **These bars were set after seeing it.**

| stage 0 outcome | next |
|---|---|
| all pass | pilot, with the PI's go |
| P0 fails | build defect. Fix; no reading |
| R1 or R2 fails at all doses | **no pilot.** Next arm: regress each top-16 candidate towards its better fan neighbours (no sampler, no log-probability). The labels exist |
| R2 passes, L1 fails, curve **still rising** (20k minus 10k at least +0.2) | pilot allowed, **[MM]** decides. A probe's negative is not a proof |
| R2 passes, L1 fails, curve flat | **no pilot on A1X-C.** Next: the same stage 0 on R10-BEV's checkpoint |

## 4. Stage 1: the pilot and its stops
Probe set: 1,000 fixed RL-HOLD tokens, read at 20, 40, 60, 80 and 100 % of the epoch, paired with A1X-C on the same noise.

| stop | rule |
|---|---|
| K1 to K3 (divergence) | gradient norm, share of out-of-box states, parameter distance: each above **3x its own maximum** over a 40-update zero-learning-rate smoke. The three literals are written here before launch **[MM]** |
| **K4 safety** | NC, DAC or TTC separated worse at two consecutive probes |
| K5 harm | PDMS of the pick below A1X-C by more than 0.5, with CI-hi below 0 |
| K6 collapse | best-of-fan lower by more than 1.0 point, or endpoint spread below 60 % of A1X-C's |
| pace | median above **8.5 s** per 16-clip step over steps 200 to 1,200 |

A stopped run writes a latch file and cannot be resumed. It is reported as HALTED with the rule and the value.
**Dose check:** training reward on the sampled chains must rise by at least +1.0 point between the first and last tenth. If not, the run is UNDERDOSED, not a null.

## 5. Stage 2: the offline read
Two sets, read separately, never pooled: the **2,089-token sample** (30 logs) and **RL-HOLD** (5,000 tokens, at most 50 per log, 108 logs in 15 drives). Each at both inference seeds, against A1X-C on the same backend.

Reported for each: the pick, fan mean, 10th best, best of fan, every sub-score of each; the generator term G and the switch term S; all four metric families (strategic and distance keeping: UNAVAILABLE on the NAVSIM bridge, with the reason); every separated-worse row goes to the PI.

**OFFLINE-PASS, all of:**
1. RL-HOLD: mean gain of the pick at least **+1.0**; log CI-lo above 0 at both inference seeds.
2. Sample: mean gain at least **+1.0** over the two seeds. The interval is reported; it does not decide, because it is about +-1.0 wide on 30 logs.
3. Mean gain at least 2x the inference-seed floor of that set.
4. NC, DAC, TTC, EP: none separated worse, on either set, at either seed.
5. Best of fan not lower by more than 1.0 point. (A fan mean can be raised by collapse, so it never passes the arm alone.)

## 6. Stage 3: navtest
Only after OFFLINE-PASS. 12,146 tokens, both inference seeds, A1X-C **re-read on the same backend**.
**LEVER-PASS (unchanged from the plan):** CI-lo above 0 at log **and** drive level at **both** inference seeds; mean gain at least max(1.0, 2 x F_inf); none of NC, DAC, TTC, EP separated worse; and the CAP guard (no slice with n of 50 or more separated worse).
F_inf = difference of A1X-C's two seed means on this backend (0.07 on the old one).

## 7. Outcomes, committed now
| outcome | rule | next arm |
|---|---|---|
| **PASS** | LEVER-PASS | RL-s1 (seed 1) and SHUF (advantages permuted between clips), each a full epoch. "RL is a lever" needs RL-s1 to pass stage 2 and SHUF not to |
| **OFFLINE-PASS, navtest miss** | stage 2 passes, stage 3 does not | report as written. Next: a second epoch on all pool logs, only if the last two in-run probes were still rising; else stage 0 on the R10-BEV checkpoint |
| **KEY-MISMATCH** | G at least +1.0 **and** S at most -0.5 on RL-HOLD | retrain the selector on the new fan (DDv2 stage II). Before that, at zero cost: rank with the `gen` copy's own confidence |
| **NULL** | dosed, guard holds, gain below the bar | if train reward rose but held-out did not: stage 0 on R10-BEV's checkpoint (features). If held-out was still rising: one more epoch |
| **UNDERDOSED** | dose check fails, no stop | one arm with G = 8 and lr 1e-4 |
| **ADVERSE** | any guard row fails, or K4 | rows to the PI. Next: a **veto-only** arm, a quarter epoch (`H-RL-VETO-1`) |
| **HALTED** | K1, K2, K3, K5 or K6 | KL weight x5, restart from A1X-C |
| **FAIL-BUILD** | any control in sec. 8 misses | fix, relaunch. Not a result |

If several rows apply, the order is: FAIL-BUILD, HALTED, ADVERSE, UNDERDOSED, KEY-MISMATCH, then the rest.

## 8. Controls that must read as written
1. Zero reward, veto off: RL gradient **exactly 0.0** on every trained tensor.
2. Zero reward, veto on: non-zero, logged as "veto-only".
3. Bar above every reward, veto off: gradient **exactly 0.0**.
4. Bar below every reward: gradient equal **bit for bit** to the loss without the bar.
5. Middle bar: admitted share strictly between 0 and 1.
6. RL weight 0 for 50 updates: parameter change **exactly 0.0**. This makes A1X-C the exact control.
7. KL at step 0 below 1e-6.
8. Trained tensors: the optimiser's names equal the literal list; every one has a non-zero gradient; three named frozen tensors read exactly 0.0.
9. Stale labels refused; labels missing on more than 2 % of clips stop the run.
10. Human plan: NC = 1 and DAC = 1 on at least 95 % of clips, pooled.
11. Zero exploration reproduces A1X-C's fan bit for bit on the launch tree.
12. Read: A1X-C against itself = 0; shuffled pairing widens the interval; G + S = total to 1e-9.

Deliberate regressions that must make the gate FAIL: confidence head re-attached to `gen`; weight decay above 0; TTC removed from the veto; `phi` dropped.

## 9. Estimators
* Paired log-cluster bootstrap, 2,000 draws, seed 0; also drive-level on navtest. It answers "would other logs say this?". It does **not** answer "would another training run say this?". That needs RL-s1.
* Inference noise: two seeds and the floor above.
* All PDMS: NAVSIM v1.1, non-reactive open loop, T1 family. Best-of-fan is an oracle.

## 10. Cost
Stage 0 at most 3 Thor GPU-h. Pilot about 9.5 h (8 to 13). Offline read 1 to 2 h. All ESTIMATED. The PI's cost approval is needed for the pilot, at a cap of 8.5 s per step. **[PI]**

## 11. What not to conclude
* A PASS is one training seed on one base model.
* A NULL does not say RL fails on refc. It says this step, on frozen A1X-C features, with the old rank key, did not clear +1.0.
* A fan that improves while the pick does not is not a driving gain.

## 12. Open before sealing
1. **[PI]** frozen ranking copy; departures from DDv2; stage 0 and pilot go.
2. **[MM]** K1 to K3 literals. (RL-HOLD and the base checkpoint: fixed in `PREREG_R10RL_STAGE0.md`.)
3. Metric cache for the pool: done, 99,400 of 99,400 clips (2026-12-13).
4. The human plan for each **pool** token: the tool exists (`r10rl_inputs.py human`) and the sample's file is built; the pool's is not.
5. Gate profile `r10rl` with this file's blob.
