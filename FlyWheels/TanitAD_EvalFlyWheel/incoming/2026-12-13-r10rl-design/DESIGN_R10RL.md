# DESIGN R10-RL: reinforcement fine-tuning of refc's plan generator on NAVSIM (lever L6)

Date 2026-12-13. Design only: no GPU, no training, no code changed. Mirror tip read: `8de223e7`.
Every number has its class and source in `SOURCES.md`. New CPU reads made for this design are in `raw/`.
"Points" = NAVSIM v1.1 PDMS x100. All PDMS here are non-reactive open loop (T1 family).

## 0. Recommendation

**Build it in two steps. Commit only to the first step now.**
1. **Step 1 (now): the binding and a training-free probe.** It costs at most about 3 Thor GPU-h and 2 CPU-h (ESTIMATED). It tells us whether RL has anything to learn from.
2. **Step 2 (only if the probe passes): the 1-epoch pilot.** It costs about 8 to 13 Thor-h (ESTIMATED).

**Do not launch a blind 1-epoch port of DiffusionDriveV2 (DDv2).** Three measured reasons:
* **The published recipe has already been ported to refc twice, and it failed twice** (sec. 1). The failures have known causes. One more copy of the recipe would repeat them.
* **The headroom is there.** On A1, a plan within 1 m of the picked plan (over 4 s) is better by **4.2 points** on the sample and **4.5** on training clips (oracle, MEASURED). That is 43 % of the whole-fan oracle gap on the sample.
* **But we do not know that frozen A1X-C features can tell which nearby plan is better.** A small probe on 5,000 clips recovered **+0.72 [-0.14, +1.80]** of a possible +7.15 on held-out logs. It gained TTC and lost EP (MEASURED, post hoc). This is the largest unknown.

My expectation for the pilot on navtest is 0 to +1.5 points (HYPOTHESIS). The bar is +1.0. The published +2.1 is not a forecast for us (sec. 2).

**Why still worth step 1.** The probe is cheap, it can stop the lever early, and it can be re-used on any later checkpoint (R10-BEV, S3). Nothing else in the plan improves the plans themselves.

## 1. What the programme already did with RL (the brief's search found more than expected)

| attempt | what ran | result | cause |
|---|---|---|---|
| P-RC21, 2026-08-29 | RL on an early REF-C | EXIT C | safety threshold flagged human driving (`H-RL-THRESH-1`) |
| `ctrl_const`, 2026-09-05 | refcv3, constant reward, veto only | plan feasibility **better** | the veto alone helps; the composed reward undid it (`H-RL-VETO-1`) |
| **DDv2 port, 2026-09-15** | refcv5-v2, released recipe, 600 steps, 2 seeds | **FAILURE** on the primary, and harm on T1 | the released **imitation term** collapsed the fan by 93 % (37.5 m to 2.45 m). RL against its matched control: +0.0056, not separated. Seed 1 diverged |
| **WP-RL A0, 2026-10-04** | refcv7, released recipe on Thor | stopped at step 159 of 2,000, no eval | **policy drift**: lr not rescaled for a 16x smaller batch, no anchor to the start model, clip never bound |
| WP-RL A1, 2026-10-11 | lr 5e-5, clip 2.0, KL anchor, kill switches | **specified and tested, never run** | Thor was busy |
| RL-S1 R0, 2026-10-14 | REFe, RL on the **scorer** | +1.16 PDMS, **TTC -1.00**, killed by its guard | ranking-side step; the scorer generalised "longer is better" (`D-REFE-RLS1B-1`) |

**Corrections to our own documents (please route to the owner):**
* The ledger says the rollout and the reward loss are "not built". **They are built and tested for refcv7**: `stack/tanitad/rl/ddv2_rl.py`, `ddv2_refcv7.py`, `stack/scripts/ddv2_rl_refcv7.py`. What is missing is the binding to refcv8+ models, the NAVSIM reward hook, and a gate profile.
* `REFCV10_PLAN.md` L6 says the +2.1 is "almost all EP (+5.3) and DAC (+1.7)". Those are the changes from DD v1 to the full V2, selector included. **With the selector design held, the RL step gave TTC +2.6, NC +1.1, DAC +0.9, EP +0.7** (2512.07745 Tab. 9 p. 13, checked on the PDF). RL's published signature is safety, not progress.

## 2. The counter-evidence, head-on

* **`D-REFE-RLS1-R0` (TTC -1.00).** That arm updated the ranker. `D-RL-NAVSIM-PRIOR-2` found that ranking-side steps trade EP for safety, and that 8 of 13 published generator-side steps do not. This favours L6, but it is a pattern across papers, not a proof for refc.
* **A second trade mechanism exists in DDv2's own loss, and it would hit refc.** I measured it on A1's banked fan (sec. 5). The released loss gives TTC failures no negative signal at all, and on refc's fan it pushes plans longer. Copying the loss could reproduce REFe's TTC loss on the generator side. Sec. 5 removes both defects.
* **`D-RL-NAVSIM-PRIOR-1`.** Published gains from bases of 87.6 to 94.1 are +0.35 to +2.7. Our base is 84.06. The larger published gains start from weak bases, so base level is not against us.
* **DDv2's +2.1 was never read with the old ranker.** Its selector is trained after RL, on the new fan. Our pilot keeps the old rank key. No published number covers that case.
* **DDv2 used 10 epochs.** One epoch at a lower learning rate is a smaller dose. The card therefore carries a dose check, so that a null can be read.

## 3. Question 1: what is trained, what is frozen

* refc's generator is the sampler pass `_sample` -> `_decode_ctrl` (`stack/tanitad/refs/refc.py:2988`, `:2858`). It runs 4 decoder layers. Each layer has its own control head (`CascadeHeads`, `stack/tanitad/models/refcv6_diffusion.py:304`).
* **The query is detached after every layer** (`refc.py:2932`). The emitted plan is the last layer's output. So the RL gradient can reach **only the last layer**: `layers.3`, `adaln.3`, the fourth slot of `r8_mod`, `cascade.control_heads.3`, and `time_mlp` through `adaln.3`. DDv2's RL decoder is also a single layer, so this matches the published setup.
* **Problem: the last layer also produces the confidence** (`refcv6_diffusion.py`, `emit`: both heads read the same `q`). If RL changes `layers.3`, it changes the ranking too. The generator and the ranker would then move together, and the result could not be attributed.
* **Design: split the last layer.** Deep-copy it.
  * `gen` copy: trained. Its control head emits the plan.
  * `rank` copy: frozen at A1X-C. It emits the confidence and the query that `blended` reads.
  * Cost: about 3.4 M extra frozen parameters (ESTIMATED: a quarter of the 13.83 M measured for the 4-layer stack) and one more layer per pass at inference. **This is a small architecture change, so it needs a PI ruling.**
* Everything else is frozen and in eval mode: trunk, BEV, agents, tactical heads, layers 0 to 2, all selection terms.

**How the gate sees it**
* The optimiser must hold exactly the declared `gen` tensors. The zero-gradient gate lists only what the optimiser holds, so it would not notice a frozen tensor. **G-DVB therefore gets a new entry that compares the set of trainable names with a literal list.**
* G-LIVE must show a non-zero gradient on every `gen` tensor, and exactly 0.0 on three named frozen tensors (one trunk, one layer-2, one `rank`).
* Deliberate regression: re-attach the confidence head to the `gen` copy. The gate must fail.

## 4. Question 2: is there a usable log-probability today?

**Yes for refcv7. No for A1X-C. The missing hop is the binding, not the mathematics.**
* Exists: `ddim_logprob_step` and `chain_step_logprob` in `stack/tanitad/rl/ddv2_rl.py:154`, `:444`, pinned bit for bit to the released code. `make_x0_fn` (`ddv2_refcv7.py:193`) re-drives refcv7's own sampler pass.
* `R8-DD-CONFORM-1` says refcv8 matches DD **v1**. It also says the v2 additions are absent. So `refc.py` itself has no log-probability.

Four hops break on A1X-C. **H1 to H3 were run** on a tiny random refcv8-type model on the CPU (`raw/hop_check.py`); H4 is from reading the code:

| hop | where | effect |
|---|---|---|
| H1 | the capture hook has no `cand_src` / `x0_offset` arguments (`ddv2_refcv7.py:151`). refcv8+ passes both (`refc.py:3741`) | raises `TypeError`: loud (MEASURED) |
| H2 | `anchor_state` builds the 117 base anchors only (`ddv2_refcv7.py:180`). A1X-C emits 149 = 117 + 32 allocated | wrong shape: 20 of 28 candidates on the tiny model (MEASURED) |
| **H3** | the tactical modulation `_r8_phi` and the split index are **cleared at the end of every forward** (`refc.py:4090`, `:4092`). `make_x0_fn` runs after that | **silent** (MEASURED: both are `None` after a forward; decoding without `phi` raises nothing and changes plan and confidence). RL would train a policy without its tactical conditioning. Only the parity test can catch it |
| H4 | the trainer reads PhysicalAI windows and a proxy reward (`ddv2_rl_refcv7.py`) | wrong data and wrong reward |

**So the build is medium, not large.** The refcv7 parity instrument `native_sample` is re-used: at zero exploration the chain must reproduce A1X-C's fan bit for bit.

**Which chain.** DDv2 trains on 10 labels (18 down to 0) and deploys 2. We train on the **2 deployed labels** ([10, 0]). On refcv5-v2, the 10-label chain moved the plans by 6.1 m (no clamps) to 11.8 m from the deployed ones (MEASURED). Two labels also cost a fifth of the decoder passes. This is a declared deviation.

## 5. Question 3: exploration, grouping, advantage, reward

### 5.1 Which candidates
DDv2 has 20 distinct anchors. refc has 149, and many are near copies: in the top 16, the 3 nearest neighbours are at a median of 0.4 m (MEASURED).
* **Use 20 candidates per clip: the top 16 by A1X-C's own rank key, plus 4 drawn at random from the rest.** G = 4 samples each. That is 80 chains, the same as DDv2.
* Why the top 16: the pick is always inside it, and it holds 10.48 of the 13.02 points of headroom (MEASURED, `D-L7NS4-SEAL-1`).
* It also cuts the failure mass. 38 to 42 % of the full fan fails NC or DAC, against 10 to 14 % of the top 16 (MEASURED). In the failed refcv7 run 63 % of samples were vetoed.
* The KL anchor covers **all 149** candidates, so the ones we do not sample cannot drift unseen.

### 5.2 Exploration
* DDv2 multiplies the plan by (1 + 4 % noise). refc's state is a **residual** on a kinematic prior. Where the residual is near 0, that noise explores almost nothing (`SPEC_RL.md` D-2).
* **Use two additive scalars per sample**: one constant offset in longitudinal acceleration, one in lateral acceleration. The path stays smooth, which is the published reason for two scalars.
* **The likelihood becomes exact**: a 2-D Gaussian on the slot-mean of the state. DDv2's likelihood does not match its own sampler.
* Dose: three levels fixed in advance, longitudinal sigma 0.0625 / 0.125 / 0.25 m/s2, lateral 0.025 / 0.05 / 0.10. Alone, these move the plan at 4 s by 0.5 / 1 / 2 m along and 0.2 / 0.4 / 0.8 m across (sigma x t^2 / 2). The probe picks the smallest level that passes (card sec. 3).

### 5.3 Advantage: two changes, both measured
Proxy on A1's 5,000-clip bank: each top-16 candidate with its 3 nearest fan members stands in for a group of 4. Real chains may differ; the probe re-measures this.

| | released form | proposed form |
|---|---|---|
| share of signal from groups where **only EP** differs (median spread 0.9 points) | **23 %** | **0.2 %** |
| TTC-failing samples (NC and DAC fine) that get a negative signal | **0 %** | **100 %** |
| net push towards longer plans (+1 = all longer) | **+0.18** | **-0.01** |

(Bar fixed at 0.95 in both columns, as a stand-in for the human's score.)
* **Cause 1: the division by the group's standard deviation.** It scales a 0.9-point EP difference up to the same size as a 90-point safety difference. **Change: centre only, no division.** The signal is then in PDMS units.
* **Cause 2: negative advantages are cut to 0, and only NC and DAC have a veto.** A TTC failure is never pushed away. **Change: the veto (-1) fires on NC, DAC or TTC.**
* Known risk of this form: most of the signal is now safety, so plans could get slower. EP stays in the guard, and the in-run probe watches it.

### 5.4 Reward and the safety rules
* Reward: PDMS = NC x DAC x (5 TTC + 5 EP + 2 C) / 12 from the existing labeller (`refcv10_labeller.py`, `OnlineLabeller.label`). No new scoring code.
* **Both** safety rules are used:
  1. **The bar.** A sample gets a positive signal only if it scores at least as well as the human's own plan, scored in the same call (DDv2's rule, `ddv2_rl.py:231`).
  2. **The per-term rule.** A sample gets a positive signal only if its NC, DAC and TTC are each at least those of A1X-C's own plan for that candidate. This costs 20 extra plans per clip.
* **Why REFe's TTC loss should not repeat:** we update the generator, not the ranker; TTC has a veto; small EP differences no longer carry full weight; and no sample that gives up safety can be reinforced. **What is not covered:** generalisation. REFe's own reward preferred the safe plan in 58 of 59 new TTC failures, and the model still got it wrong. Only held-out reads can catch that. Hence the in-run safety stop.

### 5.5 Loss
`loss = RL (REINFORCE, gamma 0.8 over the 2 steps) + beta x KL to A1X-C` (beta 0.04, from the A1 spec).
**No imitation term.** The released one collapsed refc's fan by 93 %. The KL takes over its job, which is to hold the model near the start.
Optimiser: AdamW, lr 5e-5, **weight decay 0**, warm-up 100 updates, clip 2.0, 64 clips per update (4 x 16). These follow the A1 spec, which has never run.

## 6. Question 4: selection after RL
* **`blended` stays frozen** in the pilot, with every weight it reads (`refc_v3.py:1176`, `:3144` to `:3185`). Some of its terms read plan geometry, so scores still move with the plans.
* Not retrained, because every later selector training traded safety against progress (the ledger, sec. 2).
* **How a mismatch shows.** Same clips, same noise. Let k0 be A1X-C's pick and k1 the new pick:
  * **Generator term** G = new plan at k0 minus old plan at k0.
  * **Switch term** S = new plan at k1 minus new plan at k0.
  * G + S is the total. The sum is an identity and is checked to 1e-9.
* **Mismatch = G at least +1.0 and S at most -0.5.** Then the generator worked and the key spoils it. Next arm: retrain the selector on the new fan, as DDv2 does.
* Also reported: best-of-fan minus pick, and the pick's rank inside its fan, both before and after.

## 7. Question 5: the control arm
**A1X-C is an exact control, but only because this loss has no imitation term and no weight decay.** At the start, the KL gradient is 0. With the RL term off, nothing can move. The "imitation-only" arm would be A1X-C itself, bit for bit. The card checks this.

| control | shows | cannot show | cost (ESTIMATED) |
|---|---|---|---|
| **A1X-C (EMA-21,837)** | total effect of the RL step | whether any random movement would do the same | 0 to train |
| **SHUF**: advantages permuted between clips, same size of update | that the effect needs the right reward | training-seed noise | 8 to 13 h (a quarter run: 2 to 3 h) |
| **RL-s1**: second training seed | run-to-run noise (`H-ESTIM-SEED-1`) | - | 8 to 13 h |
| imitation-only, last layer, 1 epoch | what imitation adds | nothing about this arm, which has no imitation term | about 7 to 10 h |

**Choice:** A1X-C for the pilot. SHUF and RL-s1 run only if the pilot passes its offline read. The imitation-only arm is needed only if an imitation term is ever added.

## 8. Question 6: cost
Per micro-step of 16 clips, on Thor with 10 label workers:

| part | s | class |
|---|---|---|
| frozen forward | 3.4 | half of refcv7's 6.855 s for 32 windows. ESTIMATED from MEASURED |
| rollout, KL pass, gradient | 0.4 to 1.0 | ESTIMATED: refcv7 took 11.6 s for 58x as many chain-steps |
| labels, 101 plans per clip (80 + 20 + 1 human) | 1.4 | ESTIMATED: R10-SCR's labels added 2.0 s for 149 plans (11.02 against A1X-C-type 9.03 s/step, MEASURED) |
| loading, logging, slack | 0.5 to 2 | ESTIMATED |
| **total** | **about 6 (5 to 8)** | ESTIMATED, no smoke exists |

* One epoch = about 90,800 clips (99,400 minus the 100 logs held out in sec. 9) = 5,675 micro-steps = 1,419 updates. **About 9.5 h, range 8 to 13 h.**
* Memory: below R10-SCR's, because there is no backward through the trunk. ESTIMATED at most 15 GB GPU. Host memory: R10-SCR ran 10 label workers beside a full training, so the worker count is proven. The old RL run caused memory trouble by idling 5 resident processes; do not yield the GPU while resident.
* Storage: 1 checkpoint of the `gen` layer per probe (a few MB each).

| variant | plans per clip | h per epoch (ESTIMATED) | loses |
|---|---|---|---|
| **default, 20 x 4** | 101 | 9.5 | - |
| fewer chains, 10 x 4 | 51 | 8.5 | half the signal, for only 1 h. Not worth it |
| **fewer clips, half the logs** | 101 | 4.7 | half the updates. The probe's learning curve was still rising at 200 logs, so data matters |
| all 149 x 4 | 746 | 24 | 2.5x the cost, and the veto mass returns |
| DDv2's 10-label chain | 101 | 11 to 13 | trains a policy we do not deploy |

**The forward dominates, not the labels.** So the cheap lever is fewer clips, not fewer chains.
Reads: the offline read is about 1 to 2 Thor-h. The navtest read needs A1X-C **re-read on Thor**, because the A5000 pod is gone and a comparison must use one backend. Its cost is for the MM to price.

## 9. Question 7: the staged read
Full bars are in `PREREG_R10RL_DRAFT.md`. In short:
1. **Stage 0, the probe (no training).** Parity; does exploration reach better plans; can frozen features predict the direction. Fail = no pilot.
2. **Stage 1, the pilot**, with stops inside the run every fifth of the epoch.
3. **Stage 2, the offline read**, on two held-out sets:
   * the 2,089-token selection sample (30 logs, Las Vegas only);
   * **RL-HOLD**, new: training logs that the RL epoch never sees, 5,000 tokens. *(Drawn 2026-12-13 by whole drive: 108 logs, 15 drives. Single logs would have shared every drive with the training pool.)*
   * Why RL-HOLD: on the sample alone, the probe's interval was about +-1.0, so a true gain of +1.0 would often not separate. A1X-C did train on RL-HOLD by imitation. Both arms share that, so the paired difference is fair; the absolute level is not.
4. **Stage 3, navtest**, only if stage 2 passes. LEVER-PASS unchanged: mean gain at least 1.0, separated at log and drive level at both inference seeds, no separated-worse NC, DAC, TTC or EP.
5. **RL-s1 and SHUF** before anyone says "RL is a lever".

## 10. Question 8: controls with known values

| control | must read |
|---|---|
| zero exploration | the chain reproduces A1X-C's 149 plans bit for bit. Mutations: drop `phi`, drop the split, drop the offset: each must break it |
| **zero reward** (all plans equal), **veto off** | RL gradient **exactly 0.0** on every `gen` tensor |
| zero reward, veto **on** | **not** zero. This is a veto-only arm (`D-RL-FANSAFE-2`). It must be logged as such, never called a null |
| bar above every reward, veto off | gradient **exactly 0.0** |
| bar below every reward | equal **bit for bit** to the loss with the bar removed |
| bar in the middle | some samples admitted, some not. All or nothing is a fault |
| RL weight 0 for 50 updates | parameters unchanged, difference **exactly 0.0** |
| KL at step 0 | below 1e-6 |
| labels of the previous clip (`REFCV10_LAB_MUTATE=stale`) | refused by the sha256 check |
| a plan known to leave the road | DAC 0, advantage -1 |
| human's own plan | NC and DAC 1 on at least 95 % of clips |
| G + S | equals the total to 1e-9 |

## 11. Question 9: build list, biggest unknown first

| WP | files | size (ESTIMATED) | dev-box CPU | needs Thor |
|---|---|---|---|---|
| **1. Binding + probe** | `stack/tanitad/rl/ddv2_refcv10.py` (capture with H1 to H3 fixed, 149 candidates, exact 2-scalar log-probability); `stack/scripts/r10rl_probe.py`; tests | 500 lines + 25 tests; 1 to 2 agent sessions | parity on a tiny refcv8-type build, all mutations, log-probability against a closed form | the probe itself: up to 3 GPU-h, 2 CPU-h |
| **2. Probe read** | `r10rl_probe_read.py` | 200 lines | all | no |
| *decision point: stop here if stage 0 fails* | | | | |
| 3. Loss + lever | `stack/tanitad/refs/refcv10_rl.py`: split layer, advantage, bar, per-term rule, KL, kill switches; flag `--r10-rl` in `refc_v3_train.py` | 500 lines + 30 tests; 2 sessions | all sec. 10 controls with the synthetic labeller | no |
| 4. Gate profile | `launch_gate.py`: profile `r10rl`, its own live terms, the trainable-set entry, the regression arms; `ARGV_r10rl_s0.json` | 300 lines + 20 tests; 1 to 2 sessions | static checks | the mint and G-LIVE |
| 5. Readers | offline read with G and S, in-run probe, outcome table | 350 lines + 20 tests; 1 session | all, on the banked A1 fans | no |

* **Put the lever in `refc_v3_train.py`, not in a separate trainer.** The data loading, the labeller wiring (`refcv10_scorer.py:304`), the warm restart and the gate's own checks all bind to that file. The old RL script was gated by hand, which the launch-gate rule no longer allows.
* Total about 6 to 8 agent sessions. Only WP1 and WP2 are spent before the decision point.

## 12. What would change this design
* **R10-BEV passes its read.** Then run stage 0 on that checkpoint instead. Better scene features are the direct answer to the largest unknown.
* **Stage 0 shows no direction signal.** Then last-layer-only RL is not launched. Next: the same probe on R10-BEV's checkpoint (about 3 GPU-h).
* **The PI wants the paper's recipe unchanged** (as asked on 2026-10-04 for refcv7). Then say clearly that it has measured failure causes on refc, and run it only as a comparison arm.

## 13. Not verified
* Hops H1 to H3 were shown on a tiny random model with the conditioning forced open. How much A1X-C's own conditioning matters was not measured. WP1's first test must repeat them on the real checkpoint.
* The A1X-C fan was never dumped with labels here; all fan numbers are from A1, two epochs earlier on the same schedule.
* The group statistics use fan neighbours, not sampled chains.
* No one has checked today that the NAVSIM metric cache for training tokens and for the 2,089-token sample is still on Thor.
* s/step, memory and session counts are estimates. No smoke exists.

## 14. Questions for the MM and the PI
1. **PI:** go for stage 0 on Thor (at most 3 GPU-h)? And a go for the pilot (8 to 13 h), valid only if stage 0 passes?
2. **PI:** may the model carry a frozen copy of its last decoder layer for ranking (one more layer per pass)?
3. **PI:** the pilot departs from DDv2 in five places (2-label chain, additive exploration, centred advantage with a TTC veto, KL instead of imitation, per-term rule). Acceptable?
4. **MM:** run on A1X-C now, or wait for the R10-BEV read? Order against S3 on Thor?
5. **MM:** does this replace WP-RL A1, which is still commissioned and never ran?
6. **MM:** approve holding out 100 training logs (RL-HOLD)?
