# PREREG R10-RL: the pilot (stages 1 to 3), one epoch of RL on A1X-C's plan generator

**SEALED v2.1 at 828f1221** (2026-12-16; v2 at b8549389 amended by the MM for LITERALS rows 23-24, which close seal notes D1, D2, D4, D5, D6; file:line citations are at b8549389 except in the cells those rows changed, which cite the rows; replaces v1 from `089824dc`). In force when the MM writes this file's git blob into `_R10RL_PREREG_BLOB` (`launch_gate.py:1948`), before the pilot produces data. Replaces sections 1, 2 and 4 to 12 of `PREREG_R10RL_DRAFT.md`; stage 0 stays sealed (`PREREG_R10RL_STAGE0.md` + `AMENDMENT1`) and read ALL PASS (`D-R10RL-STAGE0-READ-1`). Not a go. "row N" = `LITERALS_DECIDED_MM.md` row N; file:line at `b8549389`. Two next-arm cells are **OPEN for the MM before the blob** (section 7; notes D1, D2); neither touches a bar.

## 1. Question, hypothesis, arm, controls

**Question.** Does one epoch of policy-gradient training of only the last decoder layer of A1X-C, on NAVSIM v1.1 PDMS, raise the PDMS of the deployed pick, while the rank key stays frozen?

**Hypothesis (committed before data).** The RL arm's pick gains at least +1.0 PDMS point on RL-HOLD and on the 2,089-token sample, at both inference seeds, with no safety sub-score separated worse, and then clears LEVER-PASS on navtest.

| item | value | source |
|---|---|---|
| base and control | A1X-C `nt-a1x-cont-s0`, EMA at step 21,837, sha256 `028659cc1ae4fc0b...`; bridge config sha256 `796fc41520e4f5d9...`; navtest 84.10 / 84.03 (B_POD), 84.079 / 84.030 (Thor) | STAGE0 sec. 2; AMENDMENT1 sec. 1; `MODEL_REGISTRY.md:6306`, `:6281` |
| RL arm | `nt-r10rl-s0`: the `gen` copy of `layers.3`, `adaln.3`, `r8_mod.proj.3`, `cascade.control_heads.3` trains; nothing else | `refcv10_rl.py:19-24`; `D-R10RL-PI-Q2-1` |
| frozen | everything else, incl. `time_mlp`, `conf_heads`, the selector and the `rank` copy (`core.decoder.rl_rank.*`: confidence and ranking query) | `refcv10_rl.py:5-12` |
| inputs at inference | vision, nav, measured ego motion; no goal input, no situation-classifier output | draft sec. 1 |
| control | A1X-C itself: no imitation term, weight decay 0, KL and its gradient exactly 0.0 at the start | DESIGN sec. 7 |
| later controls (after PASS) | RL-s1 (training seed 1), SHUF (advantages permuted between clips), one epoch each, from A1X-C | DESIGN sec. 7 |

The PI accepted the five departures from DDv2: "Yes, all five" (`D-R10RL-PI-Q3-1`).

## 2. Fixed settings

| item | value | source |
|---|---|---|
| pool | 91,042 eligible clips in 1,046 logs (navtrain minus RL-HOLD and the sample; no shared log or drive) | row 2; STAGE0 sec. 3 |
| epoch | 1,422 updates = 5,688 micro-steps of 16 clips = 91,008 clips; 34 unused; one pass | row 2; `launch_gate.py:1927-1929` |
| candidates | top 16 by the **current** model's rank key (frozen `rank` copy reading pass 1 of the current `gen`) + 4 random; G = 4; 80 chains per clip | row 16; `ddv2_refcv10.py:556-567` |
| plans labelled per clip | 102, one labeller call: 80 chains, A1X-C's plan of the 20 candidates, the human plan, the bar plan | `refcv10_rl_train.py:18-24` |
| chain | the deployed 2-label ladder; gamma 0.8 (weights 0.8, 1.0) | `refcv10_rl_loss.py:35-37` |
| exploration | dose D1: sigma_lon 0.0625, sigma_lat 0.025 m/s^2, additive, constant per sample over both chain steps | row 1; `ddv2_refcv10.py:96` |
| reward | PDMS = NC x DAC x (5 TTC + 5 EP + 2 C) / 12, NAVSIM v1.1 PDM labeller, 10 workers; synthetic backend forbidden | `ddv2_refcv10.py:467-470`; `launch_gate.py:1930, 1987` |
| advantage | reward minus group mean, not divided by the std; negatives 0; -1 where NC, DAC or TTC < 1 (the veto overrides) | `ddv2_refcv10.py:473-524` |
| who may be positive | (a) PDMS >= the bar (1e-6 tolerance): the human plan's PDMS, or on the 410 row-9 clips A1X-C's deployed pick, scored in the same call; and (b) NC, DAC, TTC each >= those of A1X-C's plan for the same candidate | rows 9, 15; `ddv2_refcv10.py:478-487`; `refcv10_rl_train.py:584-592` |
| row-9 list | 410 clips (8 NC, 402 DAC, 209 logs), read by sha256 `750b01b42e7a339a...` or refused | row 9; `refcv10_rl_train.py:61-62`; `launch_gate.py:1918` |
| loss | 1.0 x REINFORCE + 0.04 x KL. KL: exact 2-D Gaussian on the slot-mean of the policy mean, 0.5 x sum((delta/sigma)^2), **MEAN over the 2 steps** (row 6 says summed; MM ruling B1: the card follows the code), uniform over all 149 candidates, then over clips. No imitation term | `refcv10_rl_loss.py:116-142, 176` |
| optimiser | AdamW, lr 5e-5, warm-up 100 updates ((u+1)/100), then cosine to 0 (the trainer default, not a gate literal); weight decay 0; clip 2.0 on `gen`; one group `gen`; EMA 0.998 over `gen` only | `launch_gate.py:1927-1930`; `lr_schedule.py:55-59`; `refc_v3_train.py:12338, 13770` |
| logged | per micro-step and update: `reward_labelled` (mean chain reward over LABELLED clips only, PDMS 0..1), `frac_admitted`, `frac_veto`, `veto_only`, `lr_factor`. At every ending: `DOSE.json`, `halt_status.json`; `HALT.json` + `STOP` (the supervisor's latch) on a halt only | rows 18, 22; `refcv10_rl_train.py:937-941, 982-992, 1019-1020` |
| weights read | the EMA (+ the frozen `rank` copy): at the last update for the verdict, at their update for the probes | row 14 |
| seeds | training seed 0; inference seeds 0 and 1 (`R8_LEGAL`, `R8_LEGAL_s1`) | `launch_gate.py:1929`; STAGE0 sec. 3 |
| in-run probe set | 1,000 RL-HOLD tokens: per hold log the 10 with the smallest sha256(token), then the 1,000 smallest; all 108 logs; sorted-list sha256 `6f0f0a771ecfc060548d1a98365debba302308daded2de72c46a277f792e7df8` | row 3a |
| stage-2 sets | **sample**: the 2,089 selection tokens, 30 logs, 7 drives, sorted sha256 `9dd68698659ec73c...`. **hold**: per RL-HOLD log (108 logs, 15 drives, sha256 `41cab8e47183706e...`) the min(n, 50) tokens with the smallest sha256(token) = **3,968, ESTIMATED** (the proposal's count, not re-counted here); `r10rl_fill.py --stage pre --expect-hold 3968` counts it at fill time, writes the count into the fills record and refuses a mismatch (notes D3 closed). Never pooled | row 3b; STAGE0 sec. 3 |

The probe set lies inside the hold read set; probes only stop a run, never tune it.

## 3. Preconditions (each must hold before the first pilot update)

1. Stage 0 ALL PASS: done (`D-R10RL-STAGE0-READ-1`).
2. **KT-RL PASS** (`r10rl_ktrl.py:10-17`), before the smoke (`r10rl_prelaunch.sh:153`). Bar: on 64 pool tokens (smallest sha256), batch 1, the bridge's scene seed, every input and output of the trainer-path forward (149-plan fan, `sel_score_v3`, the three keep masks, `traj`, the pick) is **bit-identical** to the bridge's, max abs deviation exactly 0.0; at batch 16 the inputs are bit-identical per item and the outputs recorded, not barred; the arms `no_legal`, `train_mode`, `nav_swap` must each FAIL. Its sha256 closes `_R10RL_KTRL_SHA256` (`launch_gate.py:1951`). If KT-RL fails: no smoke, no pilot; next: the per-item override from the payload's `nt` block (`WPB_TRAINER_PLAN.md` sec. 1.4), then KT-RL again.
3. **K1 and K2 literals**, derived by `r10rl_zero_smoke.py` from the 40-update zero-lr smoke on the exact launch tree, by its rule (`r10rl_zero_smoke.py:4-9, 71-99`): K1 = 3 x the per-update maximum of the pre-clip `gen` gradient norm; K2 = max(3 x the per-update maximum of the out-of-box share, 0.02); each rounded **up** at 9 significant digits. Status FAIL (no literal) unless: exactly 40 updates, every `gen` tensor bit-identical to the init, `param_delta_norm` 0, every gradient norm finite and > 0, and no halt but K3-UNARMED at update 40. Both go into `_R10RL_HALT` (`launch_gate.py:1950`); a missing, 0 or non-finite literal is refused (`ddv2_refcv10.py:624-630, 667-668`; row 5d).
4. Launch-gate PASS token for profile `r10rl`, all four pins closed: R10RL-PREREG (this card), R10RL-COST, R10RL-K12, R10RL-KTRL (`launch_gate.py:1990-2001`).
5. The PI's cost approval and the PI's go (section 11).

## 4. Stage 1: in-run stops

A fired stop latches `HALT.json` (rule, value, update, `also`) and `STOP`; no relaunch, no resume (`refcv10_rl_train.py:762-774, 881-882`); `halt_status.json` records the headline rule and the `also` list; the reader reads FAIL-BUILD if any fired rule is a build rule, else ADVERSE if K4 is among the fired rules, else HALTED (row 23). So K4 firing with K5 or K6 reads ADVERSE.

| stop | rule (strict inequalities) | when judged | source |
|---|---|---|---|
| **K1** | median over the last 20 updates of the pre-clip `gen` gradient norm > the K1 literal; a non-finite norm fires at once and the step is not taken | every update, from update 20 | `ddv2_refcv10.py:621, 675-680`; `refcv10_rl_train.py:993-996` |
| **K2** | median over the last 20 updates of the out-of-box share > max(K2 literal, 0.02). Share = fraction of sampled chains whose final normalised `a_lon` has magnitude above 1.0 | every update, from update 20 | `ddv2_refcv10.py:598-612, 616, 681-684` |
| **K3** | at update t >= 40: **d(t) > 3 x d(40) x S(t) / S(40)**, S(t) = sum of the lr factor over updates 1..t; d = L2 distance of `gen` to the init. ESTIMATED (analytic): S(40) = 8.2, S(1,422) = 712.0; coherent drift stays near a third of the envelope | every update, from update 40 | row 17; `ddv2_refcv10.py:633-646, 685-697`; `refcv10_rl_train.py:946-951, 982` |
| **K3-UNARMED** | d(40) is 0 or not finite (the trained tensors did not move) | update 40 | `ddv2_refcv10.py:690-694` |
| **K3-NO-LR** | K3 is armed and a history row lacks its lr factor: the envelope cannot be computed. Reads FAIL-BUILD; never a silent fall-back to t/40 | every update, from update 40 | row 24 |
| **PACE** | median seconds per 16-clip micro-step over micro-steps 200 to 1,200 > 8.5 | once micro-step 1,200 exists | row 4; `ddv2_refcv10.py:619-620, 698-702` |
| **K4 safety** | at each probe, any of NC, DAC, TTC of the pick separated worse (CI-hi < 0); fires when the last two probes both are, even on different terms | probes | row 11; `r10rl_probe_rules.py:40-51` |
| **K5 harm** | pick PDMS delta < -0.5 point and CI-hi < 0 | probes | `r10rl_probe_rules.py:54-57` |
| **K6 collapse** | best-of-fan delta < -1.0 point, or endpoint spread < 0.60 x A1X-C's. Spread = per token the RMS distance of the 149 end points from their centroid (m), averaged over tokens | probes | row 12; `r10rl_probe_rules.py:60-76` |
| **PROBE-UNEVALUABLE** | a probe input missing or not finite (incl. a safety CI-hi, a base spread of 0), a crashed or timed-out probe, a sha mismatch | probes | `r10rl_probe_rules.py:79-87` |
| **LABELS** | labels missing on > 2 % of sets, after >= 200 sets; or the labeller unavailable | every micro-step | `refcv10_rl_train.py:63-64, 77-83, 967-969` |
| **FAIL-BUILD (trainer)** | a stale or misrouted label; the human plan scored twice differs by > 1e-6 | every micro-step | `refcv10_rl_train.py:66, 588-591` |

Probes run after updates 284, 569, 853, 1,138 and 1,422 (`refcv10_rl_train.py:746-752`) on the 1,000-token set (`--mode sample --chains off --full-fan` on the EMA, batch 1, paired with A1X-C's base dump on the same tokens and noise; `r10rl_inrun_probe.py:241-243`), only if K1 to K3 and PACE did not fire (`refcv10_rl_train.py:999-1002`). Each also logs `selection_overlap` (share of the RL model's 20 selected candidates that A1X-C's selection holds; row 22; `r10rl_inrun_probe.py:134-143, 174`): a diagnostic, never a stop.

## 5. Stage 2: the offline read (`stack/scripts/r10rl_read.py`)

Both sets, both inference seeds, A1X-C (`base`) against the RL arm (`rl`) on the same tokens, noise and backend. Every dump, both arms, by `r10rl_probe.py --full-fan --family-inputs` (`r10rl_probe.py:444-445, 530-532`): every fan fully scored (`fan_terms` [n, 149, 5]; another K is refused, `r10rl_read.py:421-422`) plus the section-10 inputs. Read with `--expect-sample 2089 --expect-hold 3968 --hold-cap 50 --halt <run>/halt_status.json --dose <run>/DOSE.json` (`:700-704`); a wrong count, a token mismatch or a log above the cap is FAIL-BUILD (`:396-405, 442-443`).

The dumps, the frame check and the read run as the kit's stage-2 steps, in that order, each with the PI's go: `stack/scripts/r10rl_stage2.sh` stages `dumps` (8: set x arm x seed), `frame`, `read` (notes D7 closed).

Reported per set and seed: pick, fan mean, 10th best, best of fan, each with NC, DAC, TTC, EP, comfort, PDMS; G (new plan at A1X-C's pick minus old plan there) and S (new pick minus new plan at the old pick), G + S = total to 1e-9; switch rate; pick rank; the floor; the four families; every separated-worse row, to the PI (`:549-566`).

**OFFLINE-PASS = all five clauses** (`r10rl_read.py:471-537`):
1. hold: mean over the two seeds of the pick's PDMS gain >= +1.0 **and** log CI-lo > 0 at both seeds.
2. sample: mean over the two seeds of the pick's gain >= +1.0. Its interval (about +-1.0 wide on 30 logs) is reported and does not decide.
3. per set: the seed-mean gain >= 2 x that set's inference-seed floor **and** > 0. Floor = |mean A1X-C pick PDMS at seed 0 - at seed 1| (row 10; `:463-468`); stage 0's sample floor 0.348 is INHERITED, the read re-measures it.
4. NC, DAC, TTC, EP of the pick: none separated worse on either set at either seed (`:512-524`; no family cell enters this clause).
5. best of fan: RL minus base not below -1.0 point on either set at either seed.

**KEY-MISMATCH**: on the hold set, mean over the two seeds of G >= +1.0 and of S <= -0.5 (`r10rl_read.py:100, 540-546`).

**Dose check (UNDERDOSED)**: `DOSE.json` = the mean `reward_labelled` over the first and the last max(1, round(0.1 n)) updates that carry one (full run: updates 1 to 142 against 1,281 to 1,422; labelled clips only). It fails when (last - first) x 100 < +1.0 point (row 18; `refcv10_rl_train.py:793-816`; `r10rl_read.py:579-588`). Nothing labelled, no `DOSE.json`.

## 6. Stage 3: navtest (only after OFFLINE-PASS)

12,146 tokens, both inference seeds, A1X-C re-read on the same backend. **LEVER-PASS** (draft sec. 6): paired CI-lo > 0 at log **and** drive level at **both** seeds; mean gain >= max(1.0, 2 x F_inf), F_inf = |A1X-C seed-0 mean - seed-1 mean| on this backend (0.07 B_POD, 0.049 Thor, INHERITED, `MODEL_REGISTRY.md:6306`, `:6281`); none of NC, DAC, TTC, EP separated worse; no CAP slice with n >= 50 separated worse. The four families as in stage 2.

## 7. Outcomes, committed now

**THE PRIMARY BAR: PASS = OFFLINE-PASS (section 5) and LEVER-PASS (section 6).** Every other row is a FAIL row with its next arm.

**Precedence (`r10rl_read.py:113, 591-641`):** FAIL-BUILD, HALTED, ADVERSE, UNDERDOSED, KEY-MISMATCH, then OFFLINE-PASS or NULL. A row is taken only if no higher row is unevaluable; else **NO_VERDICT**, naming the blocking row and the missing input.

**Ending -> row (`r10rl_read.py:106-108, 570-576, 596-612`):** `halt_status.json` `{"halted": false}` = a clean run (no `halted` key reads as a halt). PROBE-UNEVALUABLE, **LABELS**, the trainer's **FAIL-BUILD** -> FAIL-BUILD (row 19). **K4 -> ADVERSE on the halt alone**, dumps or not (row 21; `:603-604`). Every other rule, known or not -> HALTED. A halted run needs no dumps. A crash writes neither run-side file (`refcv10_rl_train.py:1019-1020` follow the loop): NO_VERDICT until the run ends. Read defects (token sets differ, non-finite scores, wrong count or cap, pick outside the fan, a failed reader control) -> FAIL-BUILD.

| outcome | rule | next arm |
|---|---|---|
| **PASS** | OFFLINE-PASS and LEVER-PASS | RL-s1 and SHUF from A1X-C, each a full epoch. "RL is a lever" needs RL-s1 to pass stage 2 and SHUF not to |
| **OFFLINE-PASS, navtest miss** | stage 2 passes, stage 3 does not | report as written. One more epoch continuing the RL arm, only if the last two in-run probes were still rising; else the arm of NULL (b) |
| **NULL** | dosed, guards hold, a gain clause misses | (a) held-out still rising at the last two probes: one more epoch continuing the RL arm. (b) train reward rose, held-out did not: train the selector too (`gen` + rank), from A1X-C. That is an architecture change, so it is a **NAMED BLOCKER pending the PI's go**, not an arm the MM starts (row 23). R10-BEV is void (ADVERSE 2026-12-14, `MODEL_REGISTRY.md:6276-6281`) and the reader no longer prints it |
| **KEY-MISMATCH** | G >= +1.0 and S <= -0.5 on hold | first, at zero cost: rank with the `gen` copy's own confidence; then retrain the selector on the new fan (DDv2 stage II) |
| **UNDERDOSED** | dose check fails, no stop | one arm from A1X-C with G = 8 and lr 1e-4 |
| **ADVERSE** | clause 4 or 5 fails, or K4 | separated-worse rows to the PI. Next: a veto-only arm from A1X-C, a quarter epoch (`H-RL-VETO-1`) |
| **HALTED: K1, K2, K3** | blow-up | KL weight x5 (0.20), restart from A1X-C (row 20) |
| **HALTED: PACE** | pace cap exceeded | drop the discarded supervised loss compute from the forward, then the PI's cost decision (row 20) |
| **HALTED: K3-UNARMED** | `gen` did not move | gradient reachability check of `gen` (row 20) |
| **HALTED: K5, K6** | harm or collapse (without K4) | KL weight x5 (0.20), restart from A1X-C (row 23) |
| **FAIL-BUILD** | PROBE-UNEVALUABLE, LABELS, trainer FAIL-BUILD, a read defect, a missed control (section 8) | fix and relaunch. Not a result about RL |
| **NO_VERDICT** | a higher row cannot be evaluated | supply the missing input and re-read; never a pass |

Every next arm starts from A1X-C or continues the RL arm's own EMA (A1X-C's lineage); none starts from R10-BEV.

## 8. Controls that must read as written

1. Zero reward, veto off: RL gradient exactly 0.0; veto on: non-zero, logged veto-only. Bar above every reward: exactly 0.0; below: bit for bit the unbarred loss; middle: admitted share strictly in (0, 1).
2. RL weight 0 for 50 updates: parameter change exactly 0.0 (K3 not judged, `refcv10_rl_train.py:1000-1001`). KL at step 0 below 1e-6.
3. The optimiser holds exactly the `gen` list, each with a non-zero gradient; three named frozen tensors read exactly 0.0.
4. Stale labels refused. Human plan NC = 1 and DAC = 1 on >= 95 % of clips, pooled (MEASURED 99.55 %, `D-R10RL-POOL-HUMAN-CTRL-1`).
5. Zero exploration reproduces A1X-C's fan bit for bit (stage 0 P0: 64 of 64).
6. Reader: A1X-C against itself exactly 0; a shuffled pairing widens the interval; G + S = total to 1e-9 (`r10rl_read.py:340-365`).
7. The 13 deliberate-regression arms of `R10RL_ARMS` (`launch_gate.py:1959-1960`) must each make the gate FAIL.
8. Rows 17 to 22: mutations RED (`test_r10rl_trainer_fixes.py` 18, `test_r10rl_read.py` 39); the ported STRATEGIC cell reproduces s3fam's banked fixture exactly (`test_r10rl_families.py` 19).

## 9. Estimators, and which variance each answers

| interval | estimator | answers |
|---|---|---|
| every stage-2, in-run and family delta | paired episode(log)-cluster bootstrap, single-stage token mean, 2,000 draws, seed 0, alpha 0.05 (`r10rl_read.py:90-92, 176-185, 229`; `taniteval/adapters/navsim_ci.py`) | "would another draw of LOGS say this?" |
| navtest | the same, at log and at drive level | another draw of logs, and of drives |
| inference | two inference seeds; the row-10 floor | "would another INFERENCE run say this?" (the planner samples) |
| training | not measured; RL-s1 is the replicate | "would another TRAINING run say this?" (`H-ESTIM-SEED-1`) |

**Floor rule (row 10):** a set's gain counts only if >= 2 x its inference-seed floor and > 0; on navtest >= max(1.0, 2 x F_inf). A separated interval from this one-seed arm is necessary, not sufficient. All PDMS: NAVSIM v1.1, non-reactive open loop, T1; best of fan is an oracle.

## 10. The four metric families (every stage-2 and stage-3 read)

Per family, never pooled, each with n and paired interval. All **REPORT-ONLY** (row 13): clause 4 reads only NC, DAC, TTC, EP of the pick. Scored rows enter the separated-worse list to the PI; descriptive rows do not.

| family | cells | status and instrument |
|---|---|---|
| LONGITUDINAL | target-speed error (last-segment speed of the pick vs the human plan). **Distance keeping**: min headway (m), min time gap (s), min TTC (s), time gap at 2 s of each arm's pick to the lead agent of its own corridor, per CAP-5 slice, human value as reference | target speed COMPUTED (`r10rl_read.py:273`). Distance keeping COMPUTED, **descriptive** (rl - base, no better / worse; slices n < 50 UNDERPOWERED), famext ported (`r10rl_families.py:567`). **No real distance-keeping n before the Thor check of famext's cache-frame vs logged-future gap** (`D-R10RL-FAMILIES-1`): `r10rl_famext_frame.py`, the kit's `frame` stage; the read refuses without its PASS, and `--no-frame-check` writes `DK_NOT_QUOTABLE.txt` beside the read. Lead tracks capped at 48 per token, truncations counted |
| LATERAL | cross-track (end y), final heading, yaw-rate and curvature error vs the human plan; yaw rate and curvature masked where any of the three plans moves < 0.25 m in a step | COMPUTED (`r10rl_read.py:265, 274-277`; row 13) |
| TACTICAL | lateral decision (end y beyond +-1.0 m = left / right, else keep) and longitudinal decision (end x < 2.0 m = stop, else go) of the pick vs the human plan: accuracy and both confusion matrices | COMPUTED (`r10rl_read.py:279-299`; row 13) |
| STRATEGIC | **S_DEC**: turn-active command adherence of the pick (scored). **S_GOAL**: 4 s endpoint error (scored); signed lateral offset, route progress (descriptive); vs the logged human future, per driving command; human ceiling reported | **NOT paused** (PI 2026-11-16). COMPUTED, s3fam ported (`r10rl_families.py:504-565`). PARTIAL: the S_GOAL heading error is **UNAVAILABLE** (the dump's plan is xy only) |

Inputs (`--family-inputs`): `drive_cmd`, `gt_future`, `gt_future_present`, `ego_speed0`, `lead_grid` [48, 9, 2], `lead_len`, `lead_n`, `lead_truncated` (`r10rl_families.py:78-80, 421-444`). A missing input makes the cell UNAVAILABLE with reason and n, never a crash (`r10rl_read.py:218-223`).

## 11. Cost: PENDING THE PI

**The PI has not approved the cost cap.** Proposed: **8.5 s per 16-clip micro-step** (row 4). `_R10RL_COST_CAP` is None and keeps the gate red until the PI's value is written (`launch_gate.py:1949, 1993-1994`); the gate checks the G-LIVE pace against it (`:2436-2443`). The in-run PACE stop is a separate literal, 8.5 (`ddv2_refcv10.py:619`); the gate refuses unless the approved cap equals it, so another approved value must change both in the same commit (row 24). The gate also pins A1X-C's `--lr-schedule` and `--warmup 100` for this argv, so S(t) in K3 is the schedule that was sealed (row 24). ESTIMATED, none measured: about 6 s per micro-step = 9.5 h (8 to 13 h), 13.4 h at the cap; 5 probes at 20 to 40 min; before launch 1.5 to 2.5 h; offline read 1 to 2 h (its 8 full-fan dumps not separately priced); navtest priced by the MM.

## 12. What not to conclude

* A PASS is one training seed on one base model until RL-s1 and SHUF are read. A NULL says this step, on frozen A1X-C features, did not clear +1.0; not that RL fails on refc.
* A fan that improves while the pick does not is no driving gain; a fan mean can rise by collapse. RL-HOLD was in A1X-C's imitation data: the paired difference is fair, the absolute level is not.
* A family cell decides nothing and is no capability claim without its own pre-registration.

## 13. Notes

Changes from v1 and from the draft, the status of v1's B1 to B14, and every disagreement still open at b8549389: **`PREREG_SEAL_NOTES.md`**. Where code and a document differ, the card follows the code and says so, except where the MM ruled (B9 overrides the reader's NULL text).
