# PREREG: the training-seed replicate of the veto-only arm (`nt-r10rl-veto-s1`)

Written 2026-12-23 by the Master Mind, before this arm produced any data. It changes one thing in `PREREG_R10RL_VETO.md` (git blob `7545740826d6f8438a4ad9c2308425d980e49f4a`): the training seed. Everything it does not name is that card's, and through it `PREREG_R10RL.md` v2.1's, unchanged.

## 1. Why this arm

`nt-r10rl-veto-s0` passed navtest at one training seed (`D-R10RL-VETO-NAVTEST-1`): +1.107 [+0.808, +1.420] and +1.015 [+0.740, +1.320] PDMS against A1X-C at the two inference seeds, mean +1.0608, bar +1.0. It cleared the bar by 0.06. Its offline read cleared the same bar by 0.014.

Those intervals resample navtest logs with the trained model held fixed. They do not answer the question that matters for a lever: **would another training run say this?** (H-ESTIM-SEED-1). The veto card, section 6, names this arm as the next step after a pass.

## 2. What changes against `nt-r10rl-veto-s0`

| item | seed 0 | this arm |
|---|---|---|
| `--seed` | 0 | **1** |
| `--out` | `runs/nt-r10rl-veto-s0` | `runs/nt-r10rl-veto-s1` |

The seed sets the order of the clips, so also **which quarter of the pool the 356 updates see**, the 4 random candidates per clip, and the exploration noise of the 4 chains. It does not set the start: both runs start from the same A1X-C EMA 21,837. So the spread between the two runs is the spread of the RL step, not of the whole pipeline.

The launch gate held `--seed 0` as a literal for this profile. It now admits the registered seeds 0 and 1, and refuses a run whose directory name and seed disagree. No trainer, sampler, labeller or planner file differs between the two launch commits.

## 3. Preconditions

As the veto card, section 3: a PASS token on the exact launch commit. KT-RL and the K1 / K2 smoke are seed 0's records, reused for the same reason as there.

## 4. In-run stops

Unchanged.

## 5. The reads

1. **Offline read**: the veto card, section 5, unchanged, on the same two token sets and against the same A1X-C dumps (sha256 checked). Its reader carries the plan-time fix of `D-R10RL-PLANGRID-1`. That fix moved family rows only, no score and no clause.
2. **Navtest**: both inference seeds, all 12,146 scenes, on Thor, against the A1X-C scores seed 0 was read against. Same runner, same programs.

**Navtest runs whatever the offline read says**, unless the run is HALTED or FAIL-BUILD. If navtest ran only after an offline pass, a weak second seed would be reported on half its evidence. This is the one departure from the sealed order, and it is decided here, before any data. The offline row is still reported as it reads.

Every read reports the four families at both seeds and every separated-worse row.

## 6. Outcomes, committed now

LEVER-PASS is the sealed rule (`PREREG_R10RL.md`, section 6), applied to seed 1 **alone**: the lower interval end is above 0 at log and drive level at both inference seeds; the mean gain is at least max(1.0, 2 x F_inf); none of NC, DAC, TTC, EP is separated worse; no CAP slice with n >= 50 is separated worse.

| outcome | rule | what may be written | next arm |
|---|---|---|---|
| **REPLICATED** | seed 1 is LEVER-PASS by itself | the veto-only step passes at both training seeds; its size is the two-seed mean | SHUF: the same arm with the veto labels permuted between clips |
| **SAME SIGN, SMALLER** | not LEVER-PASS, and the only clause that fails is the +1.0 mean gain | the gain is there in both runs and is smaller than the bar; its size is the two-seed mean, and seed 0's number is no longer quoted alone | the same arm for a full epoch (four times the dose) |
| **NOT REPLICATED, COST** | NC, DAC, TTC, EP or a CAP slice is separated worse | seed 0's pass is one run's result, not the lever's | EP: s0's reward with the NC and DAC veto, a quarter epoch. NC, DAC or TTC: KL weight 0.20, a quarter epoch. CAP slice only: the full epoch |
| **NOT REPLICATED, NO GAIN** | an interval at either cut or inference seed reaches 0 | as above | the same arm for a full epoch |
| **HALTED, FAIL-BUILD, NO_VERDICT** | as sealed | as sealed | as sealed |

Precedence: HALTED / FAIL-BUILD / NO_VERDICT, then COST, then NO GAIN, then SAME SIGN, then REPLICATED.

**Reported beside it, deciding nothing:**
* the two-seed mean gain, and the difference between the two runs' gains at each inference seed. Two runs give one difference. It is quoted as that, never as a standard error;
* the paired difference between the two trained models on the same scenes, with its intervals;
* the count of failed scenes against A1X-C, and how many repaired scenes the two runs share;
* progress on the scenes where both arms drive cleanly (seed 0: -1.29 and -1.33, post-hoc there, named here in advance).

Every next arm that trains needs the PI's own go.

## 7. What not to conclude

* Two seeds of one RL step on one base model. Nothing is said about other base models or about the pre-training seed.
* REPLICATED does not show that the labels carry the gain. Only SHUF does: until it is read, "the veto is a lever" is not written.
* Navtest here is non-reactive and open loop. Never a closed-loop claim.
* The margin of seed 0 was 0.06. If the true gain sits at the bar, a second run misses it about half of the time. SAME SIGN, SMALLER is therefore a likely outcome, and it is not a refutation of the gain.

## 8. Cost

PI, 2026-12-23, verbatim: "Yes", to "Train the veto-only arm with a second training seed on Thor (about 6 GPU-hours)?". The message named the parts: about 3 h training, 1 h offline check, 1.6 h navtest, after a fresh launch check. MEASURED at seed 0: 10,849 s of training at a median of 6.23 s per micro-step. The gate and the PACE stop keep 8.5 s per micro-step.
