# PREREG: R10-RL veto-only, a quarter epoch (`nt-r10rl-veto-s0`, H-RL-VETO-1 on refc)

Written 2026-12-22 by the Master Mind, before the arm produced any data. This card changes three things in `PREREG_R10RL.md` v2.1 (git blob `2ae22c96a900d903f3131023633852946aa14946`). Everything it does not name is that card's, unchanged.

## 1. Why this arm

`nt-r10rl-s0` read ADVERSE (`D-R10RL-S2-READ-1`). The pick gained PDMS (hold +2.14 / +2.03, sample +1.31 / +2.01), but its progress term EP was separated worse on the sample set at both inference seeds (-1.39 [-2.21, -0.29], -0.88 [-1.64, -0.07]). The sealed card's next arm for ADVERSE is this one.

The question: **does the veto alone keep the safety gain without the EP loss?**

No direction is claimed for EP. The veto here includes TTC (DDv2's released rule vetoes collision and drivable area only), and pushing away from low-TTC plans can itself cost progress. The part of the reward that is switched off is the part that rewards EP. So this arm also attributes the EP loss: if EP falls again, the veto is enough to cause it.

## 2. What changes against `nt-r10rl-s0`

| item | s0 | this arm | why |
|---|---|---|---|
| advantage | reward minus group mean, negatives 0; -1 where NC, DAC or TTC < 1 | **no positive part**: exactly 0, or -1 where NC, DAC or TTC < 1 (`--r10-rl-veto-only`) | H-RL-VETO-1 |
| length | 1,422 updates | **356 updates** (1,424 micro-steps, 22,784 clips) | a quarter epoch, 355.5 rounded up |
| probe and snapshot updates | 284, 569, 853, 1,138, 1,422 | 71, 142, 214, 285, 356 | 20 / 40 / 60 / 80 / 100 % of the updates |

Unchanged: the start (A1X-C EMA 21,837), the pool and its hashes, the 20 candidates x 4 chains, dose D1, gamma 0.8, KL weight 0.04, lr 5e-5 with 100 warm-up updates then cosine to 0, clip 2.0, EMA 0.998, training seed 0, the labeller, the K1 / K2 literals, the frozen rank copy. The summed lr factor is 179.0 against s0's 712.0, a ratio of 0.251: a quarter of the updates is also a quarter of the lr dose.

The admission rules (bar, per-term) are still computed and logged. They decide nothing here, because they only say who may be positive.

## 3. Preconditions

1. A launch-gate PASS token for profile `r10rl-veto` on the exact launch commit. The profile requires `--r10-rl-veto-only`; profile `r10rl` refuses it.
2. The arm runs what it declares: the trainer raises if any advantage is positive under the flag, and G-LIVE reads a positive share of exactly 0.0 on every micro-step.
3. KT-RL and the K1 / K2 smoke are s0's records. They are reused because the forward pass, the sampler and the labeller are byte-identical in the launch commit. K1 is an upper bound measured with the positive part on; the veto-only gradient has fewer non-zero advantages.

## 4. In-run stops

All of `PREREG_R10RL.md` sec. 4, at the probe updates of section 2.

## 5. The offline read

`PREREG_R10RL.md` sec. 5, unchanged: the same two sets (2,089 and 3,968 tokens), two inference seeds, five clauses, KEY-MISMATCH rule, dose check, controls and four families. The A1X-C dumps are the ones made for s0's read; they are reused only if their sha256 values equal the ones banked for that read.

* **Dose check** as the reader computes it: mean `reward_labelled` over the last 36 updates minus the first 36, at least +1.0 point. Reference: s0 moved +2.3 points over the same two windows (0.7456 to 0.7688).
* **Reported beside it, deciding nothing:** the vetoed share over the same windows (s0: 0.2348 to 0.2014), and the paired difference between this arm and s0's final model on the same tokens. That difference mixes the lever with a four times larger dose, so it is never quoted as the lever's effect.
* Tier as the reader stamps it: NAVSIM v1.1, non-reactive open loop. Never a closed-loop claim.

## 6. Outcomes, committed now

Precedence as the sealed card: FAIL-BUILD, HALTED, ADVERSE, UNDERDOSED, KEY-MISMATCH, then OFFLINE-PASS or NULL. **The bar is OFFLINE-PASS.** Every other row is a miss.

| outcome | rule | next arm |
|---|---|---|
| **OFFLINE-PASS** | all five clauses | navtest at both inference seeds, then the same arm at training seed 1 |
| **ADVERSE, EP** | clause 4 fails on EP | the veto is enough to cost progress. Next: s0's reward with DDv2's released veto (NC and DAC only), a quarter epoch |
| **ADVERSE, other** | clause 4 fails on NC, DAC or TTC and not on EP; or clause 5; or K4 | s0's reward and veto with KL weight 0.20, a quarter epoch |
| **UNDERDOSED** | dose check fails | this arm for a full epoch |
| **KEY-MISMATCH** | as sealed | rank with the `gen` copy's own confidence (no training) |
| **NULL, rising** | guards hold, the mean gain on hold is between 0 and +1.0 and its interval is above 0 at both seeds | this arm for a full epoch |
| **NULL, flat** | any other NULL | s0's gain came from the positive reward. Next: s0's reward with the NC and DAC veto, a quarter epoch |
| **HALTED, FAIL-BUILD, NO_VERDICT** | as sealed | as sealed |

Every next arm that trains, and navtest, needs the PI's own go.

## 7. What not to conclude

* One training seed. A separated interval answers "another draw of logs", not "another training run" (H-ESTIM-SEED-1).
* A smaller gain than s0's does not show that the positive reward is needed: this arm has a quarter of the dose.
* Family cells are report-only. Every separated-worse row goes to the PI.

## 8. Cost

PI, 2026-12-22, verbatim: "Yes, run it", to "Run the veto-only RL arm, a quarter epoch, on Thor (about 4 GPU-hours)?". ESTIMATED from s0's pace (6.2 s per micro-step, MEASURED): 2.5 h of updates and 1.2 h for the four dumps. The launch gate and the five in-run probes come on top. The gate and the PACE stop keep s0's 8.5 s per micro-step, which would make the updates 3.4 h.
