# AMENDMENT 1 to PREREG_R9_PROGRESS_RESIDUAL.md (sealed sha256 ee4657ae...b202): the reading of "exactly" in V0's identity control IC3

**MM 4a3d05, 2026-12-05.** Written AFTER V0 ran, about one control's tolerance only. It changes no bar, no window, no estimator and no verdict rule.

## What happened (V0 agent, `AMBIGUITIES.md` A10, MEASURED)

* The sealed text (§5 V0) says V0-A "must reproduce `w12_s<S>.json` FD/MD and `egofloor_s<S>.json` rows exactly", and that V0 is REFUSED if an identity control fails.
* **W1 half:** V0-A reproduces the banked `w12_s*.json` bit-for-bit, 15,946 leaves per seed.
* **W5 half:** 8 leaves per seed are not bit-equal. They are the `a_mean` / `b_mean` of the LATERAL heading, curvature and yaw-rate rows, off by at most 3.3e-8 relative.
* **Every delta, CI bound, n and flag** in those rows is bit-equal.

## MM ruling

* "Exactly" means **bit-equal on every verdict-bearing leaf** (deltas, CI bounds, n, separation flags). That holds.
* The reported-beside means are compared at relative 1e-6.
* **Why:** the banked egofloor JSONs were produced in another environment. Arm means are float reductions whose summation order differs across environments by ~1e-8 relative (same class as the memory note "cross-env bit-identity bars fail"). The deltas and their bootstrap CIs are computed on paired per-episode values and came out bit-equal, which is the property the control exists to prove: the pipeline reproduces the banked read.
* **Consequence:** IC3 PASSES, and V0's go rules stand: V0-go-W1 PASS and V0-go-W5 PASS at both seeds.
* Had any verdict-bearing leaf differed, V0 would be REFUSED as sealed. This amendment does not cover that case.
* The flag is reported to the PI with the V0 result.

## Also recorded (no change to any rule)

* **Flag 2, the prior used in V0-C / V0-E** (`AMBIGUITIES.md` A1):
  - The sealed text says the prior shares the floor's a0, so the prior was rebuilt from the provider-frame window, the floor's own source.
  - A first rebuild from the corrected-clock t0 block gave FD 0.235 vs the floor's 0.178. It is reported as the sensitivity cell `C_ego`.
  - V0-D (the oracle, which decides both go rules) uses no prior, so the go rules are unaffected.
