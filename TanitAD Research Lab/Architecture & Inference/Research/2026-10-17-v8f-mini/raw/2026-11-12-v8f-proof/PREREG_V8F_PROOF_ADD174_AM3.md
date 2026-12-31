# PREREG ADD174 AM3 — the pod-vs-dev-box identity check names its path fields and its measured readbacks

**Status:** frozen by the coordinator on 2026-12-04, after the first pod identity check (podid) and before any per-run selfcheck, smoke or training run on the pod. It amends one bullet of `PREREG_V8F_PROOF_ADD174_AM1.md` section 4 (sha256 7128b27e…). Everything else in the card, AM1, AM2 and `anticopy/PREREG_V8F_PROOF_ADD156_AM2.md` stands.

**Disclosure.** This amendment was written AFTER seeing the podid output. The chain stopped at 2026-12-04T16:03:17Z (`run/PODID.json`, log line "levers False dvb True keys True"). A recursive diff of the two `levers` records found exactly five differing leaves, and no other leaf in `levers`, `declared_vs_built` or the key set:

| leaf | pod | dev box | why |
|---|---|---|---|
| `dagger.dagger_bank` | pod path | dev-box path | path flag, substituted by AM1/AM2 by design; `dagger.dagger_bank_sha256` is equal |
| `init_ckpt.path` | pod path | dev-box path | path flag, substituted by design; `init_ckpt.sha256` equal (351bb5f2…) |
| `wm_ladder_readback.built.w_in_loss[0]` | 1.000002145767212 | 1.0000022649765015 | a MEASURED readback (effective weight of each rollout level in the loss), computed by CPU kernels |
| `…w_in_loss[1]` | 0.999979555606842 | 0.9999794363975525 | same |
| `…w_in_loss[2]` | 0.9999948143959045 | 0.9999951720237732 | same |

The largest relative difference of the readbacks is 3.6e-7. AM1 already accepts that CPU kernels differ across machines for the loss terms; this readback is the same kind of quantity, recorded under `levers`.

## The amended rule

* The levers, the declared-vs-built record and the state-dict key set must be EQUAL, with exactly these three named exceptions:
  1. `dagger.dagger_bank` and `init_ckpt.path` are compared by their recorded sha256 (`dagger.dagger_bank_sha256`, `init_ckpt.sha256`), which must be EQUAL; the path strings are not compared.
  2. `wm_ladder_readback.built.w_in_loss` must agree element-wise within a relative 1e-5 (28 x the observed maximum, and 1,000 x below the 1 % weight tolerance of AM1's `wm_aux_probe` rule).
  3. Nothing else is exempt. Any other differing leaf, a new leaf, or a missing leaf still refuses the pod route.
* The loss terms stay reported-only, as in AM1.
* The exceptions are listed by name in `pod_chain.py`'s podid step, so a new difference cannot pass through a general tolerance.
