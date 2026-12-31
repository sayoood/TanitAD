# PREREG ADD157 AM1 — compute on the pod, the trainer-selfcheck gate, the probe shas, R1 fixed

**Status:** frozen by the coordinator on 2026-12-06. This is after ADD156's name (row 224, ANTICOPY-FAIL-A4) and the PI's go. It comes before any ADD157 pod tree, real-data selfcheck, smoke, run or read exists.

It amends `PREREG_V8F_PROOF_ADD157.md` (sha256 a7b9cac69f7c6316…) section 4, the last paragraph only (compute and gate route). It also records the facts the card asks for before the first arm. Arms, factors, reads, bars, names and N1 are unchanged.

## 1. R1 is fixed by ADD156's name (card section 4 rule, applied)
* ADD156 named **ANTICOPY-FAIL-A4** (row H-V8F-PROOF-224, hold 159, commit ed88da47).
* So R1 = `--wm-rollout-k 10 7 3`, and the 2 x 2 runs in full: C0R0, C1R0, C0R1 and C1R1 on both bases, plus C0R0b and NEG. That is 10 runs.

## 2. Compute route
**PI, 2026-12-06, answering "Run ADD157 on the pod (~3.5 GPU-h), gated by the trainer selfcheck as ADD156/174 were?":** *"Yes, trainer gate".*

* **Where:** the shared RTX A5000 pod, in its own folder `/workspace/v8proof/a157`.
* **Locking:** every GPU step runs under `flock /workspace/locks/gpu.lock`, yields to `PRIORITY_refcv9`, and is posted in `/workspace/SHARING.md`.
* **Where it does not run:** the ZeroGPU and box-2 route of section 4 is not used.
* **Pace:** UNMEASURED until the smoke. The smoke is one 60-step run of C1R1_s0 before any full run.
* **Estimate and STOP:** ESTIMATED 3.5 GPU-h for the 10 runs. STOP if realised + projected GPU time exceeds 5.0 GPU-h, or if the smoke's projection exceeds 5.0 GPU-h.

## 3. Gate (the trainer route of ADD156 AM1 and ADD174 section 10 A1)
Each run gets a real-data CPU selfcheck on the pod. Its PASS record binds:
* the run's argv sha256;
* the tree file shas (`tree_a157`, every file sha-verified against `rhacc10k/tree` plus the port, `PINS_ACTCONS_RH.sha256`);
* the cache manifest sha256;
* the probe file's sha256.

The record is written by the chain, never by hand. A run starts only on its PASS.

Conditions per arm:
* SELFCHECK PASS and declared-vs-built PASS (the trainer's `FLAG_CHECKS`, including the four act-cons entries);
* G-LIVE with every declared loss term finite;
* for C1 arms, `act_cons_probe.n_valid > 0` and a non-zero predictor gradient from `act_cons`;
* for C0 arms, none of the act-cons keys;
* `levers.dagger_p` = 0;
* step 0 equals RH_s<b> bit for bit.

The g1 to g7 refusals and both mutations are properties of the port. They read RED in its tests (`actcons_rh/checks/`) and are not re-run on the pod.

This route does not use a `launch_gate.py` `v8f_mini` profile. That is stated as a limit, as for ADD156 and ADD174.

## 4. The frozen probes (fitted 2026-11-28 on 226 train clips; eval-141 disjoint), sha256 from `actcons_rh/probe/PROBES.sha256`

| file | sha256 |
|---|---|
| PROBE_RH_s0.pt | 22defd35f030222b4fc52237ade36cda5d87ac3e70828f6633e81a239cedbfab |
| PROBE_RH_s1.pt | 8e24cf55a775aaec4f8b11d9b1c47822f4a29a8128fe8f7c0470eb1815ee53cf |
| PROBE_RH_s0_NEG.pt | 6b3e63ae3717be4e015f9df2682c87a96a2bc35fd37c26ee27a5a5a7fd1aa8ac |
| PROBE_RH_s1_NEG.pt | 7a5cfde803f58608d0911e95c9aff0ab404af517e67a5fb96fc5c1185d62fca4 |
| PROBE_RH_s0.json | 450411893301f40418f3e6638e4b3a60c6e9d0f3bc368827221100e46bedc5c3 |
| PROBE_RH_s1.json | f50518f66d47a50d34bf2dbb889add564d056b7ed15dfd2af8dd50d227f0b15f |

Limits:
* lambda 100 is the edge of the fit grid;
* the probes were fitted on dev-box-encoded states, while the pod trains on `cache_union`, whose datascale part was encoded on another device (about 2.4 % per token, card section 8).

The A4 read uses ADD155's own out-of-fold eval probes, never these training probes (card, Goodhart rule).

## 5. Order
1. Build `tree_a157` and ship the probes, both sha-verified.
2. Render the 10 argv.
3. Selfcheck all 10 (CPU).
4. Smoke of C1R1_s0 (60 steps).
5. Runs, in this order: C0R0_s0, C1R1_s0, C1R0_s0, C0R1_s0, C0R0_s1, C1R1_s1, C1R0_s1, C0R1_s1, C0R0b_s0, NEG_s0. A partial stage still gives a complete base-0 2 x 2.
6. Pull, bank on HF, and read with the frozen readers.
