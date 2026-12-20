# PREREG ADD198 (TRAINCLAMP-R): ADD197 repaired, with a run-to-run noise floor

Owner: v8proof coordinator fork. Frozen before any ADD198 number exists. Box 2 and the dev box only, no spend. Tier T1-kin, never driving performance.

## Why this card exists (MEASURED)

* **ADD197 (card sha256 ec2d9a4e) is `TRAINCLAMP-INVALID` as committed. Its control c1 failed, and no primary was computed.**
  * c1 asked that a flag-off re-run of ADD194's DAG_s0 fine-tune on the patched tree, CTRL_DAG_s0_OFF (3,000 steps, box-2 GPU), equal ADD194 DAG_s0 bit for bit.
  * It did not: 252 of 276 final tensors differ, and the trace differs from the first logged row (`a197/diag/c1.json`).
* **The cause is the GPU, not the code.** A 150-step re-run of the UNPATCHED a193 tree with the same argv (`a197/kit/repl_a197.py`) differs from ADD194 just as much:
  * max relative loss-key difference at step 50: 6.8e-6 (unpatched) against 1.1e-6 (patched);
  * at step 150: 0.0666 against 0.0666;
  * the patched run and the unpatched re-run differ from each other by 3e-6 at step 150 (`a197/diag/trace_floor.py`, `trace_floor.json`).
* ⇒ On box 2's GPU, two runs of the same code and argv are not bit-identical. ADD197's c1 bar could not be met, so it measured nothing about the change.
* **The same measurement is a finding about every cross-run comparison on this rig.** After 3,000 steps the two DAG_s0 runs end at training ADE 1.888 against 1.905. Any difference between two trained arms is read against that floor (`H-ESTIM-SEED-1`).

## Lever, arms, run tree, primaries

As ADD197 (card sha256 ec2d9a4e, landed at 4dba461b), unchanged except where stated below:
* the lever is `--o-speed-feat-clamp 19.4`;
* the arms are DAGC_s0..2 and FLATDAGC_s0..2;
* the run tree is a193 at 3e264bbf with the two merged files;
* the primaries are P1 (`TC-*`) and P2 (`HWY-*`), with the same estimator and the same groups.

## What changes

1. **c1 becomes a deterministic code identity, measured on CPU.** The trainer's `--synthetic` world is run 30 steps, seed 5, with the argv `stack/tests/test_v8f_o_speed_clamp.py` uses (`RUN`), on the patched and the unpatched 3e264bbf trees, flag off, in fresh processes.
   * `c1-identity` PASS: every train-log row is equal on every non-timing key (all keys except `sec`), and every final checkpoint tensor is `torch.equal`.
   * `c1-reach` (must FAIL the identity): the patched tree with `--o-speed-feat-clamp` set to the synthetic world's median v0 differs.
2. **R, a replicate arm and the noise floor.** CTRL_DAG_s0_OFF (already trained under ADD197, the same flags as ADD194 DAG_s0, flag off) becomes the replicate R. It gets two T1-kin dumps:
   * R plain;
   * R_CLAMP: the a196 inference-clamp tool `v8f_t1_eval_ovr.py` (sha256 3131b096), `--o-speed-feat-clamp 19.4`, otherwise as ADD196.
   * The floors, both point estimates on highway:
     * F1 = |R_CLAMP − DAG_s0_CLAMP| (ADE6);
     * F2 = |R − DAG_s0| (heading).
3. **The names require the effect to clear the floor.**
   * `TC-BETTER` also needs |D_P1| > F1, and `TC-WORSE` also needs |D_P1| > F1.
   * `HWY-HIER-WINS` also needs |D_P2| > F2, and `HWY-HIER-LOSES` also needs |D_P2| > F2.
   * Otherwise the name is the NULL one, reported with both numbers.
4. **The reuse rule.** ADD197's HIER_s0 bank (c2 PASS, sha256 5272f1df… = ADD194's) and CTRL_DAG_s0_OFF's checkpoint are reused. ADD197's chain wrote no fine-tune of DAGC or FLATDAGC and no dump, so no ADD197 or ADD198 primary number exists.

## Controls (must PASS)

* c1-identity and c1-reach as above.
* c2–c6 as ADD197. c3 now also requires that R's cfg has no `o_speed_feat_clamp`.
* c7: R's and R_CLAMP's dumps hold the same 2,399 windows as the others.

`TRAINCLAMP-R-INVALID` (neither name is read) if any control fails.

## Reported beside

* Everything ADD197 lists.
* The floor rows, all four families on all groups: R − DAG_s0, R_CLAMP − DAG_s0_CLAMP.
* Every separated-worse row in them. A replicate with separated rows is itself the measurement of this rig's false-positive rate.

## Committed next steps

* As ADD197.
* In addition: if F2 ≥ the ADD194 DAG − FLATDAG highway heading point (+0.894), the rig cannot resolve the highway hierarchy contrast at three seeds. The next lever is more seeds on box 2, not another mechanism.
