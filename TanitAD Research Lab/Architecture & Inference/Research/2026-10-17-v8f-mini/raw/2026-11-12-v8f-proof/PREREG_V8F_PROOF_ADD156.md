# PREREG ADD156 — ANTICOPY: the B4 anti-copy half of Phase B lever 1 on the flagship (multi-step rollout loss, fine-tuned from RH)

**Scope, first: this card tests ONLY the anti-copy half of lever 1 (B4: the world model's multi-step rollout loss). The action-consistency term of PROOF-76 is NOT tested here**; it needs a port onto the RH trainer with new launch-gate entries and runs under its own card ADD157 (PI 2026-11-28 "Yes, add the entries") as a 2 x 2 with this card's lever. Frozen 2026-11-28 before any arm was built, gated or trained. Basis: card ADD155 (rows 221-223: the imagined lead gap COPIES and answers the ego's acceleration with the WRONG sign); PI 2026-11-28 "Yes, card and run" for lever 1, of which this is a strict subset (coordinator, same day). Compute (PI): ZeroGPU daily 40 minutes, the $2 credit, box 2; nothing launches before the ZeroGPU rehearsal verdict and the coordinator's quota confirmation.

## 1. Facts this card rests on (MEASURED, read from source and checkpoints)

* RH_s0..s2 (stage B of record) carry NO multi-step world-model rollout loss: their cfg reads `wm_rollout_k` (1, 1, 1), the one-step `LevelConfig` default (`ckpt["cfg"]`, read 2026-11-28). "RH" is the rollout-history DAgger recipe of stage B (`--dagger-p 0.1`, bank under readout `causal_g1x`, heading bound 0.2, 3,000 steps; `CANDIDATE_SPEC_V8F_10K_2026-11-20.md` line 63).
* The lever exists and is gated in the RH trainer `rhacc10k/tree/stack/scripts/v8f_mini_train.py` (sha256 f97f0b43ecfe7cf18e9bd0486574980abbeb2eaa349db7739af5b80b76ce048d): `--wm-rollout-k K1 K2 K3` (line 329), G-DVB entry `lever:wm_rollout_k` (line 127), the declared-vs-built check counts the free-run predictor calls of the BUILT loss and refuses a reach the window cannot hold (lines 992-1012). Launch gate `launch_gate.py` sha256 0f0593c61d512840db7713158252ce462a85f9d62431502a166ac89617643a35, unchanged by this card.
* Precedent: card LADDER (row H-V8F-LADDER, 2026-11-09, M2b): the k-step reach (R35 - S35) raised the world model's latent skill over copy-last above the seed spread at every level at both seeds. That read was in latent space; whether the reach makes the imagined LEAD move is what this card reads (ADD155's A3 / A4 instruments).

## 2. Arms (all 3,000-step fine-tunes from RH, the stage-B recipe of record unchanged: `--init-ckpt RH_s<b>`, fresh optimiser, RH's own DAgger bank and readout, `--dagger-p 0.1`, every other flag RH's argv)

| arm | lever | bases (init, fine-tune seed) |
|---|---|---|
| CTL | none (the recipe, 3,000 more steps) | RH_s0 seed 0; RH_s1 seed 1 |
| CTLb | none, replicate: fine-tune seed 100 | RH_s0 only (the noise floor) |
| RKLO | `--wm-rollout-k 5 3 2` | RH_s0 seed 0; RH_s1 seed 1 |
| RKHI (named arm) | `--wm-rollout-k 10 7 3` (L1 2.0 s; L2 2.8 s; L3 2.4 s; reach k x cumulative stride + 1 = 11, 15, 13 <= hmax 16) | RH_s0 seed 0; RH_s1 seed 1 |

`--wm-rollout-w` 1.0 (default), stride and context defaults. 7 runs, about 35 ZeroGPU minutes (ESTIMATED, `hfjobs/ZEROGPU_V8F_TIMING.md`). Each run needs its own `launch_gate.py` PASS token bound to commit, argv sha256 and data manifests; the build note (`anticopy/BUILD.md`, frozen and hashed before the first run) records every argv, the expectation strings (`levers.wm_rollout_k`) and the token files.

## 3. Reads, by frozen readers (sha256)

* **A3 / A4 (T0, dev-box CPU):** `wua/wua_extract.py` 039181c1aba46deb35404024068cf3406193696f43a0caf431302dd94388898d and `wua/wua_imag.py` 1d2dd8027dbb407cb07cb6f9eb0b5e4ed7234410fd243a0b6538bc639608d978 (probes `wua/wua_a1.py` 3ca2befb1f09ca3b19d9a555233308433ce330fa52ff2578e319429b3f12b0d8, labels `wua/wua_labels.py` 1523d7c858c66c3d5f9caee69a8a9aec0721de8bf0366a8a128da14cd9a70afb), run unchanged with the checkpoint path as the only input (a path-only wrapper; the extraction's sha assertion against `INPUTS.json` is replaced by the BUILD.md sha list). eval-141, the A3 cells and A4 cells of ADD155 sections 3 and 4, its labels and intervals.
* **Four families (T1-kin/hb0.2, box 2 only when `BOX2_BUSY.txt` is absent):** the pinned evaluator `v8f_t1_eval.py` 61e140edb9da01acbbba4eef81e74bbb68b57e2ff31842e05958759446d97397 under the study's rollout settings of rows 210-218 (readout K, planning cycle 2.0 s, `--nav deadreckon --scene logged --schedule periodic --limit causal`), read by the family rule of `rhacc10k/read/read_rhacc10k.py` 0a4408b1f6abbc9ca635568ae2a0ac258d3ade8a12b9957eaae7a66567c08c73 as a module, unedited; pairs RKHI - CTL and RKLO - CTL per base, paired episode-cluster bootstrap (B 2,000) pooled over the two bases. LONGITUDINAL, LATERAL, TACTICAL, STRATEGIC all four (strategic in full since the PI's 11-16 ruling).

## 4. Committed bar and names (both outcomes committed now)

For a lever arm X in {RKHI, RKLO}, on both bases:
1. **A4:** the imagined lead gap's response to the ego's acceleration at 2 s reads KINEMATIC at level 1 (k 10) AND level 2 (k 5) (ADD155 section 4's rule over the two bases: mean slope in [0.5, 1.5] and lower bound > 0 at each base).
2. **A3:** no `lead_gap` or `speed` cell of ADD155 section 3 reads WORSE-THAN-COPY.
3. **Families:** no cell of the four families is separated worse than CTL (pooled paired interval entirely on the worse side).
4. **Above the floor:** the A4 level-1 slope difference X - CTL at base RH_s0 exceeds |CTLb - CTL| at that base.

**`ANTICOPY-PASS`** if 1 to 4 hold for RKHI (named arm; RKLO reported beside and names `ANTICOPY-PASS-LO` on its own). Otherwise exactly one name, first failing in this order: **`ANTICOPY-FAIL-COST`** (3 fails), **`ANTICOPY-FAIL-COPY`** (2 fails), **`ANTICOPY-FAIL-A4`** (1 or 4 fails). Consequence, committed: PASS -> RKHI's reach is the rollout factor of ADD157's 2 x 2 and enters the scaled-run candidate; FAIL-A4 (HYPOTHESIS, the likely outcome: reach alone teaches dynamics, not the sign of the ego-lead interaction) -> the reach is still carried into ADD157 as its rollout factor, and the consistency term is the next lever; FAIL-COPY or FAIL-COST -> RKLO's dose is read; if RKLO also fails, ADD157 runs its consistency factor on CTL only. Beside, deciding nothing: the change of A3 skill and A4 slope X - CTL per cell, A2 of ADD155 on each arm.

## 5. Controls and deliberate regressions (each must read its known value)

* **g1 gate regression (must FAIL):** the launch gate run on an RKHI argv against a copy of the trainer whose line applying `wm_rollout_k` is mutated to the default must refuse at G-DVB `lever:wm_rollout_k`. A gate that passes it voids the arm.
* **r1 reader regression (must read COPIES exactly):** `wua_imag.py`'s A3 on an extraction whose rollout states are replaced by the start state (copy-last) gives MSE(imag) - MSE(copy) = 0.0 exactly on every cell.
* **r2 zero offset:** ADD155's c9 (an offset of 0 gives a rollout difference of exactly 0.0) on every arm.
* **r3 identity:** CTL's checkpoint at step 0 equals RH bit for bit (init load), and its reads at step 0 reproduce ADD155's RH values.
* **live:** each run's selfcheck shows the k-step term in the loss with a finite value and a non-zero predictor gradient on RK arms, and no such term on CTL (the gate's G-LIVE).
* Noise floor: CTLb - CTL (base RH_s0) on every A3 / A4 cell and family cell, reported beside every lever difference. Intervals answer another draw of episodes; the two bases and CTLb carry training variance; inference is deterministic (ADD155).

Tier: T0 for A3 / A4 (world-model diagnostics, never driving performance); T1-kin/hb0.2 for the families (kinematic rollout on the model's own actions, logged camera frames, the lead does not react). Limits: two bases (training-seed claims need both), one corpus (eval-141), probes linear.
