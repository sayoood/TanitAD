# PREREG ADD178 — AXC1D: AXC1 with the imagined term depth-balanced, both bases, 2 runs

**Status: frozen by the coordinator on 2026-12-06, after the AXC1 reads were assembled (18:07:11Z) and named AUXC1-FAIL-NOTLEARNED, and before any AXC1D code, selfcheck, GPU step or read.** It carries out `PREREG_V8F_PROOF_ADD177.md` (sha256 3af6e663…) section 7, bullet AUXC1-FAIL-NOTLEARNED, branch "the imagined states do not carry it even in the readers' form": "next arm AXC1D: AXC1 with the imagined term depth-balanced (each depth h of the free run carries equal total weight …), 2 runs, same W 22.01". Everything in ADD177, ADD174 and AM1 to AM5 not named here stands, including the readers, bars, estimators, controls and the head-read rule (NOTE 9427ef43, section 2).

## 1. Trigger (MEASURED; A3/A4 and head read T0; families T1-kin/hb0.2)
* AXC1 (`C:/Users/Admin/v8proof_reads/READ_A3A4_AXC1.md`, `anticopy/b2fam/read/VERDICT_ACFAM_AXC1.md`, `next_arms/headread/out/HEADREAD_SUMMARY_AXC1.md`): controls ALL PASS; bars 1/2/3/4 = F/F/P/F; first failing in card order = bar 2 → **AUXC1-FAIL-NOTLEARNED**.
* Head read on AXC1 (context 1 = its training form for the auxiliary): L1 k10 SEEDS-DISAGREE, imagined minus copy s0 −0.005 [−0.182, +0.167], s1 −0.436 [−0.755, −0.171], control (a) green at both; L2 k5 INSTRUMENT-LIMITED (control (a) s1 [−0.085, +0.326]), s0 +0.219 [−0.001, +0.433], s1 +0.311 [+0.116, +0.528]. Another-direction condition False.
* Bar 3 deciding pair AXC1 − CTL: no family or headway cell separated worse. Beside, deciding nothing: the headway contact cell (C) reads separated worse for AXC1 − RKHI and AXC1 − AXRK4.
* So matching the auxiliary's rollout form to the readers' (context 1) did not make the lead gap readable at L1 k10. ADD177 section 2 measured the other structural difference: the depth-10 state carries 6 of 105 imagined entries per window (5.7 %), against 15 at depth 1.

## 2. The change (one lever: the weighting over depth)
* **Code:** a new tree `anticopy/b2/tree_d1` = a file-by-file sha-verified copy of `tree_c1`, patched only where the auxiliary's imagined-state loss is reduced (`WMAux._aux_state_loss` / `aux_terms`, `v8f_mini.py`) and in the trainer's flag set.
* **Flag:** `--wm-aux-depth-bal {0, 1}`, default 0 (the current reduction: the mean over every valid (anchor, depth) entry). At 1 the loss is first averaged over the valid entries of each depth h = 1..k, then averaged over the depths that have at least one valid entry, so every depth carries equal total weight. Labels, mask, head, targets and the context-1 re-roll are unchanged.
* `FLAG_CHECKS` entry `lever:wm_aux_depth_bal`; the declared-vs-built record reads the reduction the BUILT loss used.
* **Arm:** `AXC1D_s0` (init RH_s0, seed 0), `AXC1D_s1` (init RH_s1, seed 1); folder `/workspace/v8proof/run_axc1d`. **Argv = AXC1's argv token for token, plus `--wm-aux-depth-bal 1` appended and the new `--out`.** W 22.01, `--wm-aux-ctx 1`, reach (10, 7, 3), `lead30`, steps, lr, banks, seeds unchanged. The render asserts that only those positions differ.

## 3. Launch gate (ADD177 section 4 route, plus the depth reduction)
* As ADD177 section 4 (SELFCHECK, declared-vs-built, G-LIVE, `wm_aux_probe`, R2 non-zero predictor gradient at every level, weight within 1 % of 22.01, ctx readback aux 1 / level loss 3, i1 to i3), with the PASS record binding argv sha256 and tree sha list.
* **D1 controls that must read exactly 0.0:** (a) a batch where every depth has the same number of valid entries: balanced minus unbalanced term = exactly 0.0; (b) reach k = 1: exactly 0.0; (c) W = 0: head and predictor gradient differences exactly 0.0.
* **D2 must read > 0:** on the real probe batch, balanced minus unbalanced term differs (the masks give 16 − h entries per depth), and the depth-10 entries' share of the head gradient rises against depth-balance 0.
* **D3 mutations that must make the selfcheck RED:** m1 the per-depth averaging removed (reduction back to the flat mean); m2 the flag's value not applied in `make_config`; m3 `.detach()` on the balanced term.
* **p1'':** at `--wm-aux-depth-bal 0`, 20 real-data CPU steps of AXC1_s0's argv are bit-identical on `tree_c1` and `tree_d1` (model and optimizer state), with a deliberate regression that must differ.

## 4. Reads, bars, names
Same readers and bars as ADD177 section 5 with AXC1D in AXC1's place; bar 4 against RKHI at RH_s0 with the floors of the same CTLb and CTL runs. Beside, deciding nothing: AXC1D − AXC1 (the depth lever alone), AXC1D − AXRK4, the ctx-3 head read (NOTE 04781ce3), the headway C cell against RKHI and AXRK4. Names, first failing in this order: `AUXC1D-PASS`, `AUXC1D-INVALID`, `AUXC1D-FAIL-COST` (3), `AUXC1D-FAIL-NOTLEARNED` (2), `AUXC1D-FAIL-A4` (1 or 4).

## 5. Consequence, committed for each name
* **PASS:** AXC1D's recipe is ADD157's world-model factor in place of RKHI; A5 and the B5 route follow (ADD174 section 8 PASS).
* **FAIL-A4:** ADD157's consistency term on AXC1D's base, read through ADD157's own frozen probe.
* **FAIL-COST:** AXC1D at W 5.503, 2 runs.
* **FAIL-NOTLEARNED:** the head read decides (NOTE 9427ef43 section 2). Another direction → the card for A3 through a probe fitted on imagined states. Otherwise every lever on the auxiliary branch has been tried at the head (dose, form, depth), and **the remaining levers need a PI decision: the B5 route (the planner reads the imagined gap, an architecture change) or an encoder-side change.** That is the named blocker; what unblocks it is a PI go for one of them.
* **INVALID:** fix the failing instrument and re-read; retrain only if a training-side control failed.

## 6. Compute and stop
* Shared RTX A5000 pod, `flock /workspace/locks/gpu.lock`, yields to `PRIORITY_refcv9`, SHARING posts, resume from `ckpt_last.pt`.
* **ESTIMATED:** the reduction changes no forward or backward cost, so AXC1's measured 3,180 GPU-s for two runs is the estimate.
* **Budget:** inside ADD174's 4 GPU-h line: used 4,560 + 2,780 + 3,180 = 10,520 GPU-s; left 3,880 GPU-s.
* **Stop:** realised AXC1D GPU time above 3,880 GPU-s (the line would be exceeded), or after AXC1D_s0 a `gpu_s` above 1,940: the chain does not start s1 and reports. ⛔ The coordinator does not raise the line; going beyond it is the PI's call.
