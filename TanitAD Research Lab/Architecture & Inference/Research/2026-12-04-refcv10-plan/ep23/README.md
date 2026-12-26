# E-P2 and E-P3 (refcv10 perception, zero-training) -- README with the PRE-COMMITTED readings

Written 2026-12-06 by the E-P2/E-P3 agent BEFORE any oracle-agent score existed (E-P2) and before any probe was trained (E-P3).
PI approval 2026-12-06: "E-P2 and E-P3: about 3 GPU-h on the shared pod in total". Nothing is committed or pushed; the MM lands.
Evidence classes: MEASURED = ours, artifact path given; INHERITED = from another agent/doc, not re-verified here. Tier on every number below.

## E-P2 -- A1 with ORACLE agents, NAVSIM v1.1 navtest

**What is measured.** A1 = `nt-a1-s0` EMA-12,478 (md5 0dcb5056..., same checkpoint, same bridge, same flags as the banked navtest read). The ONLY change:
the learned agent head's slots (box / yaw / class / presence / rates) are replaced by ground-truth agent boxes at t0 from the OpenScene annotations of the
token's own frame (`code/build_gt_agents.py`). Everything downstream is A1's own: `AgentTokenEmbed`, soft-presence scaling, decoder cross-attention, the
scene/BEV path. Mechanism = `code/agent_oracle.py` (wraps `model.core.agent_head`; the learned head still runs on the same fmap, so RNG use and dtype are identical).

**Oracle definition (fixed before scoring).**
- Future-free: t0 frame only; rates = BACKWARD difference to t0-0.5 s (A1 trained on a central difference that needs t0+0.5 s; that frame is not read).
- Same label conventions as A1's training join: vehicle->automobile, pedestrian->person, bicycle->rider; every other class dropped; ego-footprint boxes dropped.
- Visibility: the oracle stands in for a PERFECT DETECTOR OF THE FRONT STITCH: kept iff |bearing| <= 60 deg, 0 < x <= 60 m, |y| <= 16 m; nearest first, pad 64.
- presence = 1 for a GT box (logit +20), exactly as `refc_agents.OracleAgentEmbed` does. Caveat (HYPOTHESIS): A1's learned head never emits presence near 1.0 on
  most boxes, so the oracle tokens are larger than anything A1 saw in training; a null result cannot exclude that A1's token gate treats them off-distribution.
  This is a limit of the readout, stated here, not tuned away.

**Comparison.** A1's own navtest read on the SAME 12,146 tokens, same scorer, same inference seeds (s0 = arm R8_LEGAL, s1 = R8_LEGAL_s1), banked at
`/workspace/r8ns/nt/x2x3/navtest/a1/scores_navtest/` (pod) = PDMS 83.3449 (s0), 83.2153 (s1) (INHERITED headline, re-read here from the CSVs).
Estimator: paired log-cluster bootstrap (`navsim_ci.paired_log_cluster_bootstrap`, log_name clusters, B=2000, seed 0). PDMS and NC / DAC / TTC / EP / C reported per seed.

**PRE-COMMITTED READING (seed-mean PDMS x100, oracle minus own, same tokens):**
- delta < +1.0 PDMS  => agent WIRING is the defect (the planner does not use agent information even when it is perfect) => supports P3.
- delta >= +1.0 PDMS => agent QUALITY limits A1 (a better detector would be read) => P3 is not the first lever.
Sub-scores are reported beside it and decide nothing; any sub-score separated worse goes to the PI.

**Controls that must read known values (smoke, 20 tokens, before the long rolls; gate `code/ep2_smoke_check.py`):**
C1 wrapper in pass-through mode == banked A1 rows bit-for-bit (max abs 0.0); C2 oracle != pass-through on >= 1 token (the path reaches the plan);
C3 oracle with ANOTHER token's boxes != oracle on >= 1 token (the plan reads which boxes); C4 all-padded agents != pass-through on >= 1 token (A1 reads agent tokens at all).

## E-P3 -- frozen-backbone probe: DINOv3 ViT-L vs A1's trunk  (design committed now; filled in below as built)

**Question (P6 row).** Does a frozen DINOv3 ViT-L/16 give a better per-waypoint scene signal than A1's own trunk, by more than a margin fixed in advance?

**Fixed in advance.**
- Backbones (both frozen, same input = the 416x1024 stitched navtest/navtrain frame the A1 bridge reads): (a) A1 EMA-12,478 trunk feature map; (b) DINOv3 ViT-L/16
  (LVD-1689M) patch tokens from REFe's `VitS16` trunk with the C1 container's weights, LoRA B zeroed (= the frozen pretrained trunk; C1 base tensors are
  frozen in training; EVIDENCE: INHERITED for the pretrained identity, MEASURED for max|B| = 0.2056 before zeroing).
- Query: a ground-plane waypoint (x, y) at time t, projected to the image through the SAME per-rig lift grid A1's bridge builds (`hires_lift_for_rig`), the
  backbone feature map bilinearly sampled there. Probe = same small MLP for both backbones, trained on navtrain (the 2,089-token sample whose frames are on the pod),
  scored on navtest. Candidate waypoints = the human future pose knots (0.5..4 s) shifted laterally by {-4.5,-3,-1.5,0,1.5,3,4.5} m (so both classes occur).
- Targets from the PDM metric cache (NAVSIM v1.1's own drivable-area map and observation): (T1) footprint of the ego box at the waypoint is inside the drivable
  area (DAC rule: all 4 corners in ROADBLOCK/INTERSECTION/CARPARK); (T2) the footprint intersects any tracked object at that waypoint's time.
- Metric: AUROC per target, with a log-cluster bootstrap CI (B=2000); paired delta (DINOv3 - A1) with its own CI.
- Controls that must read known values: a geometry-only probe (x, y, t, no image feature) = the floor; a probe fed another scene's features must fall to ~ the
  floor; the two backbones sampled at identical queries (same labels, same rows).
- **SWAP MARGIN (fixed now): +0.03 AUROC.** READING: DINOv3 swaps in (P6 supported) iff the paired delta of BOTH targets is >= +0.03 AND the lower CI bound of
  each is > 0. If the delta is < +0.03 on either target, P6 is NOT supported: keep A1's trunk. If a delta's upper CI bound < 0, A1's trunk is better.
  Scope: a linear-ish probe on frozen features is a necessary test only (a probe negative is not a negative about learnability, TRAPS.md).

## Addenda written BEFORE any oracle score and before any probe was trained (2026-12-06 ~00:00 pod time)

**E-P2 -- measured before the long rolls (CPU wiring test, 2 tokens, NOT a result):** A1's learned agent slots never exceed presence ~0.30 (top-1 0.2962 / 0.2947;
sum over slots 19-22), so A1's agent tokens are soft and small. The oracle's presence 1.0 is therefore a scale A1 never saw. The pre-committed reading above is kept
unchanged, and a SENSITIVITY arm is added that does not decide it: the same GT boxes at presence 0.3 (`--oracle on_p03`, seed 0). If the two oracle arms disagree by
more than 1 PDMS, the E-P2 reading is reported as "scale-dependent" and both numbers go to the MM.

**E-P3 -- fixed before the probe is trained:** probe MLP [F+G -> 256 -> 256 -> 2], GELU, BCE on both targets, AdamW lr 1e-3 wd 1e-2, batch 2048, 15 epochs, seed 0,
features standardised with train mean/std, no tuning on test; geometry G = (x/40, y/10, t/4, |y|/10). Train = the 2,089-token navtrain sample (the only navtrain
frames on the pod); test = navtest, every 2nd token of the sorted token list (6,073 tokens, ESTIMATED to halve GPU time). Only queries whose ground point projects
inside the image above the 43 equalised bottom rows are used (the same set for both backbones). Bootstrap: resample test logs, B = 1000 (not 2000: AUROC on ~340k
queries per draw), seed 0. A1's trunk features = the `fmap` tokens its agent head and decoder read (encoder output), sampled bilinearly at the query pixel.

## Results

### E-P2 -- A1 with oracle agents, NAVSIM navtest (filled 2026-12-06 by the E-P2 finishing agent; full read in `EP2_READ.md`)

MEASURED, `results/EP2_RESULT.json` (sha256 4234a406...), tier T1-family (NAVSIM v1.1 navtest PDM scorer, non-reactive, the model's own plan; the oracle arm is a CEILING, never a capability).
12,146 tokens, 136 log clusters; paired log-cluster bootstrap B=2000 seed 0; smoke gate PASS (C1 = 0.0, C2/C3/C4 changed 20/19/20 of 20 tokens).

| seed | own PDMS | oracle PDMS | paired delta (oracle - own) x100 [95 % CI] |
|---|---|---|---|
| s0 | 83.3449 | 81.8262 | -1.5186 [-2.1915, -0.9047] |
| s1 | 83.2153 | 81.8310 | -1.3843 [-2.0470, -0.7720] |
| seed mean | 83.2801 | 81.8286 | **-1.4514** (CI per seed only; no seed-mean interval was computed) |

**Pre-committed rule applied:** seed-mean delta -1.4514 < +1.0 => "agent WIRING is the defect (supports P3)". The rule gives that reading mechanically. It is NOT "oracle agents are neutral": the oracle is
separated WORSE on PDMS, NC, DAC, TTC and EP in both seeds (C unchanged at 100). Per the sub-score clause, these go to the PI. The README's own off-distribution caveat (oracle presence 1.0 vs A1's ~0.30)
is a live competing explanation; the sensitivity arm that addresses it (presence 0.3, seed 0, `pod_ep2b.sh`) ran on 2026-12-06 (seed 0): presence-0.3 oracle - own **+0.0804 [-0.1264, +0.2904]** (unseparated), presence 0.3 - presence 1.0 **+1.5990 [+1.0860, +2.1840]** (separated) => **SCALE-DEPENDENT** under the rule in the addendum; full read in `EP2_READ.md`, last section (`results/EP2B_RESULT.json`). It decides nothing about the rule above.

### E-P3

Already landed: see `EP3_READ.md` (P6 NOT supported).
