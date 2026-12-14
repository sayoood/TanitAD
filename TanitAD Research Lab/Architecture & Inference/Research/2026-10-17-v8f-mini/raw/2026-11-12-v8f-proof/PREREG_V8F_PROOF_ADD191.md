# PREREG ADD191 (WMHEAD) — does the world model's state know something about the planner's own errors? (diagnostic, no training of any model)

**Status: FROZEN 2026-12-14 by the coordinator, before any residual of any plan was joined to any world-model state.**

## 1. Why

* In every v8F arm the plan at inference comes from the S, T and O heads. The world model is a training loss (weight 0.1) and is never read between the tokens and the plan (`v8f_mini.py` `_forward`, read by the coordinator and by a fact-finding agent, `phasec/FACTS_PHASEC.md` section 1). So a better world model can reach the families only through the shared token adapter. That fits the record: arms that moved the world-model reads (rows 226, 228, 278, 283) moved no family on both seeds.
* Searching over actions with the world model was tried and failed (H-V8F-BETA-1, PLANTEST, PLANTEST2, PLANTEST3, PROOF-81). Giving its states to the planner as an input was not found in the register. That is an architecture change and needs the PI's go. This card is the zero-training test that says whether it is worth asking.
* O reads the scene tokens of the current frame and its ego history; the world model encodes a 16-frame window. It can therefore hold temporal scene content O does not see. Whether it does is the question.

## 2. Objects

* Checkpoints: RH_s0, RH_s1 (the base recipe, two bases) decide. C0R1Bb_s0 and C0R0Bb_s0 (the longer rollout against its control) are read beside.
* Windows: the eval-141 anchors at the planner's tick, at least the 2,399 windows of the T1 read; all from logged frames (T0). Inference path exactly `forward_infer`; no label enters a feature.
* Targets (residual = plan minus logged, same time base): signed speed error at 2, 4 and 6 s (LON, three targets) and signed lateral offset error at 2, 4 and 6 s (LAT, three targets). A window without a logged future at a horizon drops out of that target only.
* Feature sets, each a fixed PCA per fold fitted on the training folds (64 components per block):
  * F0 = ego history (speed, acceleration, yaw rate, 11 frames), O's own trunk state, the plan itself (speed and lateral offset at 1 to 6 s), nav command;
  * F1 = F0 + the encoded states L1, L2, L3 at the tick;
  * F2 = F1 + the imagined states under the model's own plan as action sequence (L1 at 2 s, L2 at 6 s; L3 at 12 s under the plan held at its last action).

## 3. Read (T0, CPU)

Ridge, alphas 0.1 to 1e6, out of fold by clip (five folds), inner groups by clip, as ADD189 AM1. R² of the residual against the fold's training mean. LON and LAT scores = mean R² over their three targets. Contrasts E = F1 − F0 (encoded) and I = F2 − F1 (imagined), clip-cluster bootstrap B 2,000 on per-clip sums.

**A contrast counts as present** on a base when its lower bound is above 0 AND its value is above the 95th percentile of 40 permutations in which the added block is exchanged between clips of the same speed band (three bands by mean speed). It needs both bases.

## 4. Controls (any failure = row 1)

1. The plan recomputed here equals the banked evaluation of the same checkpoint on the shared windows (max difference ≤ 1e-3 m).
2. The mean permuted contrast over the 40 permutations is ≤ +0.005 for E and I, LON and LAT, both bases.
3. An oracle block (the residual itself plus noise, set to explain R² 0.30) added to F0 is found on both bases.
4. Checkpoint sha256; feature sets contain no future frame (a test shifts the future of one clip and the features stay equal).

Detection limit, printed and quoted with the name: the smallest planted R² in {0.02, 0.05, 0.10} that the rule of section 3 finds on both bases.

## 5. Names, first matching

| # | name | condition | committed next step |
|---|---|---|---|
| 1 | `WMHEAD-INVALID` | a control fails | fix once |
| 2 | `WMHEAD-IMAGINED` | I present on LON or LAT | card for an arm whose O reads the imagined states, against the same arm with that input zeroed; the PI's go for the architecture change |
| 3 | `WMHEAD-ENCODED` | E present on LON or LAT, I not | the same card with the encoded states as the input |
| 4 | `WMHEAD-NONE` | neither | no wiring arm on this recipe: the state holds nothing linear about the planner's errors above the detection limit. The plan's Phase C then needs a design decision with the PI, because v8F as built cannot test "plans by imagination" |

## 6. Limits

T0, never driving performance. Linear read. The residual holds the driver's own unpredictability, so a small R² is expected even for a perfect feature. A present contrast says information exists, not that training will use it. Compute: CPU, under 2 h on box 2. Expected before the read: E small (0 to +0.03) on LON, nothing on LAT; I about 0.
