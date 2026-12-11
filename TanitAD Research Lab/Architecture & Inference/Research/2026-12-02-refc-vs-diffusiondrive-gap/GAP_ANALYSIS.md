# Why the hierarchical refc line does not drive at DiffusionDrive level: gap analysis

MM 4a3d05, 2026-12-02. PI order (chat): "I need a deep investigation and real discipline to find the gaps." Inputs:
`WORKS_RECIPE.md` (agent A, Sonnet: DD v1 / v2 / REFe P6), `REFC_LINE_RECIPE.md` (agent B, Sonnet: refc line), both
beside this file and compiled from sources they cite (their "GOALS:" / "REG:" line numbers refer to the register and
registry at tip 9eea618b); the MM re-verified the load-bearing items (DD v1 Tab. 3 from the PDF page rendered with
`render_page.py`; the NT-DECIDE status; the gate values, measured here with `gate_read.py`).
Evidence classes: MEASURED (ours, with artifact) / PUBLISHED (paper, table) / INHERITED / ESTIMATED / HYPOTHESIS.

## 0. The question, restated by the evidence

The programme CAN train a DiffusionDrive-class driver. It has not trained a HIERARCHICAL one.

| model | navtest PDMS | class / source |
|---|---|---|
| DiffusionDrive v1 | 88.1 | PUBLISHED, 2411.15139 Tab. 1 |
| DiffusionDriveV2 | 91.2 | PUBLISHED, 2512.07745 Tab. 1 |
| REFe P6 (ours) | 91.20 [90.41, 91.98] | MEASURED, register "PREREG_P6 RESULT" |
| refcv7 step 50,400 | 70.20 [68.55, 71.82] | MEASURED, registry (LEGAL inputs) |
| refcv8 EMA-48,852 (shipped) | 57.84 [55.79, 59.86] | MEASURED, A-R8-NS1 RESULT; STOP baseline 61.82 |
| refcv8 WiSE blend theta_0.5 | 72.78 / 72.90 | MEASURED, R8-WISEFT STAGE 2 |
| refcv9 (E3) | never scored on NAVSIM | its bars are perception + PhysicalAI T1 |
| nt-a1-s0 (refc retrained on navtrain) | never scored | trained 10-26; H-NT-DECIDE-1 UNTESTED |

**Bottom line.** The planner mechanism is DiffusionDrive's (R8-DD-CONFORM-1) but it is starved: it reads one front
camera from another dataset, its scene-grounded attentions are gated almost shut and do not open (sec. 1a), the backbone
receives 0.016 % of its update from the planning loss, and selection has no safety terms. The one experiment built to
split "data" from "sensors/backbone" was trained on 10-26 and never scored (P1). refcv9 then spent its budget on the
6th-ranked cause with bars that cannot show DD-level driving (P2, P3). Nothing here says a hierarchy cannot drive; it
says ours has never been given the inputs, the in-domain data or the gradient that DD's planner gets, and that the
hierarchy's own contribution is unmeasured above zero (G6).

## 1. Ranked gaps (largest measured or published effect first; Rule Zero 5)

| # | gap | size | class | what DD / REFe do instead |
|---|---|---|---|---|
| G1 | **Domain, data and sensors, inseparable so far.** refc trains on PhysicalAI-AV (4,572 clips) with ONE front camera at 416x1024 and is scored ZERO-SHOT on NAVSIM. | REFe in-domain, 4 cameras, no scorer: 88.82 / 89.15 vs refc's best 72.78 => **~16 PDMS**, confounded (data + sensors + backbone + planner differ) | MEASURED (R8-WHYPOOR (1)) | DD: navtrain from scratch, 100 epochs, batch 512, 3 front cameras 1024x256 + rasterised LiDAR BEV, ResNet-34 (PUBLISHED p.7 sec. 4.2). Camera-only LTF: 83.8 (PUBLISHED, cited in PREREG_NT_DECIDE). |
| G2 | **Decoder drift on later training.** refcv7 -> refcv8 lost 12.36 navtest PDMS [10.87, 13.90]; a decoder-only weight blend recovers +12.97 (navtrain sample), the full blend +14.93 on navtest. ⚠ E3 (refcv9) warm-starts from refcv8 EMA-48,852, the drifted checkpoint. | **~12-15 PDMS** | MEASURED | — (DD trains once from scratch in-domain) |
| G3 | **Selection has no safety terms, and the pick is far from the fan's best.** 4 log-imitation critics; drivable critic off until refcv9. refcv7 fan oracle ADE 0.114 vs selected 0.277 m (T0 diag); refcv8's own pick 0.2956 m vs the kinematic prior 0.2886 m at 2 s: **the learned pick does not beat physics on its own training domain**. | REFe: PDM-target scorer +3.79 [+3.05, +4.54]; 4.15 of REFe-vs-refc's 6.30 points sit in NC/DAC-zeroed tokens | MEASURED (REFe), PUBLISHED (DDv2 selector +1.0, RL ~+2.1) | DDv2: sub-score selector + RL; REFe: scorer fine-tuned on NAVSIM PDM targets. REFe P6's remaining gap is also selection (best-of-64 97.90 vs pick 91.20). |
| G4 | **The backbone is not trained by planning.** Trajectory loss = **0.016 %** of the trunk update in refcv7 (agent 50.1 %, box3d 35.7 %, map 0.014 %). The planner reads features shaped by detection. | not priced in PDMS; mechanism for G3 and G5 | MEASURED (P-GRAD, R8-WHYPOOR (3)) | DD/TransFuser train backbone + planner jointly on the planning loss in-domain. |
| G5 | **The decoder's scene grounding samples a near-empty map.** `--bev-coupling` (DD's waypoint-indexed spatial cross-attention) is in refcv6-9, but its BEV is the 10 cm map branch (refcv8 own sidewalk precision ~25 % at 0-5 m, edge IoU ~0.001) and it sits behind a zero-init gate. | DD's own ablation prices grounding at **+32.0** (55.1 -> 87.1) on a LiDAR-fused BEV; agent/map query attention alone +30.0 | PUBLISHED (DD v1 Tab. 3, p.7, read from the rendered PDF); gate values: see sec. 1a | DD samples TransFuser's camera+LiDAR BEV at the trajectory's waypoints, then agent/map query attention, 2 cascade layers. |
| G6 | **The hierarchy, as wired, adds nothing measurable.** A PERFECT tactical layer fed at T0 buys +0.04 / +0.09 m S6 ADE, not separated (R8-ORACLE NO-HEADROOM); strategic layer off. Tactical outputs reach the planner only as priors / grafts / selection weights. | 0 measured | MEASURED | DD has no hierarchy; REFe has none either. The hierarchy is our thesis and has no measured gain yet. |

### 1a. Gate values of the decoder's grounded attentions (MEASURED 2026-12-02, this investigation)

`gate_read.py` (this folder) on EMA checkpoints copied read-only from Thor (CPU, mmap); raw `gates_all.json`.
"reach" = |gate| x ||bev_wp.output_proj.W||_F / ||cross.out_proj.W||_F, a WEIGHT-level proxy of how far the branch can
move the query relative to the un-gated content attention over the trunk tokens; not an activation measurement.

| checkpoint | bev_wp.gate, decoder layers 0 / 1 / 2 / 3 | BEV reach | agent_gate 0-3 | agent reach |
|---|---|---|---|---|
| refcv8 EMA-48,852 (shipped; `/home/nvidia/r8ns/ckpt/ckpt_ema_48852.pt`) | 0.0807 / -0.0526 / -0.0218 / 0.0541 | 0.026-0.094 | -0.030 / 0.024 / -0.001 / -0.022 | 0.001-0.023 |
| refcv9 D1 EMA-36,000 (redesigned map, `r9e3-K2DC02-d1/model_ema.pt`) | 0.0685 / -0.0506 / -0.0156 / 0.0519 | 0.020-0.080 | -0.055 / 0.021 / -0.000 / -0.026 | 0.000-0.047 |
| nt-a1 EMA-0 (= theta_DEC, refcv8 decoder blend) | 0.0814 / -0.0525 / -0.0253 / 0.0468 | 0.030-0.095 | -0.015 / 0.014 / -0.001 / -0.023 | 0.001-0.024 |
| nt-a1 EMA-12,478 (2 epochs IN-DOMAIN on navtrain) | 0.0742 / -0.0507 / -0.0238 / 0.0561 | 0.028-0.086 | -0.029 / 0.019 / -0.000 / -0.022 | 0.000-0.024 |

refcv9 D1 also has box-token gates: -0.105 / -0.046 / 0.023 / -0.036 (operative), -0.060 / -0.010 (tactical).

**Reading.** (1) The grounded attentions are nearly SHUT in every checkpoint: the BEV branch reaches at most ~10 %, the
agent branch at most ~5 %, of the content attention's weight scale. (2) They do not move: refcv9's 36,000 steps with a
redesigned, better map (D1 map primary +0.089 vs K2) and nt-a1's 12,478 IN-DOMAIN steps leave every BEV gate within
0.013 of refcv8's. (3) It is NOT weight decay: AdamW 1e-4 at lr 1e-4 shrinks a weight by ~5e-4 relative over 50,000 steps
(ESTIMATED from the recipe, `build_optimizer` refc_v3_train.py:9304-9350). Adam moves a scalar by ~lr per step under a
consistent-sign gradient, so |gate| ~0.05 after ~10^5 steps means the trajectory loss never CONSISTENTLY rewards opening
it (HYPOTHESIS: the sampled `map_hires_pool` BEV carries nothing the trajectory loss can use, which matches the map's
measured quality and the 0.014 % map / 0.016 % trajectory shares of the trunk update). (4) So refc's decoder works in
DD's Tab. 3 ID-2 regime (scene through un-addressed tokens only), which DD itself scores at 55.1 -- refcv8 scored 57.84.
That match is suggestive, not proof: X3 (knock the gate to 0) measures the contribution directly.

## 2. Process gaps (the discipline failures)

| # | failure | evidence | rule it broke |
|---|---|---|---|
| P1 | **The decisive experiment was trained and never read.** H-NT-DECIDE-1 (refc retrained on navtrain: DATA if navtest >= 84.5, SENSORS/BACKBONE if <= 75) was PI-approved 10-21, trained to completion 10-26 (nt-a1-s0, ~31 Thor-h), re-gated PASS 10-26 21:29, and its last register words are "still untested -- no NavSim read exists (needs a PI go)". No go was ever asked for again; refcv9's design started 10-27. Checkpoints still on Thor (`/home/nvidia/r8ns/nt/runs/nt-a1-s0/`, MEASURED ls 12-02). | register GOALS:17122; registry sec. 18; 5 locations probed by agent B | "Finish before you start"; "a report is not work" |
| P2 | **refcv9 attacked the 6th-ranked cause, not the 1st.** R8-WHYPOOR (10-21) ranked refcv8's causes by measured effect: (1) zero-shot one-camera PhysicalAI transfer, (2) decoder drift ~-12, (3) trajectory loss 0.016 % of the trunk update, (4) no safety terms in selection, (5) nav echo / braking coupling, (6) weak perception, (7) no strategic layer. refcv9 is a perception/map redesign (~300 Thor-h planned) driven by (6) and the PI's 10-25 ruling that the planner must use the map head. | GOALS R8-WHYPOOR; REFCV9_DESIGN sec. 0, 2.7 | Rule Zero 5: "prefer the lever with the largest measured effect" |
| P3 | **refcv9's success bars cannot show DiffusionDrive-level driving.** Every bold bar is a perception bar or a PhysicalAI T1 family bar against refcv8; none is a NAVSIM driving score. Even a full E3 PASS would not answer the PI's question. | REFCV9_DESIGN 5.2 | "Aim above the published SOTA" (op. standard 5) |
| P4 | **The comparison frame was our previous model, not the external SOTA.** refcv8 is compared to refcv7, refcv9 to refcv8 / K2 / K0; the only external reference (DD, REFe) enters through R8-WHYPOOR and was not carried into refcv9's gates. | register rows E2 / D1 | op. standard 5 |
| P5 | **A component priced at ~33 PDMS by DD's own ablation was built but never measured.** D-REFCV5-DD-ABLATION-RANKS-IT (09) named the waypoint-indexed spatial cross-attention as the component refcv5 omitted. It was built as `--bev-coupling` (refcv6+), but (a) behind a zero-init gate whose learned value was never read, (b) sampling the map branch's BEV, which refcv8's own reads score at sidewalk precision ~25 % / edge IoU ~0.001, and (c) with no on/off arm. | GOALS:9058; REFC_LINE_RECIPE 1b | "built, tested, unreachable" class: prove it RUNS, not that it exists |

## 3. The cheapest discriminating experiments, in order

| # | experiment | answers | cost | needs |
|---|---|---|---|---|
| X1 | Read the decoder gates out of refcv8, refcv9-D1 and nt-a1 checkpoints | does the grounded attention reach the planner at all (G5) | 0 GPU, minutes | done here (sec. 1a) |
| X2 | **Score nt-a1-s0 (A1) and theta_DEC (A0) on navtest under the frozen PREREG_NT_DECIDE**, both inference seeds | G1: DATA (>= 84.5) vs SENSORS/BACKBONE (<= 75) vs BOTH (D_M split) vs UNDERTRAINED | ~4-8 GPU-h ESTIMATED (refcv8's navtest roll took ~2 h on Thor CUDA + Thor CPU scorer per arm-seed) | PI go; a GPU slot (Thor after E3, ~12-04 15:00Z ESTIMATED; checkpoints already on Thor) |
| X3 | Inference-only knockout of `bev_wp` (gate forced to 0) on refcv8 and on refcv9-final, navtest + PhysicalAI T1 | G5: what the grounded attention contributes, the measurement DD's Tab. 3 has and we never made | ~2 GPU-h per checkpoint | rides with X2 |
| X4 | Port REFe's PDM-target scorer onto refc's own fan (the measured +3.79 lever), with NC / DAC terms | G3 | ~1 day build, small GPU | after X2 (only worth it if the trunk is kept) |
| X5 | Trunk-gradient share of the planning loss in E3 (P-GRAD probe on a checkpoint) and, if still ~0, an arm with a planning-share target (the K2DC dose controller, pointed at the trajectory loss) | G4 | probe: minutes; arm: a decayed branch | PI go for the arm |

**Decision rule, fixed now (before X2 is read), straight from PREREG_NT_DECIDE sec. 4:** DATA => train the
hierarchical model in-domain on navtrain (the REFe recipe's data) and keep the trunk; SENSORS/BACKBONE => adopt REFe's
multi-camera backbone under the hierarchy; BOTH => the D_M split decides; UNDERTRAINED => 4 epochs.
