# PERCEPTION_HISTORY — what was tried, what it measured, what reached the planner
Compiled 2026-12-05 (read-only, Sonnet). Sources: git mirror commit `2ced281d` (`MODEL_REGISTRY.md` = REG, `GOALS_AND_CLAIMS.md` = GAC row ids, `RETRACTION_LOG.md`, `REFCV10_PLAN.md`, `2026-12-02-refc-vs-diffusiondrive-gap/*`), plus one read-only Thor file (`/home/nvidia/r8ns/nt/runs/nt-a1x-cont-s0/metrics.jsonl`). Classes: M = MEASURED (ours), P = PUBLISHED, I = INHERITED (not re-verified here), E = ESTIMATED. Registry wins on conflicts. No design proposals below, only the record.

## 0. Headline of the record
1. **Not one perception improvement has ever been shown to move a driving metric.** Every lever below has a perception number; for almost none was a driving metric measured with/without it (marked "(b) NEVER").
2. **The only large driving gain in the line (+13.26 PDMS, A0→A1) came from in-domain data, with zero perception supervision on the BEV** (A1: map loss = 0 labelled windows) and no eval-grade perception read of A1 existing.
3. The planner **does** read the BEV (knockout −23.37 PDMS) and the agent tokens only weakly (≈5 % of the BEV effect), and **never reads the box3d slots**.

## 1. Inventory of levers (question 1)
(a) = perception before→after; (b) = driving metric with/without; (c) = judged and on what bar. Perception reads are T0 label level unless stated. One training seed per arm throughout (H-ESTIM-SEED-1: separated CI is necessary, not sufficient).

### 1.1 Object detection
| lever (flag) | arm | (a) perception | (b) driving metric | (c) verdict / bar | source |
|---|---|---|---|---|---|
| Agent head (`--agents head`, 300-query monocular 3D slots, soft presence scaling) | refcv5 rig (v7-tiny, 500 steps) | — | min headway **−0.50 m [−0.77, −0.24]** (separated worse); deranged-join control reproduces it, so cost = aux detection task, not the information (M, T1) | **FAILED bar** D-P1-AGENTCOND-1; later ON in refcv6–A1 argvs, decision not traced | GAC 11330 |
| same, refcv7 / refcv8 | refcv7 @50,400 | agent AP@2 m **0.131** (EVAL-DIAG), **0.2996** with NMS 3.0 m + gate 0.1809 | AGT_ZERO / AGT_SHUF in refcv8: S2 ADE **+0.0153 / +0.0092 m** (inference floor 0.0018) | USED but ≈5 % of BEV effect | GAC 16542, 17126 |
| A9 box head (box3d, 300 queries): focal presence (α .25, γ 2, prior .01), per-layer deep supervision, VIS-1 (positive vis ≥ .30 and ≥ 100 px, others IGNORE), `learned_ref` query select | refcv7 | G-BOX-OVERFIT early: MAIN AP@2 m 0.013 (FAIL, below image-zeroed control); `learned_ref` one-frame 0.839 (PASS). Final eval-grade AP@2 m **0.2491**, recall@0.5 gate 0.008, 119 confident boxes in 4,532 windows | **(b) NEVER** (box3d slots not read by planner: `refc_v3_train.py:6418-6420`, `refc.py:5211`) | bar BAR-B7-1/2 (mAP@2 m, F1); AP rose 0.199→0.248 from 30k→50.4k (schedule-limited) | GAC 16133, 16191, 16208, 16558, REG 16.13 |
| Post-hoc NMS + P=R gate (train-fitted) | refcv7 → refcv8 | box3d AP@2 m 0.2483→**0.3494**; boxes/object 2.12→1.07 (refcv7); refcv8 0.328→**0.447** | **(b) NEVER** (inference-only, outside planner) | shipped as `refcv8_det_{nms,presence_gates}_train.json` | GAC 16542, 17117 |
| refcv8 continuation (same box recipe) | refcv8 EMA-48,852 vs refcv7 | AP@0.5/1/2/4 m 0.065/.199/**.328**/.410 vs .030/.129/.249/.332, paired +0.079 [+0.071,+0.087]; objectness AUROC .890 (−0.017, worse); 2.14 boxes/object | NavSim PDMS refcv7 **70.20** vs refcv8 **57.84** (−12.36); loss traced to decoder drift (blend +12.97), not detection | perception up, driving down; not causally linked | GAC 17117; REG 16.4, 16.11 |
| E1 box levers: B2 perspective 3D aux (w .1); B3 quality presence + query DN + sqrt class weights | refcv9 E1 rig, 4,000 steps, DEV 70 ep | B2: AP@2 m all −0.0058 [−0.0113,−0.0011]; B3: boxes/object 2.08→1.56 but AP@2 m all **−0.0525** (floor 0.0008) | (b) not computable on rig | **DROP, DROP** (keep rule: separated better, > 2× floor, no veto) | GAC 17192, 17193 |
| refcv9 K2 bundle / K2DC02 / D1 / **E3 final** | refcv9 | AP@2 m K0 0.3195 → K2 0.3281 → K2DC02 +0.0070 → D1 0.3541 → **E3 0.3944** (BOX-1 bar 0.45 FAIL); 0–20 m 0.654 (PASS), boxes/object **2.09** (BOX-3 bar ≤ 1.25 FAIL) | E3 planner bars below (§2) | **E3 FAIL, 11 bars** | GAC 17198, 17211, 18035; `e3/e3read/.../E3_VERDICT.json` |
| NT A1 / A1X-C: agent + box3d on **OpenScene anns** (trunk trained too) | A1X-C EMA step 12,500, in-trainer eval (121 windows, not eval-grade) | agent ap2m **0.127**, box3d ap2m **0.2097** (ap1m .076, ap4m .330), conf_ratio box3d 0.009 / agent 0.0 (alarms, "not new": A1 log carries the same) | NavSim A1 **83.28** (see §4) | detection judged a by-product; no detection bar on A1 | Thor metrics.jsonl line 3 (M); REG §21 |

### 1.2 Maps / BEV
| lever | arm | (a) perception | (b) driving metric | (c) verdict | source |
|---|---|---|---|---|---|
| SAM3 map GT v3 (100 m × ±30 m) + 10 cm map head (`--map-hires on --w-map-hires 1.0`), BEV lift pooled to planner (`--bev-source map_hires_pool`, crop 60×16 m) | refcv7 @50,400 | drivable IoU 0–20 m **0.606** vs positional prior **0.500**; lane ~0 beyond 20 m; true trainer-val lane .062 / edge 0.0 | PERC2PLAN (refcv8): BEV_ZERO / BEV_SHUF S2 ADE **+0.206 / +0.208 m**, S6 +1.28 m; GT-map injection **no gain** (below) | head weak; P-GRAD map share of trunk update **0.014 %** (I) | GAC 17109, 17126, 17138 |
| same, continued | refcv8 | classes moved −0.001…+0.013 IoU; drivable .605/.613/.548/.517/.490 (0–100 m bands); lane/crosswalk precision .93/.75 but recall .38/.32 at 0.5 m tol (0–20 m), ABSENT beyond 20 m | see PERC2PLAN / P4 | "the map does not move" | GAC 17117, 17133 |
| **GT map injected into refcv8's BEV** (mIoU 0.85 vs own 0.22) | refcv8 EMA-48,852 | — | S6 ADE TRUE−OWN **+0.0096 [−0.0213, +0.0418]** (floor 0.017); WRONG (shuffled) map +0.0175, not separated | **INCONCLUSIVE-INERT**: the channel cannot carry map content into the plan | GAC 17138 |
| E1: banded map M1 (w 1.0), M2a (w .511), M3 own 128-ch encoder, T1 temporal warp, T1h (supervised history) | refcv9 E1 rig | M1 primary `nf_swedge_prec_lv_5_20` 0.4587; M2a −0.0164 (**DROP**: box guard −0.0067); M3N20 +0.0046 (**DROP**); T1 +0.0119 (**DROP**, ≤ 2× floor); T1h `nf_prec_0_10` 0.3917→**0.6869** (+0.295, KEEP but "not attributable"); seed floor 0.020–0.030 near-field | (b) not computable | mixed; map and box compete for the 64-ch shared lift | GAC 17186–17197 |
| Oracle pitch on BEV lift | refcv8 ckpt | no cell > +0.010 | — | **REFUTED**; depth-distribution lift left as "next lever" | GAC 17185 |
| E2: K2 bundle (w-map-hires 25) vs K0 | refcv9 E2 | map primary K2 0.4137 vs K0 **0.7505** (FAIL; K0's number inflated by default-cut decode; per-arm fit 0.40 vs 0.48, still FAIL) | K2 − K0 cross-track **+7.4 mm [3.7,11.1]**, LON accel +0.24 m/s² (separated worse); map term took 0.39–0.81 of trunk gradient vs band 0.05–0.15 | **E2 REFUTED**; PI accepted lateral cost; knockouts show regression "trained in" | GAC 17198, 17200 |
| K2DC (share controller) / K2DC02 (target .02) | refcv9 | map primary 0.4082 / 0.4066 (unchanged) | LON accel +0.0073 [+0.0007,+0.0135] (separated worse) | **REFUTED**; dose INCONCLUSIVE | GAC 17205 |
| **E3 final** (73,280 steps) | refcv9 EMA | MAP-2 sidewalk prec 0–5 m **0.669** (PASS ≥ .60), 5–10/10–20 m FAIL (≥ .90); MAP-3 lane tol-IoU .379 vs 1.5×refcv8 .399 FAIL; MAP-4 drivable IoU PASS (+0.30 at 0–5 m); **MAP-5 identity BROKEN** (own sidewalk flags on unobserved cells 49,428,782; must be 0) | MAP-1 planner sidewalk rate **0.1496** (bar ≤ 0.098) FAIL; FAM-1 FAIL; W1 false decels 0.188 vs 0.061 (s1) FAIL; **W5 FAIL: ade_m +0.058 [0.040,0.076] WORSE than ego-only floor**; W4 PASS (better than camera-blind) | **FAIL, 11 bars**; plan §4.2 branch F | GAC 18035 |
| Planner-side map wires: W-MAP-2 map channels into pooled BEV (`--r9-plan-map-channels`), W-BOX box tokens (`--r9-plan-box-tokens`, zero-init gate), drivable critic | refcv9 K2 | — | knockouts on K2: map-zero cross-track **+0.0000 m** (reached 2,035/2,397 windows), box-zero < 0.00005 m (gates ≤ 0.0147), critic-zero ±0.0003 m | wires did nothing measurable | GAC 17200 |
| Map GT off on navtrain: `--map-min-coverage 0.0` | A1 / A1X-C | map loss = 0 labelled windows by construction (K4) | see §4 | design choice (no NavSim map GT) | argv; REG §18 |
| NavSim map or BEV semantic labels (TransFuser-style) | — | **never built** (REFCV10 L3 / S0f builder is plan only) | — | — | REFCV10_PLAN §3 L3 |

### 1.3 REFe (reference, different repo line)
| item | result | source |
|---|---|---|
| P6 (frozen DINOv3 ViT-L + LoRA, 4 cams, **no perception head, no BEV, no map at inference**) | navtest **91.20 [90.41, 91.98]** (M, REG §14.3) | REG 14.3 |
| S1 drivable-area head | frozen features reach P1 IoU ~0.50 vs 0.80 bar, **not promoted** | works.md row "perception aux"; GAC D-REFE-P7-READ-1 |
| P7 (+ training-only drivable-area head, bundled with reserve + yaw input) | 91.07; vs P6 **−0.12 [−0.51, +0.28]** | REG 14.4 |
| online PDM-labelled scorer (map and future agents used at LABEL time via simulator) | +3.79 (PDM-target scorer), +0.57 joint fine-tune, +2.38 online-label retrain (I from GAC D-REFE-SFT-4, D-REFE-P2-R2) | REFCV10_PLAN §1.2 |

## 2. Transmission: what the planner consumes (question 2)
All lines at `2ced281d`, `stack/tanitad/refs/refc.py` unless stated.
| path | where | notes |
|---|---|---|
| Content cross-attention over trunk feature map, every decoder layer | `CrossAttnLayer.forward` 1612; kv from `feat_proj(trunk fmap)` ~3472 | trunk trained by agent 50.1 % / box3d 35.7 % / traj 0.016 % / map 0.014 % of update (refcv7, I via R8-WHYPOOR) |
| Agent tokens | slots from `agent_head(fmap)` 5161 → `agent_embed` 5162; token = geo MLP of (box, yaw, rates, **presence**, class softmax) **scaled by sigmoid(presence)** (`refc_agents.py` 346–362; soft default, gradient reaches presence head via planner loss); read by `agent_gate * MHA(q, agent_tokens)` 1618–1624 (zero-init gate) | not waypoint-addressed (`--wp-index` OFF in all four argvs; E-WP-INDEX-1 / E-REFCV6-B built, never run) |
| box3d slots | **not read** (`refc_v3_train.py:6418-6420`; `refc.py:5211`) except refcv9 W-BOX box tokens appended behind `box_gate` (5163–5169; `--r9-plan-box-tokens`) | knockout of W-BOX: < 0.00005 m |
| BEV features | `bev = perception_out["bev_feats"]` 4943 → `bev_wp(q, waypoints, bev)` **1626–1627**, zero-init gate (`refc_bev_coupling.py` 182, 255), sampled AT the candidate's own waypoints each denoise pass; BEV = pooled 10 cm map branch (`--bev-source map_hires_pool`) | needs the map branch or the model raises (5269–5279) |
| Map planes into BEV | `refcv6_perception_branch.py:357` `out + map_chan_proj(map_chan)` (`--r9-plan-map-channels`, refcv9 only) | K2 knockout +0.0000 m |
| BEV tokens to tactical decoder | `scene_hook` 5173–5200 | not the trajectory cross-attention |

**Knockouts and oracles (all T1 NavSim v1.1 open loop unless stated, one training seed):**
| intervention | arm | effect | source |
|---|---|---|---|
| `bev_wp` gates zeroed (X3) | **A1** | **−23.37** PDMS (83.28→59.91; DAC 93.03→71.44, EP 78.65→56.93 at s0), separated both seeds | `X3_VERDICT.json` (M, re-verified) |
| same | refcv8 | −14.02 (57.84→43.82) | same |
| gate scale k ∈ {.5, 2, 4} | A1 (sample) | PDMS 86.74 / 88.20 / 72.50 vs k=1 89.67; every k ≠ 1 worse | `GATEK_VERDICT.json` (M) |
| BEV zero / shuffle, agent zero / shuffle | refcv8, PhysicalAI T1 S2 ADE | BEV **+0.206 / +0.208 m**; agents **+0.015 / +0.009 m** | GAC 17126 (M) |
| ORACLE GT map (mIoU 0.85) into BEV | refcv8, PhysicalAI T1 | **+0.0096 m, no gain**; wrong map no harm | GAC 17138 (M) |
| map / box / critic zero | refcv9 K2 | +0.0000 / < .00005 / ±0.0003 m | GAC 17200 (M) |
| ORACLE agents (`--agents oracle`) into planner | — | **never measured** (builds, `agent_join` required; no scored arm) | GAC 3795, 3809 |
| tactical oracle | refcv8 | S6 ADE +0.043 / +0.092 m, not separated | GAC R8-ORACLE (cited REFCV10_PLAN) |
| camera-blind (W4) vs ego-only floor (W5) | refcv9 E3, PhysicalAI T1 | better than camera-blind; **worse than ego-only floor on ade_m** | GAC 18035 (M) |

⚠ **Two conflicting readings, both M:** PERC2PLAN says shuffled BEV is as bad as zero BEV, "the planner reads SCENE CONTENT" (refcv8). P4-GTMAP says injecting a near-perfect map does not help and a wrong map does not hurt (INCONCLUSIVE-INERT). They are compatible only if the BEV carries a **learned unlabelled feature** the planner reads, not a map; X3 on A1 (map loss zero) agrees. Reach: gate weight-scale proxy "nearly shut" (GAP_ANALYSIS) was superseded by X3.

## 3. Labels per head and regime (question 3)
| head | PhysicalAI (refcv7/8/9) | NAVSIM navtrain (A1, A1X-C) | off-switch |
|---|---|---|---|
| agent head + box3d | `obstacle.offline` 3D cuboids joined (`b1_train_plus_eval_agents.jsonl.xz`, `join3d`), VIS-1 sidecar from z-buffer; D-SAM3-BOX-Z: boxes z≈1 m under LiDAR ground; 11.7 % of boxes at 30–100 m base height off ground by > 1.5 m | **OpenScene `anns`**: vehicle→automobile, pedestrian→person, bicycle→rider, rest ignored; **truck/bus/trailer get no positives**; vis1 rebuilt for the 120° L0/F0/R0 stitch | `--w-agent 1.0`, `--w-box3d 1.0` (all arms); `--agents off` default |
| 10 cm map head | **SAM3 pseudo-GT** (`tanitad.sam3_map_gt/3`, 4,506 PASS), lifted on LiDAR ground; quality measured **without** true map: SAM3 lane/paint on 4 nuPlan frames P 0.47 / R 0.60; day clip 3× fewer tall obstacles on drivable than v2, night clip FAILS the bar; with the live SAM3 map the DAC rule zeroes the recorded human on **44.6 %** (328/736) of held-out windows (cause not separated) | **none**: `--map-min-coverage 0.0` ⇒ loss `logits.sum()*0`, `map_hires_n_labelled` **0.0 of 16** on every train row of A1X-C (M, Thor), 21 params zero-grad (admitted by the launch gate) | `--w-map-hires` (1.0 refcv7/8/A1; 25 with controller in refcv9); `--map-min-coverage 0.0` |
| old coarse map head | — | — | **`--w-map 0` in every arm, refcv7 through A1X-C.** This is not the A1-specific off-switch the brief assumed. |
| tactical / route (context) | v7 label release: geometry + Alpamayo CoT; v9 nav | v7 geometry + `driving_command` | — |

Label-quality measurements found: SAM3 map as above (M, 4-frame calibration, low n); box z-defect above; label clock "CONVENTION, no physical lag" (H-R9-LABELCLOCK). **No label-quality measurement exists for the OpenScene-derived navtrain agent labels** (searched REG, GAC, DESIGN_AND_COSTING). Over-fit check: refcv8 box head train−held-out AP@2 m +0.0134 [−0.0244, +0.0500], "no detectable over-fit".

## 4. Current numbers (question 4)
| arm | perception | driving | class |
|---|---|---|---|
| A1X-C EMA step 12,500 (in-trainer eval, 121 windows, **not eval-grade**) | agent ap2m **0.127**, box3d ap2m **0.210** (ap1m .076, ap4m .330); box3d conf_ratio .009 | eval traj .694 (EMA); step 12,701 trunk telemetry: gn_aux **83.7** vs gn_traj **0.76** (ratio 110, one batch; `cd_*` field meanings UNVERIFIED) | M, Thor file |
| A1 EMA-12,478 | **no eval-grade perception read exists** (A10 watch alarms only) | navtest **83.28** (A0 70.15; A1−A0 +13.26 [12.16,14.40]); NC 96.95 DAC 93.03 TTC 91.55 EP 78.65; verdict UNDERTRAINED | M, REG §18 |
| refcv8 EMA-48,852 (PhysicalAI eval139) | box AP@2 m .328 (.447 NMS); drivable IoU 0–20 m .605 | navtest 57.84; WiSE blend 72.78/72.90 | M |
| refcv7 @50,400 | box AP@2 m .249; drivable .606 | navtest 70.20 | M |
| refcv9 E3 (hold) | AP@2 m .394; MAP-2 0–5 m .669 | NavSim **never scored**; PhysicalAI planner bars FAIL | M |
| Reference | DD v1 88.1 (P), DDv2 91.2 (P), REFe P6 91.20 (M), LTF camera-only 83.8 (P/I) | | |
Same-set comparison of A1 perception with refcv7/8/9 is **not possible**: different eval sets (NavSim in-trainer sample vs PhysicalAI eval139), different class vocabularies (truck/bus no positives on navtrain). Note the single A1 eval row also reports `eval_map_hires_n_labelled` 15.9 and loss 1.10 while train rows read 0 labelled: the eval path's map source is UNVERIFIED.

## 5. Reference designs (question 5)
| | DiffusionDrive v1 / TransFuser | REFe P6 |
|---|---|---|
| sensors | 3 front cams 1024×256 + LiDAR BEV raster (P, DD1 §4.1, Supp. A; banked 2411.15139) | 4 cams 512×960, frozen DINOv3 ViT-L, LoRA r32 on Q/V, 16 register tokens/cam; no LiDAR/map/BEV at inference (M/I, REG 14.3) |
| perception supervision | TransFuser aux: **3D detection (30 queries) + BEV semantic segmentation**; loss weights not found; **no perception-aux ablation reported in DD1** (searched Tabs 1–9, Supp.) (P, banked) | **none**; S1 drivable head not promoted; P7 head −0.12 (M) |
| scene access by planner | waypoint-indexed spatial cross-attention into the supervised BEV: ablation 55.1 → **87.1 (+32.0)** vs ego-query-only; agent/map cross-attn only 85.1; both 87.4 (P, Tab. 3; ranking only, camera+LiDAR) | 64 proposals cross-attend scene tokens; scorer trained on NAVSIM PDM simulator outputs of its OWN proposals, online (map + future agents used at label time) |
| DDv2 | v1 backbone/BEV/agent heads **frozen** during RL, no new perception loss; PDM reward + selector (+3.1) (P, banked 2512.07745) | — |
Banked in `TanitAD Research Lab/Library/`: 2411.15139, 2512.07745, 2406.15349 (NAVSIM), 2205.15997 (TransFuser), 2609.06055 (DriveZero), 2601.05083 (DrivoR). DriveZero numbers (94.55) INHERITED, PDF not re-read by the gap agents.

## 6. Document disagreements and gaps
- Brief says A1 "runs `--w-map 0`": true, but so does refcv7/8/9; the A1 switch is `--map-min-coverage 0.0` + `--w-map-hires` loss reading zero labels.
- REFCV10_PLAN says E3 "verdict PENDING"; GAC D-E3-VERDICT-1 (2026-12-05) records **FAIL, 11 bars**.
- REG §15.2 "trainer-val" box/lane numbers are EVAL-DIAG (corrected in REG §16.13).
- A1 argv sha: REG e153b9c1 vs repo file header 3cc764d7, not reconciled (INHERITED from gap agent).
- X3 DAC 93.03→71.44 (plan, s0) vs 93.0→71.2 (REG, two-seed mean): same result, different scope.
- **NOT FOUND:** any eval-grade A1/A1X-C perception read; any (b) for A9/focal/VIS-1/deep-supervision individually; any GT-agent oracle into the planner; learned `bev_wp`/`agent_gate` values for refcv9; refcv6 pre-A9 box AP baseline; OpenScene label-quality audit; trainer-side `grad-share` for A1 (argv records it, no reading found).
