# REFC_LINE_RECIPE (agent B) -- what the refc line is and what it scored
Sources: GOALS = `GOALS_tip_9eea618b.md` (line numbers), REG = `MODEL_REGISTRY_tip_9eea618b.md` (line numbers), REPO = git mirror tip `agent/arch-inf-20260803`. Evidence classes: M = MEASURED (ours), P = PUBLISHED, I = INHERITED, E = ESTIMATED.
Written 2026-12-02. Read-only; nothing run on any GPU/remote.

## 1. H-NT-DECIDE-1 status  (HIGHEST PRIORITY)

**VERDICT: nt-a1-s0 trained to completion and was NEVER scored. No navtest, no navtrain-held-out PDMS exists for A1 or for A0 (theta_DEC navtest) under this prereg. The hypothesis is UNTESTED. The one remaining step (the navtest read of the chosen snapshot + A0) was never launched because it needs a separate PI go that is not recorded anywhere.**

Probes (>= 3 locations, all agree):
| # | location | probe | finding |
|---|---|---|---|
| 1 | register export | grep "NT-DECIDE\|nt-a1\|nt_a1\|ntdecide" | rows GOALS:17110, 17113, 17115, 17117, 17120, 17121, 17122 (+ 17118/17119 L7 rows that "yield to NT-DECIDE"). Last NT row is 17122; NO row after it mentions NT, A1 or a navtest read (awk line>17122 on the grep: only L7/R9 rows that match other words) |
| 2 | model registry export | grep nt-a1 / NT-DECIDE | REG:6092-6127 sec. 18 "nt-a1-s0": status "COMPLETE, ZERO-GRADIENT GATE PASS on re-gate"; REG:6115 "Not yet: No result"; REG status row: "No eval read yet (any NavSim read needs a separate PI go)" |
| 3 | repo tree | ls-tree grep nt-decide / nt-a1 | `TanitAD Research Lab/Architecture & Inference/Research/2026-10-21-nt-decide/` holds only PREREG, AMENDMENT1, ACK, DECISION_BRIEF, DESIGN_AND_COSTING, FEASIBILITY_AUDIT, PI_COST_APPROVAL, PNG_PROBE, build/, code/. NO RESULT*.md, no navtest CSV. `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-nt-a1-zerograd/` holds only gate records (README, zerograd_gate.json, regate/...). No `*nt*` navtest dir under FlyWheels/*/incoming/2026-10..11 (checked `2026-1[01]-` grep) |
| 4 | dagland LOOP_STATE | grep -l in LOOP_STATE*.md / HANDOFF* | only `E:/Projects/TanitAD-artifacts/dagland/LOOP_STATE_REFCV9_2026-11-02.md` lines 6585 (historical argv files `nt-a1*.argv.json` only referenced) and 7978 (MM's own 2026-12-02 note: "NO result row ... nor a result file") |
| 5 | `C:/Users/Admin/refcv8_pf/` | ls + grep -l | dirs `nt_decide/`, `nt_build/`, `nt_zg/` : copies of prereg, build kit, re-gate scripts. No score/result file (listing: AMENDMENT_ACK, DECISION_BRIEF, DESIGN, FEASIBILITY, PNG_PROBE, PREREG*, src_fb47a58/; nt_zg/regate/*.sh) |
(Recursive grep of dagland + refcv8_pf timed out at 120 s and was stopped; targeted greps used instead. Thor / pod / box 2 NOT probed (forbidden): a navtest CSV could exist only there; the register would have a row for it -- none.)

### What exists (committed lines, all written BEFORE any A1 step; GOALS:17110, REPO PREREG_NT_DECIDE.md sec. 4)
| item | content | source |
|---|---|---|
| hypothesis | "refc's 16-point navtest gap to REFe is mostly a DATA gap"; test = fine-tune theta_DEC on navtrain, refc architecture unchanged, front 120 deg camera only | PREREG sec.1 |
| arms | A0 = theta_DEC `ckpt_wiseft_mod2_DEC.pt` md5 `dad4cb5b...` no training (NO navtest read of theta_DEC exists either; navtrain-sample PDMS 76.36/75.68, REG:5981); A1 = theta_DEC + navtrain FT, 12,478 steps batch 16 (2 epochs of 99,824 tokens / 1,154 logs), seed 0; A1r = seed 1 mandatory if within +-1.0 of a line | PREREG sec.2 |
| verdict lines | DATA: P >= L_D and A1-A0 interval > 0 at log_name AND nuplan_drive. SENSORS/BACKBONE: P <= 75.0 and plateau. BOTH: 75.0 < P < L_D and plateau; split D_M = (P-P_A0)/(84.46-P_A0): >=0.8 keep trunk + port scorer; <0.5 adopt REFe backbone/multicam; 0.5-0.8 run A2/E-FOV. UNDERTRAINED: P < L_D and plateau fails (next lever 4 epochs) | PREREG sec.4.1-4.2 |
| L_D | PI chose **84.5** in chat 2026-10-21 ~20:40 (method-matched = REFe w/o scorer 84.46); ACK file `AMENDMENT_ACK_NT.txt` blob 38175992 | GOALS:17113, 17117 |
| plateau | EMA(12,478) - EMA(6,239) <= max(2*F_inf, 1.0) on the navtrain sample | PREREG sec.5 |
| selection | EMA snapshots 1,560/3,120/6,239/9,359/12,478 read after training on registered navtrain sample (2,089 tok / 30 logs); ONE navtest read of chosen A1 + one of A0, only after PI go and all controls K0-K8 | PREREG sec.5 |
| priors | PUBLISHED LTF 83.8 (camera-only front-wide, navtrain); MEASURED REFe w/o scorer 84.46 => ESTIMATED "most likely BOTH near 84" | GOALS:17110 |
| cost | ~38-42 exclusive Thor GPU-h E; measured 8.8937 s/step (1.39x refcv6), PI approved <= 9.8 s/step 2026-10-25 | GOALS:17110; REG sec.18 Cost row |
| Amendment 1 | lead-vehicle pass on navtrain labels (longitudinal IGNORE 74.15 % -> 1.00 %); B1 guard dropped; L_D unchanged | GOALS:17120 |
| run record | launched 2026-10-25 11:02 Berlin on Thor, gate PASS_009d1cbad678 (profile refcv8-nt); finished step 12,478 2026-10-26 18:50 Berlin; ckpt `/home/nvidia/r8ns/nt/runs/nt-a1-s0/ckpt.pt` (+ snapshots ckpt_0/ckpt_ema_0..); argv_sha256 e153b9c1... (NB repo file stack/ops/runs.d/nt-a1-s0.argv.json header reads argv_sha256 3cc764d7..., b1_guard=drop; the two hashes differ, not reconciled here) | REG sec.18 (rows "run", "Recipe", "Location", "Gate") |
| post-run gate | zero-gradient gate FAIL 21/822 params untrained (3 r8_rc_* + 18 map-hires), cause = supervisor ZEROGRAD_ALLOW never filled from launch-gate list (instrument gap, not a training defect); re-gated PASS on PI go D-NT-A1-ZGFAIL 2026-10-26 21:29 | GOALS:17121, 17122; REG sec.18 |

### Why it stopped (what the sources actually say)
* Last words in the record: "NT A1 is COMPLETE; H-NT-DECIDE-1 is still untested -- no NavSim read exists (needs a PI go)" (GOALS:17122, 2026-10-26 21:29) and REG sec.18 "any NavSim read needs a separate PI go".
* The prereg itself requires "after the PI's go" for the navtest read (PREREG sec.5). No PI-go row or `PI go log` entry for it was found in the register after 17122. Next register rows (GOALS:17136+) are refcv9 / PROBEGATE / MAPSEL rows dated 2026-10-26 onward and refcv9 design started 2026-10-27: work moved to refcv9; the navtest read was simply never fired. (INFERRED from absence + ordering; no row states "deprioritised".)
* Consequence: the scored comparison that would separate DATA from SENSORS/BACKBONE does not exist; the A1 checkpoint and the 99,824-token bank (~103 GB, REG/GOALS:17115) are on Thor only (not re-verified).

## 1b. WHAT THE PLANNER DECODER CAN SEE OF THE SCENE  (coordinator addition)

Code at tip `agent/arch-inf-20260803`: `stack/tanitad/refs/refc.py`, `stack/tanitad/models/refc_bev_coupling.py`, `stack/tanitad/refs/refc_wp_index.py`, trainer `stack/scripts/refc_v3_train.py` (copies read in `tmp_b/`). Flags verified by parsing each model's argv file at the tip (`stack/ops/runs.d/{refcv7-r101-s0,refcv8-r101-s0,r9e3_K2DC02,nt-a1-s0}.argv.json`; MEASURED from source).

### Per decoder layer (`CrossAttnLayer.forward`, refc.py:1604-1631; called from `_decode`, refc.py:2841/2885/2897 with `bev` and `x_est` = the current waypoints)
1. `q += MHA(norm(q), kv, kv)`: content cross-attention to the trunk feature map, NO positional address from the waypoints (refc.py:1564, 1612).
2. `q += agent_gate * MHA(q, agent_tokens)`: only if the layer was built `cross_agent` (`--agents head`); `agent_gate` zero-init (refc.py:1577-1586, 1613-1618).
3. `q = bev_wp(q, waypoints, bev)`: BEV sampled AT the candidate's own waypoints, only if `--bev-coupling` (refc.py:1596, 1626-1627; sampler `refc_bev_coupling.py`, gate zero-init :182, output `queries + gate*out` :255; per-layer attach refc.py:2693-2730, n_points = n_steps).
4. `q += MLP(FiLM(norm(q), cond))`: cond = condition vector (ego history, nav, ctx/tactical grafts) (refc.py:1566, 1631).

### The three requested rows
| row | refcv7 (50,400) | refcv8 (EMA-48,852) | refcv9 E3 K2DC02 | nt-a1-s0 | enabling flag; trainer default |
|---|---|---|---|---|---|
| (i) trajectory-coordinate-indexed spatial cross-attention into BEV/PV at the waypoints (DD GridSampleCrossBEVAttention) | **YES, built, zero-init gated, wired.** `--bev-coupling` in argv; BEV = `--bev-source map_hires_pool` (10 cm map branch 0.25 m encoder, planner crop 60x16 m, 2x2 avg-pooled to 0.5 m; trainer help :13505) | YES (same flags; warm start of refcv7) | YES; BEV also carries map channels (`--r9-plan-map-channels`; `refcv6_perception_branch.py:357` adds `map_chan_proj` into the pooled BEV) | YES (refcv8 argv, data paths swapped) | `--bev-coupling` store_true, **default OFF** (trainer:14128). `--bev-coupling-learned-offsets` default OFF = DD-faithful (samples AT waypoints, softmax over waypoints; refc_bev_coupling.py:1-60). Needs the map-branch BEV or the model raises (refc.py:5269-5279) |
| (ii) cross-attention to agent and/or map QUERIES/tokens | agent tokens YES: `--agents head` (learned 300-query monocular 3D agent head, refc.py:5138-5150), not waypoint-addressed (wp-index off => `index=None`). Map queries NO. box3d slots NOT read by the planner (refc_v3_train.py:6418-6420, refc.py:5211; why-poor sec.2) | same | agent tokens YES, plus **box tokens appended** (`--r9-plan-box-tokens`, `box_tok_r9`, behind zero-init `box_gate`, refc.py:1613-1615, 5138-5148); map only via BEV channels | same as refcv8 | `--agents` choices off/head/oracle **default "off"** (trainer:12870); `--r9-plan-map-channels` / `--r9-plan-box-tokens` store_true **default OFF** (trainer:13767/13771). All four argvs set `--agents head` |
| (iii) other scene tokens, how | content MHA over `kv = feat_proj(trunk fmap.flatten)` in EVERY layer (refc.py:3472, 1612), trunk resnet101.a1_in1k at 416x1024; token count not read from source (ESTIMATED 26x64 = 1664 if stride 16; refcv5 was 8x20 = 160 at stride 32, 256x640, GOALS:218); FiLM(cond) in the MLP; the 30x16 BEV tokens go to the TACTICAL/behaviour decoder via `scene_hook` (refc.py:5173-5200), not the trajectory cross-attention | same | same + map channels + box tokens | same as refcv8 | n/a |
| WP-B waypoint-INDEXED ATTENTION BIAS into agent tokens (`attach_wp_index` refc.py:2654; `refc_wp_index.py`) | **NO** (no `--wp-index` token in argv) | NO | NO | NO | `--wp-index` off/on, **default "off"** (trainer:13118) |

Reading (ESTIMATED from code, not measured): the decoder does NOT lack waypoint-indexed spatial attention by construction. Coupling (1) is present and gradient-reachable in refcv6/7/8/9/nt-a1 (refcv7 graph audit lists only control_head, offset_head, scorer.goal_point as unreachable, REG:5589). NOT known: (a) the learned value of the zero-init `bev_wp.gate` / `agent_gate` (no number in registry, register, why-poor, r9design; searched `bev_wp|bev-coupling|coupling (1)`); (b) any coupling on/off ablation (none found). The conformance row R8-DD-CONFORM-1 (GOALS:17107) and why-poor sec.6 list cross-attention as "camera-lifted SAM3 BEV, agent head, ego FiLM; one camera: PARTIAL" and do not name coupling (1). Caveat for the DD Table 3 comparison: the BEV that coupling (1) reads is lifted from ONE front camera and is weak (refcv7 lane IoU .195 near, ~0 beyond 20 m; box AP@2m .249; map term = 0.014 % of the trunk update, why-poor sec.2). Cheapest probe: read `bev_wp.gate`, `agent_gate`, `box_gate` from ckpt_50400 / EMA-48,852 (zero training).

### Status of the register items
| item | status | source |
|---|---|---|
| D-V5A-ATT2OF3 | DECIDED design statement (2026-09): v5a recovers 2 of DD's 3 grounded attentions = (i) waypoint-indexed spatial (PV, H-DDA-1) + (ii) agent cross-attention from a monocular 3D detector; (iii) ego-query deliberately REFUSED. A plan, not a result; no scored model named v5a found | GOALS:6507 |
| E-WP-INDEX-1 | PRE-REGISTERED; code and tests delivered; **0 GPU, NO ARM RUN**; blocked (index refuses `--agents off`). Never in a scored model; `--wp-index` OFF in all four argvs | GOALS:218, 11417 |
| E-REFCV6-B (waypoint-indexed attention into sparse agent tokens, +2,208 params) | "HYPOTHESIS. Implemented, tested, mutation-proofed, never run". refcv6/7/8/9 carry no `--wp-index` | GOALS:11417 |
| Coupling (1) = DD GridSampleCrossBEVAttention (`--bev-coupling`) | Was "built and never called" (hook fired 0 times) until the 2026-09-23 refcv6 review fixes ("0 to 6 fires"). refcv6 config lists `bev_coupling`. **YES, in trained AND scored models: refcv6 (NavSim 5k/30k), refcv7 (70.20), refcv8 (57.84), WiSE blend (72.78/72.90).** Never isolated | GOALS:15538, 15622; argv files |
| D-P1-AGENTCOND-1 (`--agents head`, refcv5, v7-tiny rig, 500 steps) | FAILED its bar at 2 seeds: min headway -0.50 m (s0) / -0.45 m (s1) separated worse; deranged-join control reproduces it (cost = aux detection task, not the information). Out of refcv5-cap. `--agents head` is later ON in refcv6-9 argvs (decision not traced here) | GOALS:11330-11332 |
| DD-style "ego-query only" refc arm | NOT FOUND | searched GOALS/REG |

## 2. Recipe table
Sources: REG = registry export (line), GOALS = register export (line), argv = file at tip. M = MEASURED, E = ESTIMATED, P = PUBLISHED.

| row | refcv7 (50,400) | refcv8 (EMA-48,852) | refcv9 E3 K2DC02 | nt-a1-s0 |
|---|---|---|---|---|
| status | FINISHED 2026-10-03 20:38 (REG:5592) | FINISHED 2026-10-20 ~18:20 (REG:5873) | TRAINING: D1 early branch CONTINUE 2026-11-29, E3 resumed 30,000 -> 73,280 (GOALS:17208); no final score at this tip | trained to completion 2026-10-26, never scored (sec.1) |
| sensors | 1 camera: front-wide 120 deg, 416x1024 (`--image-hw 416 1024`; why-poor sec.6 "1 camera, 416x1024, R101"); no LiDAR | same | same | NavSim front 120 deg L0/F0/R0 stitch (GOALS:17110); no LiDAR |
| ego-status inputs | `--ego-history` (past poses only); nav `--nav-from-v7`; max-speed input UNKNOWN on the LEGAL read (REG:5722) | + per-frame nav command and turn distance (v9 labels), set-speed as road-type label (`--r8-speed-input label`), NO route checkpoint (`--r8-no-rc`) (REG:5821) | as refcv8 (+ `--r8-speed-unknown-p 0.45`) | as refcv8; navtrain driving command |
| trunk | resnet101.a1_in1k (timm, shared, concat1x1) | same | same | same |
| total params | 100,468,987 (M, REG:5598) | 100,598,182 (M, REG:5826) | not found (searched REG, GOALS, REFCV9_DESIGN) | not found (822 registered param tensors, GOALS:17121) |
| hierarchy | `--arm hier --no-strategic`: strategic OFF. Operative diffusion decoder; tactical decoder (`--tac-decoder-v6`, `--w-tac-v6 1.0`) emits lat/lon class posteriors used as graft/selection priors (`--graft-tac8-prior`, `--graft-behaviour-sel`), not a goal point | + tactical conditioning of generation and selection; 32 allocated candidates (`--r8-n-alloc 32`) | as refcv8 + map channels and box tokens into the planner, drivable critic; `--no-strategic` still in argv | as refcv8; map OFF (`--map-min-coverage 0.0`), `--r8-no-rc` |
| corpus | PhysicalAI-AV 4,369 clips, non-parity (REG:5598) | PhysicalAI 4,572 clips, 781,635 windows (REG:5824) | same 4,572-clip view (argv `--v2-cache`) | NAVSIM navtrain 99,824 tokens / 1,154 logs, 2 epochs (GOALS:17110/17115); init theta_DEC |
| steps / batch / LR | 50,400 / 16 / 1e-4, warmup 2,000, `--opt dd`, ~9.9 s/step (REG:5600-5603) | 48,852 (one pass) / 16 / 1e-4 (trunk x0.5), rewarm 1,000, EMA 0.9998, ~8.9 s/step, warm start refcv7-50,400 (REG:5821-5826) | 73,280 (~1.5 window-epochs E), WSD (decay 12,458), warmup 1,000, init EMA-48,852; ~10.1 s/step E, ~214 Thor-h E (r9design sec.0) | 12,478 / 16 / 1e-4, init theta_DEC, 8.89 s/step (REG:6113) |
| planner | 117 speed-conditioned anchors (`--n-anchors 117`); truncated DDIM (t<50/1000, from t=8, 2 steps), per-layer loss, AdaLN, focal; noise in (a_lon, a_lat) control space; residual on `ha0_ext_pose` | + 32 allocated = 149 anchors (GOALS:17107) | same 149 | same |
| decoder sees scene | sec. 1b | same | + map channels + box tokens | same as refcv8 |
| aux heads / losses | agent `--w-agent 1.0`; box3d `--w-box3d 1.0` (300 queries); map-hires 10 cm `--w-map-hires 1.0`; tactical `--w-tac-v6 1.0`. P-GRAD trunk update share: agent 50.1 %, box3d 35.7 %, trajectory 0.016 %, map 0.014 % (M, why-poor sec.2) | + `--w-r8-alloc-l1 1.0 --w-r8-sat 0.1 --w-r8-subscore 0.5 --w-r8-v9-cons 0.05`, listwise 0 (REG:5821) | + banded map head (`--r9-map-banded`), `--w-map-hires 25` with share controller target 0.02, drivable critic `--w-r8-drivable 0.06472` | as refcv8; agent/box3d on OpenScene boxes, map OFF |
| selection at inference | priors + grafts + clamps; 4 log-imitation critics, NO safety terms; drivable critic OFF (why-poor sec.6) | same | + `--r8-critic-drivable` ON | same as refcv8 |
| eval protocol | NavSim v1.1 open-loop PDMS (T1-family, non-reactive), zero-shot, Thor, 12,146 tokens / 136 logs, paired log-cluster bootstrap B 2000 | same (R8_LEGAL arm) | PhysicalAI eval139 T1 open loop (DEV 70 ep) + label-level T0 reads; no NavSim read | none run |
| **navtest PDMS x100** | **70.2048** [68.55, 71.82] LEGAL inputs (REG:5726): NC 89.81, DAC 87.37, EP 68.27, TTC 79.13, C 99.94, DDC 94.71; privileged-input arm 69.99 (REG:5703). navhard EPDMS 0.1987 < STOP 0.2985 | **57.84** [55.79, 59.86] (s1 57.92): NC 85.31, DAC 76.84, TTC 77.15, EP 52.07, C 99.52; N1 FAIL (-3.98 vs STOP 61.82), N4 FAIL (-12.36 vs refcv7) (REG:5904-5910). WiSE theta_0.5 **72.78 / 72.90**: NC 92.30, DAC 88.28, TTC 84.00, EP 67.85, C 99.99 (REG:5946-5950). PRIOR 58.66 | none | none |
| PhysicalAI headline | fan oracle ADE 0.1143 vs selected 0.2772 m (T0 diag, REG:5700) | S2 ADE own pick 0.2956/0.2985 vs kinematic prior 0.2886 (GOALS:17107); S6 ADE 2.78 m (GOALS:17125) | D1 vs K2 rows (GOALS:17208) | n/a |
Reference: STOP 61.82 (M), CV 20.65, REFe 88.82/89.15 (M, REG sec.14), DD v1 88.1 and DDv2 91.2 (P).

## 3. Attribution experiments already run on the refc gap
| experiment | question | result / delta | source |
|---|---|---|---|
| decoder drift (R8-WISEFT-MOD / MOD2 / DECLAM) | where does refcv8's NavSim loss live | LOCUS PLAN, SUB-LOCUS DEC: decoder-only lambda 0.5 blend theta_DEC 76.36/75.68 vs EMA 63.39/63.02 = **+12.97** (navtrain sample); decoder moved only 3.7 % rel L2; tactical-stack blend worse (-3.58/-4.57) | REG:5973-5990; GOALS:17099 |
| A-R8-NS1 | refcv8 on navtest | 57.84; vs refcv7 70.20 = **-12.36** [-13.90, -10.87] | REG:5904-5910 |
| R8-WISEFT stage 2 | does the blend transfer to navtest | theta_0.5 72.78/72.90: **+14.93** [+13.60, +16.47] vs EMA, +2.57 vs refcv7, +10.96 vs STOP | REG:5946-5950; GOALS:17093 |
| R8-GATE-NAVTEST, R8-WISEFT-GATE | does falling back to the kinematic prior help | G_ARC navtest 65.52 (+6.86 vs PRIOR); on theta_0.5 navtrain 80.77 (+4.43) but WORSE on PhysicalAI lateral/tactical, so NavSim-only | REG:5910, 5944, 5957; GOALS:17074-17076, 17088 |
| R8-DD-CONFORM-1 | is the planner DD-faithful | v1 mechanism MATCH; deviations control-space noise, 149 anchors, residual prior, 1 camera, PhysicalAI; v2 selector and RL ABSENT; 2 s own pick 0.2956 vs kinematic prior 0.2886; "mechanism is not the gap" | GOALS:17107; why-poor sec.6 |
| R8-ORACLE | headroom in the tactical layer | NO-HEADROOM: perfect T0 tactical layer S6 ADE +0.0427 [-0.109, +0.197] / +0.0916 [-0.051, +0.246] m, not separated; exact constraints ~0.02 m | GOALS:17125 |
| R8-WHYPOOR ranking | all causes | (1) 1-camera zero-shot (data/sensors/backbone inseparable), (2) decoder drift ~-12, (3) trajectory loss 0.016 % of trunk update, (4) no safety terms in selection (4.15 of REFe's 6.30-pt gap in NC/DAC-zeroed tokens), (5) nav echo / braking over-coupled, (6) weak perception, (7) no strategic layer | GOALS:17102 |
| R8-PERC2PLAN | does the planner use perception | map/BEV channel load-bearing; agent channel weak | GOALS:17123 |
| R8-PICKER, H-L7-1 | selection on the fan, learned scorer | picker: ~3 % S2, none adoptable; L7 pilots pick ~1 m worse than refcv8's own pick, WITHHELD | GOALS:17125 text; 17127, 17129 |
| MAPSEL-1, MAPEDGE-Q2, MAPSOFT-1, PROBEGATE-1 | can refcv8's own map/probes fix planning | all FAIL; refcv8 plans on sidewalk in 17.9 % of windows (human 1.25 %; TRUE map hard filter 1.7 %); own-map cost fitted to weight 0 in 5/5 folds | GOALS:17136-17141; r9design sec.1 |
| H-NT-DECIDE-1 | data vs sensors/backbone | **UNTESTED, no score** (sec.1) | GOALS:17122 |
| D-REFCV5-PLAN-1 | DD gap table | 43 components: 19 IMPLEMENT / 9 ADAPT / 9 KEEP OURS / 5 SKIP, carried by 10 one-lever arms; PLAN-13: refcv5 bundles only levers whose rig arm passed | GOALS:6557, 6581 |
| which IMPLEMENT items reached a shipped model | refcv5-v2: sampler rung (WP-4) + truncated schedule / per-layer loss / AdaLN / focal; `--agents off` (REG:3481: agent coupling ABSENT, NOT TESTED); P1 agent conditioning FAILED (D-P1-AGENTCOND-1) and was dropped; refcv5-v2 FAILED BAR-REFCV5V2-1 (os - ha0_ext +0.0205 m separated the wrong way) and is worse than refcv4b by +0.0114 m; `tac_goal_tok_head` never trained (grad exactly 0 for 40,284 steps, CLAUDE.md); refcv6: 2 of 3 selection mechanisms unbuilt, equalisation dropped (REG:5588); refcv7+: coupling (1) and agents head in argv, but WP-B index and E-REFCV6-B never run | REG:3373-3380, 3481, 5588; GOALS:11330, 11417 |
| H-R9-E2-ABL | is K2's lateral regression an inference wire | REFUTED: knockouts of map/box/critic move nothing (map-zero +0.0000 m); regression trained in; map term took 0.39-0.81 of trunk gradient at w=25 vs band 0.05-0.15 | GOALS:17197 |
| H-R9-E2-WISE | planner or trunk drift | WISE-BOTH and WIRE-OFF NO-GO ((d) FAIL): cross-track +0.0098 / +0.0124 m separated worse; sits in the shared trunk -> K2DC02 retrain (share target 0.02) | GOALS:17201 |
| H-R9-E2-ACCEPT | E2 outcome | PI-accepted lateral cost: LAT_cross_mae +0.0074 [+0.0027, +0.0122], abs_final +0.0165, headway +0.0416 m; E3 fired | GOALS:17207 |
| H-R9-D1-K2DC02 | early refcv9 read (EMA 36,000 vs K2) | CONTINUE: map primary 0.4954 vs 0.4066 (+0.0888), box AP@2m 0.3541 vs 0.3265, sidewalk rate 0.1716/0.1654 vs 0.1889/0.1907; strategic plan compliance -0.063/-0.056 separated worse; no NavSim read | GOALS:17208 |

## 4. Timeline
| line | dates | Thor-h | outcome | source |
|---|---|---|---|---|
| refcv5 | v5 (`refcv5-ddim`) stopped at 5,950/40,284 on 2026-09-06; `refcv5-v2-noagents` complete 40,284, eval 2026-09-07/09 | not read | FAILED both bars; os - ha0_ext +0.0205 m separated worse; worse than refcv4b by +0.0114 m | REG:2938, 3373 |
| refcv6 | start date not read; PI-stopped at 38,250 on 2026-09-26 20:40 | ~6.4 s/step (REG:5603); total not found | navtest 46.48 at 5k vs STOP 61.82 (REFUTED); config-vs-build defects (per-stage loss, equalisation, 2 of 3 selection mechanisms) led to the launch-gate rule | REG:5582-5588; GOALS:15875+ |
| refcv7 | 2026-09-28 00:03 to 2026-10-03 20:38, 50,400 steps | ~139 h E (9.9 s/step) | navtest 70.20 (LEGAL); navhard FAIL; fan oracle 0.114 vs selected 0.277 m | REG:5592-5603, 5726 |
| refcv8 | 2026-10-15 04:54 to 2026-10-20 ~18:20, 48,852 steps | ~121 h E | navtest 57.84 (N1, N4 FAIL); WiSE blend 72.78/72.90 | REG:5817-5835, 5904, 5946 |
| nt-a1-s0 | 2026-10-25 11:02 to 2026-10-26 18:50, 12,478 steps | ~30.8 h E | trained, re-gated PASS 10-26 21:29; NEVER SCORED | REG:6094-6115 |
| refcv9 | design 2026-10-27; E1/E2 to 2026-11-23; E3 fired after 11-23; D1 read 11-29; E3 resumed 11-29 12:40Z from 30,000 | ~300 Thor-h planned (E1+E2 ~66, full ~214, D1 ~17) E | E3 training at tip 9eea618b; no NavSim read; D1 early read CONTINUE | r9design sec.0; GOALS:17207-17208 |

## Not found / gaps
* Any score of nt-a1-s0 or A0 under the prereg (5 locations probed). Thor, pods and box 2 NOT probed (forbidden).
* refcv9 parameter count; refcv6 start date and total Thor-h; learned `bev_wp.gate` / `agent_gate` / `box_gate` values for any refc checkpoint; any coupling-(1) on/off arm; any ego-query-only refc arm.
* Row cites such as REG:5588/5589/5600-5603 and REG:5700/5703/5722/5726 are approximate (within a few lines of the quoted subsection); GOALS row for R8-PICKER sits next to 17125.
* NT-A1 argv hash: registry says e153b9c1, repo argv file says 3cc764d7 (not reconciled).
