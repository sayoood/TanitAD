# R10-H inference output map (for per-scene export + evidence video)

Scope: `RefCV3Model.forward` as called by `run_model8` (eval mode, `torch.no_grad()`, `out = model(fr, **kw)`), code commit `a2ebcc5f3312ebe90a77a4a77069d001b51f89c4`, bridge commit `2159355d1d4e7777f3f3e4a3b706f76feb8c4177`. Batch 1 shapes.
Evidence tags: MEASURED = read in code/config at file:line. INFERRED = deduced, not read directly.
File short names (all under `stack/tanitad/` at the code commit): `v3` = `refs/refc_v3.py`, `core` = `refs/refc.py`, `tac6` = `refs/refcv6_tactical.py`, `v7` = `models/vocab_v7.py`, `box3d` = `models/box3d_head.py`, `slots` = `models/agent_slots.py`, `sqs` = `models/slot_query_select.py`, `maph` = `models/map_head_hires.py`, `pbr` = `models/refcv6_perception_branch.py`, `tgp` = `refs/refcv10_tgp.py`, `r8c` = `refs/refcv8_conditioning.py`. Bridge call: `refcv8_bridge.py:run_model8` (~l.330-345).

## 0. How R10-H is built and trained (config.json / zerograd) - MEASURED

* BUILT (config.json argv + `param_breakdown`): hier arm, `--no-strategic` (ctx/route cut), resnet101 trunk, 117-anchor v0-conditioned bank x 8 knots, DDIM sampler (2 steps), refcv8 conditioning (`n_alloc 32`, `alloc_emit`), `--tac-decoder-v6` (tac_decoder_v6 2,272,802 params, `d_bev 96`), `--agents head` (2D agent slots, 300 queries) AND `--w-box3d 1.0` (3D box slots, 300 queries), `--map-hires on` (8 classes, 100 m x 60 m at 10 cm), `--r10-tgp` (599,428 params), `--r10-strategic-tac`. `tac_vocab_version = "v7.0"`.
* NOT BUILT: `tac_goal_tok_head` (`w_tac_goal 0.0`; `v3:1495` builds it only if `cfg.tac_goal_tok_head`, and `v3:1522-1527` REFUSES it together with `tac_decoder_v6`), refcv7 scorer/WTA (`r10_scorer null`; no `r7_*` keys), refcv9 (`refcv9 null`: no `map_banded`, no progress head, no plan box tokens), r10 BEV semantic (`r10_bev_sem null` -> no `r10_bev_sem` key), WPS (`r10_wps null`), `plan_vmax_clamp` (no flag -> no `traj_precap`), goal-point E15 head (`--goal-point` absent -> `gp_head` None), strategic vocabulary head (none exists, see item 5).
* TRAINED (zerograd_summary.json / zerograd_gate.txt, step 21837 = final): `n_registered 896, n_trained 875, n_untrained 0`, VERDICT PASS - but 21 params are on the operator `--allow` list and got NO gradient (3 `a_no_state`: `core.decoder.r8_rc_gate`, `r8_rc_to_cond.{weight,bias}`; 18 `b_zero_state`: the whole map-logit decoder `_map_hires.refine.{inp.0,inp.1,conv1,norm1,conv2,norm2,cls}`, `_map_hires.near.lift.{unobserved,proj}`, `_map_hires.near_refine.0.{c1,n1,c2}`). Also declared grad-unreachable in config.json `declared_vs_built.grad_unreachable`: `core.route_head`, `core.decoder.ctx_to_cond`, `core.decoder.offset_head`, `core.decoder.{lat,lon}_to_anchor`, `scorer.goal_point`, `core.decoder.control_head`.
  => the 10 cm MAP LOGITS HEAD IS NOT TRAINED IN R10-H (values = `--init-from` warm start `ckpt_wiseft_mod2_DEC.pt`, unchanged by R10-H; while the lift/encoder features it reads DID keep training through planner/box consumers, so the logits may have drifted off-distribution). Treat the map as UNVERIFIED; check it against the eval-time map metric before showing it as a "generated map".
  => `route_logits` is untrained (route_head frozen).

## 1. Candidate trajectory fan

| item | value | evidence |
|---|---|---|
| fixed anchor bank | 117 anchors x 8 knots, buffer `dec.anchors` [117,8,2] (rolled at ref speed 10 m/s) + `dec.anchor_controls` [117,2] (accel m/s^2, curvature 1/m) - module attributes, NOT in the output dict. File `refc_anchors_6s_v0cond_alat_117.pt`, `v0_conditioned true`, `control_units alat` | config.json `anchors`; `core:1764-1775` (MEASURED) |
| per-scene bank (v0-conditioned roll of the anchors) | `out["anchor_bank"]` [1,117,8,2] (base only: sliced to `r8_n_base`) | `core:4125`, `core:4157-4159` (MEASURED) |
| per-scene candidates | `out["anchor_traj"]` [1,N,8,2], N = 117 base + 32 refcv8 allocated = 149 (`prior_free_group false`, so no third group). Order `[base 117 | allocated 32]`. Final (post-DDIM-sampler) metric positions | `core:4124-4125`, `core:2608`, `core:2660` (MEASURED); N=149 INFERRED from config `n_alloc 32` |
| knots | horizons (ticks @ 0.1 s) [5,10,15,20,30,40,50,60] = t [0.5,1,1.5,2,3,4,5,6] s | config.json `horizons`, `core:1773` dt=0.1 (MEASURED) |
| units / frame | metres, ego frame at t0, x forward, y left, origin = ego at t0 (knot 0 is t=0.5 s, no t=0 row) | INFERRED (`core:3686` `_feasible`; `refcv10_str.py` doc "t0 ego frame, x forward, y LEFT"; bridge consumes `traj` as plan) |
| candidate source | `out["r8_cand_src"]` [1,149] int (source anchor id 0..116), `out["r8_kind"]` (0 base, 1 allocated; shape [149] or [1,149]), `out["r8_lat3"]` [1,149] (index into LAT3), `out["r8_lon6"]` [1,149] (index into LON6), `out["r8_alloc"]` [1,149] bool | `core:4162-4164`, `core:2623-2680` (MEASURED); shapes INFERRED |
| raw score | `out["sel_score"]` [1,149] (UNMASKED decoder score), `out["anchor_logits"]` [1,117], `out["refined_logits"]` [1,149?] | `core:4124-4125` (MEASURED); refined shape INFERRED |
| final ranking score | `out["sel_score_v3"]` [1,149] = sel_score + goal-point graft (+ drivable critic: not built) = what E9 ranks | `v3:3216` (MEASURED) |
| rank masks | `out["reach_keep"]` [1,149] bool (reachability, accel_max 2.5 m/s^2), `out["ceil_keep"]` [1,149] bool (speed ceiling; only if v_limit supplied), `out["r8_emit_keep"]` [1,149] bool | `core:4196-4203`, `v3:1186-1202` (MEASURED) |
| selection | rank = sel_score_v3 masked by reach_keep & ceil_keep & r8_emit_keep; `idx = rank.argmax(1)`; `out["sel_idx"]` [1] int64 (index into the 149 fan, NOT an anchor id; anchor id = `r8_cand_src[0, sel_idx]`); `out["traj"]` = `out["wp_seq"]` = `fan[idx]` [1,8,2]. `out["sel_idx_base"]`, `out["traj_base"]` = the decoder's own pre-E9 pick | `v3:3187-3215` (MEASURED) |
| goal term in the score | `out["goal_point_tac"]` [1,2] (tactical 2 s goal xy, metres), `out["goal_dist"]` [1,149] (fan knot 3 (2 s) distance to that goal), `out["r10_tgp_mu"]` [1,2] (TGP goal at t_g = 4 s, metres), `out["r10_tgp_b"]` [1,2] (Laplace scale, metres, >= 0.05), `out["r10_tgp_goal_fed"]` [1,2] (what the planner read in eval = the prediction) | `v3:3217-3220`, `v3:2549,2565`, `tgp:153-154,235-240` (MEASURED); the fan knot for t_g is slot 5 (`r10_l8.tgp.slot 5`, config.json) |
| prior | `out["residual_prior_path"]` [1,8,2] metres (`ha0_ext_pose` kinematic prior), `out["residual_prior_ctrl"]` | `core:4133-4140`; bridge `run_model8` reads both (MEASURED) |

Draw recipe: plot all 149 `anchor_traj[0]` thin, colour by `sel_score_v3` (or softmax over `sel_score_v3` restricted to rank-kept), highlight `sel_idx`; base vs allocated by `r8_kind`; keep `reach_keep/ceil_keep == False` candidates greyed. x forward / y left, so for a top-down image use (col = -y, row = -x) screen mapping.
BUILT yes. TRAINED yes (selection head / decoder; `offset_head` is grad-unreachable because the sampler replaces `bank + offset`, so `out["offset"]` is not meaningful). All keys exist at inference. Caveat: sampler is stochastic (`torch.manual_seed(seed)` in the bridge); the DDIM draws make `anchor_traj` seed-dependent.
Not-in-output internals worth hooking: `model.core.decoder` (fixed bank buffers above), `model.tac_behaviour_gate_v6` forward output = `behaviour_term` [1,117] additive log-space selection term from the tactical valid-behaviour probabilities (`v3:2241`; hook the module).

## 2. Detected objects

Two trained slot heads, both 300 queries, both in the output dict.

| head | key | shape | meaning |
|---|---|---|---|
| 3D box head (recommended for drawing) | `out["perception"]["box_slots"]` (dict) | see below | `Box3DSlotDecoder` anchored (`query_select learned_ref`) |
| 2D BEV agent head (feeds the planner agent tokens) | `out["agent_slots"]` (dict) | same keys minus z/h | `AgentSlotDecoder` |

`box_slots` / `agent_slots` fields (MEASURED `slots:713-747`, `box3d:390-415`, `sqs:234-243`):
* `presence_logit` [1,300] -> confidence = `sigmoid`; detection rule `sigmoid >= 0.5` on the last layer (config.json `slot_refine.decision_rule`).
* `cls_logits` [1,300,10] -> `argmax`; names in order: `automobile, heavy_truck, bus, other_vehicle, trailer, person, rider, stroller, animal, protruding_object` (`slots:AGENT_CLASSES = bev_raster.ALL_CLASSES`; config.json `seams.agents.classes`).
* `box` [1,300,4] = (cx, cy, l, w) metres. For `box_slots` cx, cy = learned anchor + `tanh(raw) * 4 m` (`sqs:239-241`), so USE `box[...,0:2]` for position. For `agent_slots` cx = raw * 60 m, cy = raw * 16 m (`slots:733-734`, default `SlotDecodeRanges` 60 m fwd, +-16 m).
* `box3d` [1,300,7] = (x, y, z, l, w, h, yaw) in metres/rad (`box3d:405-411`). SURPRISE: in anchored mode `box3d[...,0:2]` is the UN-anchored decode (raw*60, raw*16) and is NOT replaced by the anchored `box[...,0:2]` (`anchored_decode` overwrites only `out["box"]`; `box3d` is built inside `dec.decode` first; no later fix found by grep). The trained x,y are `box[...,0:2]` (the loss matches on `box`). Recipe: x,y = `box[...,0:2]`; z = `cz` (= raw*4 m, ground-plane relative, centre height); l,w = `box[...,2:4]`; h = `h` (`softplus(raw)*2 m`); yaw = `yaw`. (MEASURED code reading; the stale-xy claim is INFERRED only as far as "no later overwrite found".)
* `yaw` [1,300] rad = `atan2(sin, cos)` of `yaw_vec` [1,300,2] (sin, cos); heading in the ego frame, CCW positive, 0 = along +x (INFERRED from `bev_raster.py` +x forward, +y left).
* `rates` [1,300,3] = (v_rel_x, v_rel_y m/s, yaw_rate_rel rad/s) ego-frame relative velocity; `occ_logit` [1,300]; `anchors` [1,300,2] (box_slots, metres, the learned reference points); `aux` list of per-layer decodes (deep supervision); `raw`.
* Frame: ego/rig frame, x forward 0..60 m, y left +-16 m (planner grid `planner_crop_m [60,16]`, config.json `refcv6_perception`). INFERRED: it is the same ego frame as the trajectories; labels come from the "rig" extrinsics (`--agent-rig-camera extrinsics`), so a small fixed origin offset to the t0 ego-pose origin is possible - check against one scene before overlaying.
Decode to image: keep slots with `sigmoid(presence_logit) >= 0.5`; rectangle of size (l, w) centred at (x, y) rotated by `yaw`; label with the class name and confidence.
BUILT yes (both). TRAINED yes (zerograd PASS; config `slot_refine.heads_built`: agent 3,874,069 params, box3d 3,858,199 params, `p0_keys 274` each; box loss weight 1.0, agent weight 1.0). Both exist at inference (they are not training-only). The agent head's decoded boxes also feed the tactical decoder as `agent_tokens` (not exported).

## 3. Generated BEV map

| item | value | evidence |
|---|---|---|
| key | `out["perception"]["map_hires_logits"]` [1,8,1000,600] float | `v3:2691`, `maph:671-784`, config.json `map_hires.out_hw [1000,600]` (MEASURED) |
| validity | `out["perception"]["map_hires_lift_valid"]` [1,400,240] bool at 0.25 m ("which cells the camera reached"; no-evidence cells must NOT be drawn as a class). Upsample to 10 cm with `maph.lift_valid_to_fine` / `eval/map_planes.py` | `v3:2692`; shape INFERRED from `lift_grid_hw [400,240]` |
| extent / resolution | x in [0, 100) m forward, y in [-30, +30) m, cell 0.1 m; row index a -> x = (a+0.5)*0.1, column index j -> y = -30 + (j+0.5)*0.1 (so column 0 = right edge, y increases to the LEFT) | config.json `map_hires`; `maph:672-684`, `maph:344-348` (MEASURED); column direction INFERRED from `bev_raster.py:66` ("col 0 is 16 m to the RIGHT") - verify on one scene |
| classes (index order) | `0 nocls, 1 drivable, 2 lane, 3 crosswalk, 4 arrow, 5 edge, 6 hatched, 7 sidewalk` | `maph:1215-1216` (MEASURED) |
| decode rule | `prior_corrected`: `code = argmax_c (z_c - log w_c)`, w = config.json `map_hires.class_weights.weights` = [0.14101, 0.20596, 0.93942, 1.07405, 2.95717, 1.57118, 2.15296, 0.16494]. Posterior `p = softmax(z - log w)`; P(drivable) = sum over codes {1,2,3,4,6}; `eval/map_planes.py:planes_from_logits8` does exactly this | `maph:144-180`, `map_planes.py` docstring (MEASURED) |
| to image | colourise `code` [1000,600]; to get forward-up/left-left: transpose so rows = y, cols = x, flip so +x is up and +y is left (i.e. `img = code.T[::-1]`-style flip on the y axis); mask `~lift_valid_fine` as "unobserved" |
| second (non-semantic) BEV | `out["perception"]["bev_feats"]`, `["bev_tokens"]` (30x16 token grid, d 96/128) - feature tensors fed to box head and tactical decoder; not drawable as a map | config.json `refcv6_perception` |

BUILT yes (`--map-hires on`, `w_map_hires 1.0`, `map_hires_logits` not None because `--r9-map-banded` absent). TRAINED: **NO in R10-H** (all refine/cls params zero-gradient, listed in section 0; `map_gt_stats` is null, i.e. no map GT in this run; the head is the warm-start). Exists at inference (key is in the perception dict regardless of mode; costly: 8x1000x600 floats). Not a training-only key. The `r10_bev_sem` map does not exist in this model (`r10_bev_sem null`; searched config.json and `v3` out keys). `map_logits` (0.5 m, stride-16) does not exist either (`refcv7 A6` removed it; `w_map 0`).

## 4. Emitted tactical goals

* There is NO `tac_goal_logits` in R10-H: `tac_goal_tok_head` is not built (`w_tac_goal 0.0`, `v3:1495`, mutually exclusive with the v6 decoder `v3:1522`). Searched two places: config.json `param_breakdown` (no `tac_goal_tok_head` line) and `v3:2011-2012` (emission is conditional on the head).
* The 22-token goal SET is emitted by the v6 behaviour decoder instead:

| key | shape | decode | evidence |
|---|---|---|---|
| `tacv6_goal_logits` | [1,22] | validity logit per token; `sigmoid(z) >= 0.5` -> goal present (`tac_decoder_valid_threshold`, config `valid_threshold 0.5`). Multi-label (several goals may hold) | `v3:2194`, `tac6:656-663`, `tac6:753-790` (MEASURED) |
| `tacv6_goal_conf` | [1,22] | confidence logit; `sigmoid` | `v3:2195`, `tac6:664` |
| `tacv6_valid_frac` | python float | fraction of tokens above threshold | `v3:2231` |

Names in index order (`v7:TACTICAL_GOAL_TOKENS_V7`, MEASURED `vocab_v7.py` ~l.94-108): 0 FOLLOW_LANE, 1 TURN_L, 2 TURN_R, 3 YIELD_FOR_TURN_L, 4 YIELD_FOR_TURN_R, 5 YIELD, 6 STOP_POINT, 7 SPEED_BAND, 8 CORRIDOR_OFFSET, 9 EVADE_IN_CORRIDOR, 10 OVERTAKE_VEHICLE, 11 MERGE, 12 GAP_TARGET, 13 REACT_ON_ONCOMING, 14 TAKE_EXIT_L, 15 TAKE_EXIT_R, 16 TRAFFIC_LIGHT_REACT, 17 TRAFFIC_LIGHT_REACT_RED, 18 TRAFFIC_LIGHT_REACT_YELLOW, 19 TRAFFIC_LIGHT_REACT_GREEN, 20 LANE_CHANGE_L, 21 LANE_CHANGE_R.
BUILT yes (`tac_decoder_v6`). TRAINED: **only 6 of 22 tokens**: indices 0,1,2,3,4,6 (FOLLOW_LANE, TURN_L, TURN_R, YIELD_FOR_TURN_L, YIELD_FOR_TURN_R, STOP_POINT); the other 16 have no positives in this training split and are loss-masked (config.json `refcv6_tactical.label_limits`: `n_trainable 6`, `masked_why` "no positives in this split"; pos_weight 0 for them). In particular TRAFFIC_LIGHT_REACT_{,RED,YELLOW,GREEN} (16-19) emit UNTRAINED values (the per-query readout head is shared, queries are untrained) - show only the 6 trained tokens, flag the rest. The decoder runs at inference (not training-only). Internals: attention maps `attn` [1,38,K] are returned by `tac_decoder_v6.forward` but NOT cached - hook `model.tac_decoder_v6` if wanted.

## 5. Strategic goals (besides `g_str`)

* No strategic token/decision head exists in R10-H. `v7:STRATEGIC_GOAL_TOKENS_V7` (8: FOLLOW_ROUTE, TURN_LEFT_FOLLOW_ROUTE, TURN_RIGHT_FOLLOW_ROUTE, STOP_AT_FOLLOW_ROUTE, EXIT_LEFT_FOLLOW_ROUTE, EXIT_RIGHT_FOLLOW_ROUTE, LANE_CHANGE_L_FOLLOW_ROUTE, LANE_CHANGE_R_FOLLOW_ROUTE) and `STRATEGIC_ACTION_TOKENS_V7` (7) are vocabulary registries only (`vocab_v7.py:62-86`, mirrored in `models/v6.py:335-395`). Evidence of absence, two probes: (a) `git grep` of those names across `stack/tanitad/refs` and `stack/tanitad/models` hits only the registries and `refs/refc_strategic.py` (a label-side module; `git grep refc_strategic` finds no importer in `stack/tanitad` or `stack/scripts`); (b) `v3` out keys (`v3:2194-2222`, `v3:3187-3222`) and `param_breakdown` contain no strategic-token head (only `str_goal_head` 771 params = the 3-dim `g_str` head).
* What does exist:

| key | shape | meaning | trained |
|---|---|---|---|
| `g_str` | [1,3] | (cos, sin bearing, tanh(dist/100 m)) of ego pos at +10 s; already known | yes (`--w-r10-str 0.1`, 67,587 params trained) |
| `g_str_raw` | [1,3] | pre-normalisation `str_goal_head` output (`v3:2196`) | yes |
| `ctx` | [1,d_ctx] | strategic context vector (`core:5516`), read detached by `--r10-strategic-tac` | yes |
| `route_logits` | [1,3] | left / straight / right route-heading aux (`core:212`, `core:5163`) | **no** (route_head grad-unreachable under `--no-strategic`, config.json declared_vs_built) |
| `lan_dir` | absent | `lan` not fed (`lan None`) | n/a |

Strategic family is switched off for the plan (`--no-strategic`): `ctx_dec`, route prior, E15 stay cut; strategic reaches the plan only through the E4 FiLM `g_str -> z_tac` (`refcv10_str.py:17`). Nothing else strategic is available to draw.

## 6. Tactical behaviours

All from the v6 behaviour decoder (38 queries = 22 goals | 8 lat | 8 lon, `tac6:127`, `tac6:656-658`), vocabulary v7.0.

| key | shape | names / decode | evidence |
|---|---|---|---|
| `tacv6_lat_logits` | [1,8] | softmax -> lateral action posterior. Names: 0 LANE_KEEP, 1 LANE_CHANGE_L, 2 LANE_CHANGE_R, 3 ABORT_LC, 4 NUDGE_L, 5 NUDGE_R, 6 TURN_L, 7 TURN_R | `v3:2197`, `tac6:665`, `vocab_v7.py:320-323` (MEASURED) |
| `tacv6_lon_logits` | [1,8] | softmax -> longitudinal posterior. Names: 0 FOLLOW, 1 CRUISE, 2 YIELD_MERGE, 3 BRAKE_TO, 4 CREEP, 5 HOLD, 6 ADAPT_SPEED_FOR_CURVE, 7 ACCELERATE | `v3:2197`, `vocab_v7.py:334-336` |
| `tacv6_n_scene` | [1] int | number of non-pad scene keys the decoder attended (agents + BEV tokens) | `v3:2198`, `tac6:666` |
| `r8_logp_lat3` / `r8_logp_lon6` | [1,3] / [1,6] | log-posterior over the hypotheses the PLANNER uses (subset renormalised): LAT3 = LANE_KEEP, TURN_L, TURN_R (v7 ids 0,6,7); LON6 = FOLLOW, CRUISE, BRAKE_TO, CREEP, HOLD, ACCELERATE (v7 ids 0,1,3,4,5,7). Candidate tags `r8_lat3`, `r8_lon6` index these | `v3:2229`, `r8c:60-64` (MEASURED) |
| `r8_cons_lat`, `r8_cons_lon` | [1,8,2] each | per-query constraint outputs (normalised) | `v3:2204` |
| `r8_v9_lat_c`, `r8_v9_lon_c`, `r8_v9_speed` | [1,8,12], [1,8,10], [1,8,4] | refcv8 v9 constraint heads (normalised units; names not decoded here) | `v3:2206-2207`, `tac6:672-676` |
| `lat_logits_tac` / `lon_logits_tac` | [1,8] / [1,8] | SECOND, image-pooled tactical heads on `z_tac` (`Linear(d_tac, 8)`), same v7 class order as above | `v3:1463-1466`, `v3:2013-2015` (MEASURED) |
| `g_tac` | [1,3,4] | geometric tactical goals at t = 2, 4, 6 s (`goal_tau_steps [20,40,60]`), row = (x, y, heading, speed); ego_state is None in the bridge so this is the absolute prediction (units INFERRED metres/rad/m/s) | `v3:2002-2010`, `v3:152-154` |
| `z_tac` | [1,d_tac] | tactical latent (for a probe, not drawing) | `v3:2013` |
| behaviour gate | [1,117] | forward output of `model.tac_behaviour_gate_v6` (hook only; not in `out`) | `v3:2241` |
| `h19_tactical_feed` | bool | False under v7 (the man5 push-forward is skipped by design, `v3:1982`); not an error |

* Core aux heads also emitted: `lat_logits` / `lon_logits` [1,3] (kin3: lane_keep, turn_left, turn_right / brake_stop, steady, accelerate; `refc_tactical.py:136-145`) and `maneuver_logits` [1,5] (lane_keep, turn_left, turn_right, accelerate, brake_stop; `refc_tactical.py:130`) from the image-only aux head (`core:5172-5190`, emitted `core:5525`). TRAINED: unknown (not in the grad-unreachable list; no loss evidence read) - prefer the v6 outputs.
* The tactical decoder here is NOT teacher-forced in eval (`set_r10_man_tf_coin` refused in eval, `v3:2478`; `_r8_apply_force` only if a force was set, `v3:2362-2366`), so these are the model's own predictions.
BUILT yes. TRAINED: lat/lon heads yes (loss weights `w_tac_lat_ce 0.025`, `w_tac_lon_ce 0.025`, config.json); but classes outside LAT3/LON6 (LANE_CHANGE_L/R, ABORT_LC, NUDGE_L/R; YIELD_MERGE, ADAPT_SPEED_FOR_CURVE) probably have few or no v9 labels (INFERRED from `r8c:342-343`: the planner reads only LAT3/LON6; v9 census `lat_partial 4949, lon_partial 37`) - show the argmax only if it falls in LAT3/LON6, else mark low-trust. All keys exist at inference.

## Surprises (summary)
1. Map logits head had ZERO gradient in R10-H (warm-start only; allowed in the gate) - the "generated BEV map" is not trained here.
2. No `tac_goal_logits`; the 22-token set comes from `tacv6_goal_logits` and only 6 of 22 tokens were trained (all four traffic-light tokens are untrained).
3. No strategic vocabulary head exists; only `g_str` / `g_str_raw` (+ untrained `route_logits`).
4. `box_slots["box3d"][..., :2]` is the un-anchored decode; use `box[..., :2]` for x,y.
5. The fan has 149 candidates (117 anchors + 32 allocated copies); `sel_idx` indexes the 149, not the anchor id.

## JSON

```json
{"keys": {
 "traj": {"item": 1, "shape": [1,8,2], "dtype": "float32", "decode": "selected plan, metres, ego frame x fwd y left, t=[0.5,1,1.5,2,3,4,5,6] s; = anchor_traj[0, sel_idx]", "names": null, "built": true, "trained": "yes"},
 "sel_idx": {"item": 1, "shape": [1], "dtype": "int64", "decode": "index into the 149-candidate fan (not anchor id); anchor id = r8_cand_src[0, sel_idx]", "names": null, "built": true, "trained": "yes"},
 "sel_idx_base": {"item": 1, "shape": [1], "dtype": "int64", "decode": "decoder's own pick before E9 re-rank", "names": null, "built": true, "trained": "yes"},
 "traj_base": {"item": 1, "shape": [1,8,2], "dtype": "float32", "decode": "plan of sel_idx_base", "names": null, "built": true, "trained": "yes"},
 "anchor_traj": {"item": 1, "shape": [1,149,8,2], "dtype": "float32", "decode": "per-scene candidate fan (117 base | 32 allocated), metres, ego frame", "names": null, "built": true, "trained": "yes"},
 "anchor_bank": {"item": 1, "shape": [1,117,8,2], "dtype": "float32", "decode": "v0-conditioned rolled anchor bank, metres (pre-sampler)", "names": null, "built": true, "trained": "yes"},
 "sel_score": {"item": 1, "shape": [1,149], "dtype": "float32", "decode": "unmasked decoder selection score per candidate", "names": null, "built": true, "trained": "yes"},
 "sel_score_v3": {"item": 1, "shape": [1,149], "dtype": "float32", "decode": "blended score E9 ranks (sel_score + goal graft); rank over candidates where reach_keep & ceil_keep & r8_emit_keep", "names": null, "built": true, "trained": "yes"},
 "anchor_logits": {"item": 1, "shape": [1,117], "dtype": "float32", "decode": "anchor classification logits (base anchors)", "names": null, "built": true, "trained": "yes"},
 "refined_logits": {"item": 1, "shape": [1,149], "dtype": "float32", "decode": "confidence of refined candidates (shape INFERRED)", "names": null, "built": true, "trained": "yes"},
 "reach_keep": {"item": 1, "shape": [1,149], "dtype": "bool", "decode": "reachability mask (accel_max 2.5 m/s^2)", "names": null, "built": true, "trained": "yes"},
 "ceil_keep": {"item": 1, "shape": [1,149], "dtype": "bool", "decode": "speed-ceiling mask (present only when a v_limit is fed)", "names": null, "built": true, "trained": "yes"},
 "r8_emit_keep": {"item": 1, "shape": [1,149], "dtype": "bool", "decode": "candidate may be emitted", "names": null, "built": true, "trained": "yes"},
 "r8_cand_src": {"item": 1, "shape": [1,149], "dtype": "int64", "decode": "source anchor id 0..116 of each candidate", "names": null, "built": true, "trained": "yes"},
 "r8_kind": {"item": 1, "shape": [149], "dtype": "int64", "decode": "0 base anchor, 1 allocated copy (shape [149] or [1,149])", "names": ["base","allocated"], "built": true, "trained": "yes"},
 "r8_lat3": {"item": 1, "shape": [1,149], "dtype": "int64", "decode": "lateral hypothesis tag per candidate", "names": ["LANE_KEEP","TURN_L","TURN_R"], "built": true, "trained": "yes"},
 "r8_lon6": {"item": 1, "shape": [1,149], "dtype": "int64", "decode": "longitudinal hypothesis tag per candidate", "names": ["FOLLOW","CRUISE","BRAKE_TO","CREEP","HOLD","ACCELERATE"], "built": true, "trained": "yes"},
 "goal_dist": {"item": 1, "shape": [1,149], "dtype": "float32", "decode": "metres from each candidate's 2 s knot to goal_point_tac", "names": null, "built": true, "trained": "yes"},
 "goal_point_tac": {"item": 1, "shape": [1,2], "dtype": "float32", "decode": "tactical 2 s goal xy, metres ego frame", "names": null, "built": true, "trained": "yes"},
 "r10_tgp_mu": {"item": 1, "shape": [1,2], "dtype": "float32", "decode": "TGP goal point at t_g=4 s, metres ego frame x fwd y left", "names": null, "built": true, "trained": "yes"},
 "r10_tgp_b": {"item": 1, "shape": [1,2], "dtype": "float32", "decode": "Laplace scale of the TGP goal, metres", "names": null, "built": true, "trained": "yes"},
 "residual_prior_path": {"item": 1, "shape": [1,8,2], "dtype": "float32", "decode": "kinematic prior path, metres", "names": null, "built": true, "trained": "yes"},
 "perception.box_slots.presence_logit": {"item": 2, "shape": [1,300], "dtype": "float32", "decode": "sigmoid -> confidence; keep >= 0.5", "names": null, "built": true, "trained": "yes"},
 "perception.box_slots.cls_logits": {"item": 2, "shape": [1,300,10], "dtype": "float32", "decode": "argmax -> class", "names": ["automobile","heavy_truck","bus","other_vehicle","trailer","person","rider","stroller","animal","protruding_object"], "built": true, "trained": "yes"},
 "perception.box_slots.box": {"item": 2, "shape": [1,300,4], "dtype": "float32", "decode": "(cx, cy, l, w) metres; cx,cy = anchor + tanh*4 m; ego frame x fwd y left; USE THIS for x,y", "names": null, "built": true, "trained": "yes"},
 "perception.box_slots.cz": {"item": 2, "shape": [1,300], "dtype": "float32", "decode": "centre height z metres (raw*4)", "names": null, "built": true, "trained": "yes"},
 "perception.box_slots.h": {"item": 2, "shape": [1,300], "dtype": "float32", "decode": "box height metres (softplus*2)", "names": null, "built": true, "trained": "yes"},
 "perception.box_slots.yaw": {"item": 2, "shape": [1,300], "dtype": "float32", "decode": "heading rad, atan2(sin,cos), 0 = +x, CCW positive", "names": null, "built": true, "trained": "yes"},
 "perception.box_slots.rates": {"item": 2, "shape": [1,300,3], "dtype": "float32", "decode": "(v_rel_x, v_rel_y m/s, yaw_rate_rel rad/s)", "names": null, "built": true, "trained": "yes"},
 "perception.box_slots.box3d": {"item": 2, "shape": [1,300,7], "dtype": "float32", "decode": "(x,y,z,l,w,h,yaw); x,y here are UN-anchored (stale) - take x,y from box instead", "names": null, "built": true, "trained": "yes"},
 "agent_slots.presence_logit": {"item": 2, "shape": [1,300], "dtype": "float32", "decode": "2D BEV agent head; sigmoid >= 0.5", "names": null, "built": true, "trained": "yes"},
 "agent_slots.cls_logits": {"item": 2, "shape": [1,300,10], "dtype": "float32", "decode": "argmax -> class", "names": ["automobile","heavy_truck","bus","other_vehicle","trailer","person","rider","stroller","animal","protruding_object"], "built": true, "trained": "yes"},
 "agent_slots.box": {"item": 2, "shape": [1,300,4], "dtype": "float32", "decode": "(cx=raw*60 m, cy=raw*16 m, l, w) metres ego frame", "names": null, "built": true, "trained": "yes"},
 "agent_slots.yaw": {"item": 2, "shape": [1,300], "dtype": "float32", "decode": "rad", "names": null, "built": true, "trained": "yes"},
 "perception.map_hires_logits": {"item": 3, "shape": [1,8,1000,600], "dtype": "float32", "decode": "code=argmax(z - log w), w=[0.14101,0.20596,0.93942,1.07405,2.95717,1.57118,2.15296,0.16494]; row a -> x=(a+0.5)*0.1 m (0..100), col j -> y=-30+(j+0.5)*0.1 m (col 0 = right); mask ~lift_valid", "names": ["nocls","drivable","lane","crosswalk","arrow","edge","hatched","sidewalk"], "built": true, "trained": "no"},
 "perception.map_hires_lift_valid": {"item": 3, "shape": [1,400,240], "dtype": "bool", "decode": "0.25 m camera-reach mask; upsample to 10 cm; false = no evidence", "names": null, "built": true, "trained": "no"},
 "tacv6_goal_logits": {"item": 4, "shape": [1,22], "dtype": "float32", "decode": "sigmoid >= 0.5 -> goal present (multi-label); only indices 0,1,2,3,4,6 are trained", "names": ["FOLLOW_LANE","TURN_L","TURN_R","YIELD_FOR_TURN_L","YIELD_FOR_TURN_R","YIELD","STOP_POINT","SPEED_BAND","CORRIDOR_OFFSET","EVADE_IN_CORRIDOR","OVERTAKE_VEHICLE","MERGE","GAP_TARGET","REACT_ON_ONCOMING","TAKE_EXIT_L","TAKE_EXIT_R","TRAFFIC_LIGHT_REACT","TRAFFIC_LIGHT_REACT_RED","TRAFFIC_LIGHT_REACT_YELLOW","TRAFFIC_LIGHT_REACT_GREEN","LANE_CHANGE_L","LANE_CHANGE_R"], "built": true, "trained": "yes"},
 "tacv6_goal_conf": {"item": 4, "shape": [1,22], "dtype": "float32", "decode": "sigmoid -> per-token confidence", "names": null, "built": true, "trained": "yes"},
 "tac_goal_logits": {"item": 4, "shape": [1,22], "dtype": "float32", "decode": "NOT EMITTED: tac_goal_tok_head not built in R10-H", "names": null, "built": false, "trained": "no"},
 "g_str": {"item": 5, "shape": [1,3], "dtype": "float32", "decode": "known: bearing (cos,sin) + tanh(dist/100 m) of ego position +10 s", "names": null, "built": true, "trained": "yes"},
 "g_str_raw": {"item": 5, "shape": [1,3], "dtype": "float32", "decode": "pre-normalisation strategic goal head output", "names": null, "built": true, "trained": "yes"},
 "route_logits": {"item": 5, "shape": [1,3], "dtype": "float32", "decode": "softmax over left/straight/right; head frozen, not meaningful", "names": ["left","straight","right"], "built": true, "trained": "no"},
 "tacv6_lat_logits": {"item": 6, "shape": [1,8], "dtype": "float32", "decode": "softmax/argmax lateral action", "names": ["LANE_KEEP","LANE_CHANGE_L","LANE_CHANGE_R","ABORT_LC","NUDGE_L","NUDGE_R","TURN_L","TURN_R"], "built": true, "trained": "yes"},
 "tacv6_lon_logits": {"item": 6, "shape": [1,8], "dtype": "float32", "decode": "softmax/argmax longitudinal action", "names": ["FOLLOW","CRUISE","YIELD_MERGE","BRAKE_TO","CREEP","HOLD","ADAPT_SPEED_FOR_CURVE","ACCELERATE"], "built": true, "trained": "yes"},
 "tacv6_n_scene": {"item": 6, "shape": [1], "dtype": "int64", "decode": "non-pad scene keys attended (agents + BEV tokens)", "names": null, "built": true, "trained": "yes"},
 "r8_logp_lat3": {"item": 6, "shape": [1,3], "dtype": "float32", "decode": "log-posterior over planner lateral hypotheses", "names": ["LANE_KEEP","TURN_L","TURN_R"], "built": true, "trained": "yes"},
 "r8_logp_lon6": {"item": 6, "shape": [1,6], "dtype": "float32", "decode": "log-posterior over planner longitudinal hypotheses", "names": ["FOLLOW","CRUISE","BRAKE_TO","CREEP","HOLD","ACCELERATE"], "built": true, "trained": "yes"},
 "lat_logits_tac": {"item": 6, "shape": [1,8], "dtype": "float32", "decode": "image-pooled tactical lateral head on z_tac, same v7 order as tacv6_lat_logits", "names": ["LANE_KEEP","LANE_CHANGE_L","LANE_CHANGE_R","ABORT_LC","NUDGE_L","NUDGE_R","TURN_L","TURN_R"], "built": true, "trained": "unknown"},
 "lon_logits_tac": {"item": 6, "shape": [1,8], "dtype": "float32", "decode": "image-pooled tactical longitudinal head on z_tac, same v7 order as tacv6_lon_logits", "names": ["FOLLOW","CRUISE","YIELD_MERGE","BRAKE_TO","CREEP","HOLD","ADAPT_SPEED_FOR_CURVE","ACCELERATE"], "built": true, "trained": "unknown"},
 "g_tac": {"item": 6, "shape": [1,3,4], "dtype": "float32", "decode": "tactical geometric goals at 2,4,6 s: (x,y,heading,speed)", "names": null, "built": true, "trained": "yes"},
 "r8_cons_lat": {"item": 6, "shape": [1,8,2], "dtype": "float32", "decode": "per-query lateral constraint output (normalised)", "names": null, "built": true, "trained": "yes"},
 "r8_cons_lon": {"item": 6, "shape": [1,8,2], "dtype": "float32", "decode": "per-query longitudinal constraint output (normalised)", "names": null, "built": true, "trained": "yes"},
 "maneuver_logits": {"item": 6, "shape": [1,5], "dtype": "float32", "decode": "core image-only 5-way aux head", "names": ["lane_keep","turn_left","turn_right","accelerate","brake_stop"], "built": true, "trained": "unknown"}
}}
```
