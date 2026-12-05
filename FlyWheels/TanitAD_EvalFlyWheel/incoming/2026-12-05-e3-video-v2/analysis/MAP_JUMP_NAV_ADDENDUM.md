# PI remarks on reel v2 (2026-12-05, frame ep60 TURN, t = 10.3 s): map jumps, the map edge, resolution, and nav at the exit. MM measurements

Model E3 K2DC02 EMA 73,280. Every number is tier **T0** (open loop on logged frames). Script: `map_warp_rot_test.py`, outputs `map_warp_rot_test{,_v2b,_v2c_near}.json` / `.log`; `nav_ep60.py`.

## 1. "The extracted map is still jumping, longitudinally and in rotation"

**A. The renderer's warp is correct under rotation (MEASURED).** v2's warp test covered only a straight road (ep91), so this is new. Method: warp the GT map of raw frame t into frame t+5 with the renderer's own path (`reframe` with the raw poses), then compare with frame t+5's own GT on cells seen in both. Pairs where the ego turned >= 2 degrees:

| episode | raw poses (renderer) | GT rig poses | no warp | yaw negated (mutation) |
|---|---|---|---|---|
| ep60 (53 turning pairs) | IoU 0.971 | 0.976 | 0.744 | 0.219 |
| ep100 (19 turning pairs) | 0.943 | 0.963 | 0.467 | 0.342 |

**B. The predicted map is partly ANCHORED TO THE CAR, not to the road (MEASURED).** Method:
- Take each pair of consecutive 2 Hz snapshots, 0.5 s apart.
- Warp snapshot j's drivable channel into snapshot j+1's frame.
- Search the rotation (±12°, 1° step) and forward shift (-4 to +14 m, 1 m step) that best align it with snapshot j+1.
- Express both as ratios of the ego's own motion between the snapshots. 0 = fixed to the road; -1 = moves fully with the car. (Sign derivation in the script; the v2b comment had it reversed, corrected in v2c.)
- Control: the same search on the GT maps of the same frames.

| episode | scope | shift / ego motion | rotation / ego yaw change | GT control |
|---|---|---|---|---|
| ep60 TURN (ego 7.5 m and -6.4° per refresh) | whole 100 x 60 m map | -0.53 | -0.50 | 0.0 / 0.0 |
| ep60 TURN | near field 5-30 m | **-0.52** | **-0.40** | 0.0 / 0.0 |
| ep91 straight (7.3 m per refresh) | whole map | -0.54 | n/a (no turn) | 0.0 |
| ep91 straight | near field 5-30 m | 0.0 | n/a | 0.0 |
| ep100 | whole map | -0.74 | -0.24 | 0.0 / 0.0 |
| ep100 | near field 5-30 m | -0.34 | 0.0 | 0.0 / 0.0 |

**Reading:**
- On the turn, even in the confident near field, each new prediction places the road about 4 m and about 3° "with the car": half of the car's motion since the last prediction. The warp moves the held map correctly with the world, and at the refresh the new prediction snaps back toward the car. That is the jump the PI sees, in both directions.
- On the straight road the near field is consistent. The whole-map ratio there comes from the prediction fading with range, which is itself tied to the car. A straight band is also weakly identifiable along its length, so no claim is made for straight roads.
- **This is a model property, not a render bug.** The map E3 predicts is partly a car-relative template ("the road bends right ahead") rather than a road fixed in the world. It is consistent with MAP-2 5-20 m 0.707 (bar 0.90) and with GT-map injection being inert.

**Caveats:**
- The 1 m `map_chan_1m` drivable channel only, i.e. the planner's input. The 0.1 m banded head is not dumped yet (video v3).
- 1 m / 1° search grid.
- 3 episodes. A corpus-wide number needs the full eval139 heads.

## 2. "An edge on the map which cannot be explained" (HYPOTHESIS; video v3 draws it)

- The held snapshot covers a finite 100 x 60 m rectangle (x 0-100 m, |y| <= 30 m). In later frames it is warped by the car's motion, so its far and side edges appear as slanted straight lines once the car has turned. In ep60 the car turns about 6° per refresh.
- Nothing is predicted behind the car (x < 0), so that area is empty.
- Video v3 draws this outline and labels it. With 10 Hz per-frame inference there is no held snapshot and the edge disappears.

## 3. "Resolution still very low"

- The panel shows `map_chan_1m` (1 m), which is also all the planner reads (a 576-parameter, detached, zero-init link).
- E3 has a banded head at 0.1 / 0.25 / 0.5 m that was never drawn. Video v3 re-runs the model (10 Hz, ep60 + ep103) and draws it.

## 4. "On the roundabout example the nav says FOLLOW LANE instead of exit" (MEASURED)

- **ep60.** The ego turns -199.8° over the clip (up to 114° within any 8 s). The fed nav is FOLLOW_ROAD on 35/35 windows, with no route arguments (`r8_nav_known` 0, `r8_nav` all zero). The model's own TAKE_EXIT_R goal reads 0.57-0.96.
- **Why.**
  - The per-frame nav (`build_v9_labels.py:263-282`) announces a turn only for a segment that `s2_geom_emit_v7.is_turn` calls a turn: |dyaw| >= 15°, R_arc <= 140 m and v_min <= 8.0 m/s (`s2_geom_emit_v7.py:156-167`). This rule was calibrated so that sweeping bends at speed carry no junction token. ep60 is driven at about 14.7 m/s, so it is a "bend".
  - The nav vocabulary has only FOLLOW_ROAD / TURN_L / TURN_R. There is no exit command.
- **Eval-wide** (`v9_labels_eval139.npz`): rows with a GT TAKE_EXIT_R goal: 237 in 6 clips. The fed nav on them is FOLLOW_ROAD 158 (67 %), TURN_L 39, TURN_R 40, at a median 14.1 m/s. (GT TURN_L / TURN_R rows are fed correctly 83 % / 91 % of the time.)
- **Lever (PI decision, it changes a trained input):** EXIT_L / EXIT_R nav tokens, or route arguments that carry the exit, derived from the same geometry plus the TAKE_EXIT goal label. It is admissible: nav is an input at training and inference (PI ruling), and labels may use the future. On the refcv10 NAVSIM line the route comes from NAVSIM's driving command instead.
