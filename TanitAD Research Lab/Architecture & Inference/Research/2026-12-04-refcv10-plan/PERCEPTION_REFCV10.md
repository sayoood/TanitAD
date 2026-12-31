# refcv10 perception: what changes, and why it will reach the driving score (MM 4a3d05, 2026-12-05)

Written at the PI's request (12-05: "it must work this time; we spent a lot of time to improve object detection, maps etc with no results until now").
The same text sits in the PI's doc "refcv10 Plan" (Claude Docs). Evidence: `PERCEPTION_HISTORY.md` in this folder, compiled 12-05 by a read-only Sonnet agent from the registry and the claims register at 2ced281d, and re-checked by the MM on the load-bearing rows.
Status: a PROPOSAL. Each effect below is ESTIMATED or HYPOTHESIS. Bars are proposed here, and the MM seals each in its own prereg before that arm produces data.

## Why detection and map work bought no driving gain (MEASURED unless marked)

1. **The planner does not read most of what was improved.**
   - The box3d slots never reach the planner (`refc_v3_train.py:6418-6420`, `refc.py:5211`).
   - Box AP@2 m went 0.249 (refcv7) -> 0.328 (refcv8) -> 0.394 (E3), while navtest PDMS went 70.20 -> 57.84 (refcv8). E3 was never scored on NAVSIM.
   - Agent tokens carry about 5 % of the scene effect: AGT_ZERO costs +0.015 m S2 ADE against BEV_ZERO's +0.206 m (refcv8, PhysicalAI T1).
2. **The scene channel the planner does read is a learned feature, not a map.**
   - The `bev_wp` knockout costs A1 -23.37 PDMS (X3, T1 navtest, both seeds), yet A1's map loss saw 0 labelled windows.
   - A GT map injected into refcv8's BEV (mIoU 0.85) gave +0.0096 [-0.0213, +0.0418] m, i.e. INCONCLUSIVE-INERT, and a shuffled map did no harm (GAC 17138).
3. **Perception losses own the backbone.**
   - refcv7 trunk update shares: agent 50.1 %, box3d 35.7 %, traj 0.016 %, map 0.014 % (INHERITED, R8-WHYPOOR).
   - A1X-C one-batch telemetry at step 12,701 reads gn_aux 83.7 against gn_traj 0.76. The field meaning is UNVERIFIED.
   - In refcv9 E2 the map term took 0.39-0.81 of the trunk gradient against a design band of 0.05-0.15, and cost +7.4 mm cross-track (separated).
4. **Predicted perception never turned into the pick.**
   - On REFe C1, a vision-predicted drivable veto (VDAC-TRK) and a vision agent veto (VAGT) were both CAL-NULL (0.0 PDMS). The GT dac_nc_ttc veto ceiling is +3.825.
   - VAGT's diagnosis: single-frame velocity collapse.
   - On E3, a GT-map filter on the same fan cuts the planner's sidewalk rate from 0.1496 to 0.0184 (-0.131 [-0.179, -0.088]).

**Counter-example:** REFe P6 reaches 91.20 PDMS with no perception head. Its scene knowledge enters through a scorer trained on PDM-simulator verdicts on its own proposals (+3.79).

**Rule for refcv10:** perception is supervised where the plan reads it, and judged by what it changes in the driving score.

## Changes

| # | change | what it fixes | evidence | cost | bar (proposed) |
|---|---|---|---|---|---|
| P1 | R10-WPS: waypoint scene supervision on the `bev_wp` samples. Per waypoint of every candidate: drivable yes/no, agent-occupied at that waypoint's time yes/no, and distance to the nearest agent. Labels from NAVSIM's map and future agent boxes. | makes the 23-PDMS channel a map + agent channel; DAC -3.17, NC -1.25, TTC -3.15 vs DD v1 | X3 -23.37 (M); DD waypoint access +32 (P, Tab. 3); GT filter (M) | ~3 days build; 1 Thor arm 34-40 h | waypoint drivable AUROC >= 0.90; DAC >= +1.5 with CI-lo > 0 at both inference seeds vs A1X-C; NC, TTC not separated worse |
| P2 | R10-SCR (approved, sealed): per-term scorer trained online on PDM verdicts; with P1, its DAC/NC heads read supervised waypoint features | 10.09 regret (sample) | REFe +3.79 (M) | waits for Thor disk (offload) | as sealed |
| P3 | Waypoint-indexed agent access (`--wp-index`, built, never run) + a second frame (t-0.5 s) for agent velocity | agents ~5 % of effect; TTC blind | VAGT velocity collapse (M); T1h 0.392 -> 0.687 (M, not attributable) | build + probe | TTC >= +1.0 with CI-lo > 0; CAP-5 |
| P4 | Drop (or wire) the unread box3d slots; hold every perception loss to a fixed trunk-gradient share with R10-BEV's dose controller; add a planning-loss path into the trunk | trunk ~86 % detection-trained | as above | code | share in [0.05, 0.15] every 500 steps; no family separated worse |
| P5 | NAVSIM's own labels, audited. Today's navtrain mapping keeps vehicle / pedestrian / bicycle and ignores the rest, so static obstacles are not positives (CONFIRMED in code: `nt_common.py:60` CLASS_MAP, `nt_labels.py:75` "every other class dropped"; cones, barriers, czone signs and generic objects are never positives). No SAM3 maps in the NAVSIM line. | static obstacles in NC / DAC | label join (code) | CPU | audit before any arm |
| P6 | Backbone by measured bound: frozen DINOv3 within the 300 M budget vs A1's trunk on waypoint drivable / occupancy probes | REFe on frozen features | REFe P6 (M) | pod ~2 GPU-h | swap only past a margin fixed in advance |
| P7 | The light reaches the longitudinal decision, **labels first, inside the 08-03 ruling**. (b) Red-propagated standstill rows are labelled HOLD-now. Today "ACCELERATE" there means "departs within the look-ahead": red propagation ends 3 s before the stop does (`build_v9_labels.py:456`), so the red standstill labels split HOLD 46 % / ACCEL 43 %. (c) The unlabelled standstill tail gets a censored HOLD where the future stays <= 0.5 m/s (10,566 rows, 3,437 red-propagated). (d) On the NAVSIM line, the TL_RED goal head gets labels from OpenScene's per-lane `is_red`: today it is untrained, with 0 light-weighted rows in `v9_labels_nt_train.npz`; a reader exists, `cap_geom._light_slice`. NAVSIM has no yellow state. ⛔ (a) A light-logit -> lon input edge is NOT in this lever: the repo encodes the PI's ruling with TRAFFIC_LIGHT_* as situation outputs that may never be inputs to a goal or to selection (`refcv6_tactical.py:144-152`, `refc_v3.py:1563-1574`), and the lon posterior feeds the planner. It is a PI decision. | ACCELERATE at a red light: E3 says ACCELERATE on 50 of 96 GT TL_RED windows, and on 76.9 % of 130 standstill windows where its own TL_RED reads > 0.5 | E3 video v2 (M, T0): at standstill the lon head separates GT HOLD from ACCELERATE at AUROC 0.33, while the TL_RED goal reaches 0.84 from the same scene tokens; TRAIN standstill labels are 57.8 % ACCELERATE; `p7/` counts (M) | label build, CPU; no new input edge | proposed: red-standstill P(argmax ACCEL) <= 20 % (E3 76.9 %), standstill HOLD-vs-ACCEL AUROC >= 0.80 (T0, eval139 is UNDERPOWERED: 3 red-standstill clips), and a T1 stop-at-red / EPDMS TLC read. NAVSIM v1.1 PDMS does not score lights (`NAVSIM_PROTOCOL.md:80-107`); no family separated worse; a replicate arm |

**Perception metrics that count from now on:**
- per-waypoint drivable AUROC;
- per-candidate DAC / NC / TTC prediction against the PDM simulator;
- the share of the true-scene ceiling recovered;
- the sub-scores and the CAP rows.
Box AP and map IoU are diagnostics only.

## Seen on the E3 reel (PI remarks 12-05; T0 open loop, `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-05-e3-video-v2/`)

- **Boxes are weak in two ways, not one.**
  - Even at p >= 0.01, half of the visible front objects have no box within 2 m (recall 0.503, 590 GT over 262 frames).
  - The presence score barely ranks real boxes over false ones: median 0.085 matched vs 0.057 unmatched.
  - At the refcv8-fitted gate 0.2165 the reel drew 7.5 % of objects.
  - This supports P4 and P1 / P3, not a new box head.
- **The fine map exists and is not read.**
  - E3 trains a 0.1 / 0.25 / 0.5 m banded map head.
  - The planner reads only the 1 m `map_chan_1m` through a 576-parameter, detached, zero-init projection.
  - Same rule as above: supervise where the plan reads.
- **GT map range:**
  - The GT ground is the ego path (no LiDAR).
  - Coverage ends before 40 m in 2.1 % of eval frames, always at a clip end, and unseen cells are masked in the loss.
  - A label-source limit, not an anomaly.
- **Traffic light:** see P7. The same scene tokens carry the red (the TL_RED goal reaches AUROC 0.84 at standstill), so P7 first tries to teach the lon head to read them through corrected labels, without a new input edge.

## Zero-training measurements first

- **E-P0 (CPU):** the true-scene selection ceiling on A1's banked 149-candidate fan.
- **E-P1 (CPU):** the trunk gradient shares on A1X-C, with the telemetry fields verified.
- **E-P2 (pod ~1 GPU-h, PI go):** `--agents oracle` into A1. If it buys < 1 PDMS, the wiring is the defect.
- **E-P3 (pod ~2 GPU-h, PI go):** the frozen-backbone probe.

## Thor order (PI 12-05: refcv10 first)

A1X-C (~12-06 15:00Z) -> R10-SCR (disk) -> R10-BEV as sealed (NULL -> R10-WPS) -> R10-WPS. P3 / P4 / P5 / P7 are built in parallel on the dev box.
