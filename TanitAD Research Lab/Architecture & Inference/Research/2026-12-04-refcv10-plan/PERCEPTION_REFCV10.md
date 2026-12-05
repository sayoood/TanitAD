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
| P5 | NAVSIM's own labels, audited. Today's navtrain mapping keeps vehicle / pedestrian / bicycle and ignores the rest, so static obstacles are not positives (TO CONFIRM). No SAM3 maps in the NAVSIM line. | static obstacles in NC / DAC | label join (code) | CPU | audit before any arm |
| P6 | Backbone by measured bound: frozen DINOv3 within the 300 M budget vs A1's trunk on waypoint drivable / occupancy probes | REFe on frozen features | REFe P6 (M) | pod ~2 GPU-h | swap only past a margin fixed in advance |

**Perception metrics that count from now on:**
- per-waypoint drivable AUROC;
- per-candidate DAC / NC / TTC prediction against the PDM simulator;
- the share of the true-scene ceiling recovered;
- the sub-scores and the CAP rows.
Box AP and map IoU are diagnostics only.

## Zero-training measurements first

- **E-P0 (CPU):** the true-scene selection ceiling on A1's banked 149-candidate fan.
- **E-P1 (CPU):** the trunk gradient shares on A1X-C, with the telemetry fields verified.
- **E-P2 (pod ~1 GPU-h, PI go):** `--agents oracle` into A1. If it buys < 1 PDMS, the wiring is the defect.
- **E-P3 (pod ~2 GPU-h, PI go):** the frozen-backbone probe.

## Thor order (PI 12-05: refcv10 first)

A1X-C (~12-06 15:00Z) -> R10-SCR (disk) -> R10-BEV as sealed (NULL -> R10-WPS) -> R10-WPS. P3 / P4 / P5 are built in parallel on the dev box.
