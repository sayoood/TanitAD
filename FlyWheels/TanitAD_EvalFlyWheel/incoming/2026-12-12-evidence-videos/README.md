# Evidence videos on NavSim navtest (2026-12-12, MM 4a3d05; asked by the PI 2026-12-12)

Two reels of 4:26 each, rendered on the CPU from BANKED plans and per-token scores. Nothing was re-rolled or re-scored.

| reel | arms on screen | full navtest PDMS x100 (mean of 2 inference seeds) |
|---|---|---|
| planner progress | A1X-C (orange), A0 = theta_DEC (magenta), refcv8 as trained (grey) | 84.06 / 70.15 / 57.84 |
| BEV path test | A1 (orange), the same A1 with its 4 `bev_wp` gates at zero (magenta), model-free prior (grey) | 83.28 / 59.91 / 58.66 |

* **Clips:** the rule of 2026-10-21 (`../2026-10-21-refcv8-wiseft/videos_navtest/README.md` sec. 1): every navtest log with a contiguous run of at least 40 scenes. Six logs qualify and all six are shown. The rule is older than A1, A1X-C and the knockout. 276 scenes = 2.3 % of navtest, not a representative sample.
* **Clip means (orange minus magenta):** progress +3.9, +36.3, +0.9, +6.8, +5.1, +26.4 (pooled +12.1; full set +13.9). BEV path +3.0, +50.8, +38.6, +58.9, +9.6, +70.2 (pooled +36.4; full set +23.4): the six clips OVERSTATE the BEV effect, the card says both.
* **Scene counts:** in clip 1 A1X-C is lower than A0 in 45 of 58 scenes by small amounts; the frame prints that count and the count of differences above 0.1.
* **Checks:** per-token score means equal MODEL_REGISTRY (asserted at load to 1e-3); plan tokens == score tokens (12,146, asserted); projection, rigs and frames are the 2026-10-21 kit's, unchanged; output packet counts equal the sum of the parts.
* **Tier:** NAVSIM v1.1 PDMS, non-reactive OPEN loop (T1-family). Not closed loop. One training seed per model; A1X-C's sealed outcome is BAND.
* **Files:** the MP4s hold nuPlan camera frames and stay out of git: dev box `C:/Users/Admin/evidence_video/out/` (sha256 in `MANIFEST.json`). Phone copies (720p) were sent to the PI on 2026-12-12.
* Reproduce: `python -I code/means.py`, then `python -I code/ev_driver.py`; needs `nv_render.py`, `nv_select.py`, `r8v_geom.py` of the 2026-10-21 kit beside the code.

## 2026-12-21: R10-H hierarchy reel (asked by the PI: "an evidence video with all extracted information from the newest version and its hierarchy")

One more reel of 4:26, same rule, same six clips (276 scenes), rendered on the CPU from banked plans and scores. Nothing was re-rolled.

| reel | arms on screen | full navtest PDMS x100 (mean of 2 inference seeds) |
|---|---|---|
| R10-H hierarchy | R10-H s0 EMA 21,837 (orange), A1X-C EMA 21,837 (magenta), model-free prior (grey) | 83.75 / 84.05 / 58.66 |

* **Pair:** R10-H and A1X-C are the Thor-rolled, Thor-scored pair of `D-R10S3H-NAVTEST-READ-1` (`../2026-12-13-r10s3-thor-read/results/navtest_r10s3h_s0_2026-12-20/`). Their per-token means equal that verdict exactly (asserted at load to 1e-3; `data/means.json` keys `R10H`, `A1XC_T`). The older `A1XC` key is the pod read (84.06).
* **What the hierarchy shows per scene:** STRATEGIC = the route command (an input; the NavSim bridge exports no strategic output). TACTICAL = R10-H's goal point at 4 s, the seam field `tgp_xy`, drawn as a cyan diamond on the camera and BEV panes. OPERATIVE = R10-H's plan, its 4 s end and its distance to the goal.
* **Goal-point check (`code/tgp_check.py`, `data/tgp_check.json`):** all 276 clip scenes carry a valid goal point (12,146 / 12,146 over navtest), and the seam's `tgp_xy` equals the bridge row's `diag.r10_tgp_mu` on all 276 (0 mismatches). Plan end to goal: median 1.46 m, p90 3.12 m, max 5.99 m.
* **Clip means (R10-H minus A1X-C):** -0.0, -0.6, +0.1, -2.3, -2.3, -2.3 (pooled -1.1; full set -0.3).
* **Cards quote:** the mechanism read (`D-R10S3-MECH-READ-1`: goal shuffled -21.5 / -20.7, true 4 s position +1.3 / +1.2, navtrain sample), the navtest sub-scores, the four families and the failed scene-type guard. Tier: open loop, one training seed; not the HIER-1 verdict (that needs R10-F).
* **Files:** `TanitAD_navtest_R10H_hierarchy_1080p.mp4` (71.3 MB) and `_720p.mp4` (15.1 MB) on the dev box, sha256 in `MANIFEST.json`; the 720p copy was sent to the PI on 2026-12-21. Reproduce: `python -I code/means.py`, then `python -I code/ev_driver.py HIER`.

### 2026-12-21 (later): the strategic and tactical outputs added (PI go: "Yes, run it")

The NavSim bridge does not export R10-H's strategic or manoeuvre outputs, so they were extracted by ONE short diagnostic GPU pass on Thor
(`code/thor/r10h_hierx_roll.sh` + `code/thor/r10h_hierx.py`): R10-H s0 EMA 21,837, the sealed navtest roll's exact bridge argv, restricted to the
276 clip scenes, through a wrapper that installs `r10_s3_tgpseam` unchanged and adds a forward hook copying `g_str`, `r8_logp_lat3` and
`r8_logp_lon6` into each row's diag. Kit GPU protocol (flock, no GPU app, no python, no trainer), checkpoint md5 checked; 132 s of GPU
(08:25-08:27Z), Thor idle again after. Not a sealed read and not a new result.

* **Faithfulness check (`code/hierx_extract.py`, `data/hierx_check.json`):** at both inference seeds the re-rolled plans (knots and poses) and
  goal points equal the sealed roll's rows for all 276 scenes, max abs difference 0.0; posteriors sum to 1 within 2e-4.
* **Strategic (white star):** `g_str` = (cos b, sin b, tanh(d / 100 m)) for the ego position 10 s ahead (`refcv10_str.py`), decoded as
  d = 100 atanh(g2). On the clips: median 56 m, range 31 to 104 m.
* **Tactical:** the refcv8 posteriors the planner consumes, lateral (LANE_KEEP, TURN_L, TURN_R) and longitudinal (FOLLOW, CRUISE, BRAKE_TO,
  CREEP, HOLD, ACCELERATE). Arg-max over the clips: lane keep 226, turn right 35, turn left 15; cruise 183, brake 87, accelerate 6.
* The per-scene values (`data/hierx_local.json`) and the scene list hold NavSim tokens and stay on the dev box; Thor keeps the rows under
  `nt/thor_read/r10s3h_s0/hierx/`.
