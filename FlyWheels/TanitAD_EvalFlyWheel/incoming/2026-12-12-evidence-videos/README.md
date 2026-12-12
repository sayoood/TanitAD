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
