# HC40 agent labels from OpenScene pickles (no-DB logs)

Same npz schema as `agentlab/label_store` (see `agentlab/LABELS_REPORT.md`) plus one new field, `seq_uniform` bool[n_tokens].
Code: `hc40_lib.py` (token builder, reuses `label_lib.sc_view/to_ego/quat_yaw`), `build_hc40.py`, `ctrl_hc40.py`, `make_manifest.py`.

## Convention
Pickle `anns` boxes are ego-local; NAVSIM global = R(pyquaternion yaw of ego2global_rotation) * local + ego xy; every observation
is then expressed in the t0 ego frame, as in `label_lib`. The future is the pickle's own 2 Hz frames i0+1..i0+10 of the SAME scene.
`seq_uniform` = all ten successors exist in the scene and each is within 25 ms of k*0.5 s. Objects are clipped to |x|<=80, |y|<=40.

## Counts (MEASURED, `MANIFEST.json`)
27 of the 40 HC40 pickles have no DB store entry; all 27 built. **18,731 tokens, 1,828,992 objects, 313.8 MB.**
`seq_uniform` True on 13,698 tokens; False on 5,033 (4,884 have fewer than 10 successor frames in their scene, 149 have a timing offset above 25 ms).

**Token set is a SUPERSET.** I used every frame token of each pickle. The authoritative HC40 calibration token list is the VDAC-TRK
frame index (`F:/vdactrk_meta/frame_index_564.json`), which I was not allowed to read (the read was denied and I did not retry). The
DB store's index-token selection is irregular on the 13 DB logs (e.g. 48 of 604 frames), so it cannot be derived from the pickles.
Select the calibration tokens by name from the npz `tokens`. The MM must do this join, and pick tokens with `seq_uniform` where scorer-aligned futures matter.

## Control C-HC40 (rule pre-committed in the `ctrl_hc40.py` docstring before the run; `ctrl_hc40.json`)
13 HC40 logs with a DB, the DB store's 1,046 tokens (28,925 objects), 774 uniform and 272 non-uniform tokens.

| arm | t0 set/cls mismatch | t0 box over 1e-5 | max t0 err | uniform tokens: mask/n_obs mismatches | fut/sc_fut/ego_fut over 1e-3 | verdict |
|---|---|---|---|---|---|---|
| lag 0 | 0 tokens | 0 | 3.0e-7 | 0 / 0 | 0 / max 3.0e-7 | **PASS** |
| lag 1 (regression, must FAIL) | 811 of 1,046 tokens | 1,649 objects | 11.08 | 994 / 416 | 17,285 (fut/sc_fut), 1,480 ego | FAIL, as required |

**C-HC40 PASS.** On the 272 non-uniform tokens the DB store is expected to differ (it follows true time, and past a scene end it
still has lidar frames the pickle lacks): 250 of them differ, mask mismatches 44,044 steps, max 73.9 m. Their t0 fields still match (0 set mismatches).
Split of those 272 by cause was not measured on the 13 logs (on the 27 no-DB logs scene end dominates: 4,884 vs 149).

## UNVERIFIED / limits
- Calibration token set (above). Scorer-metric-cache equality on these logs was not tested (no cache here); C-OBS-v2 on navtest covers the builder logic.
- Comparison used the stored float32 arrays; t0 agreement 3e-7 is far inside the 1e-5 bar.
- For non-uniform tokens `fut` follows the pickle sequence (scorer semantics), NOT true time; do not use them as true-time training targets.
