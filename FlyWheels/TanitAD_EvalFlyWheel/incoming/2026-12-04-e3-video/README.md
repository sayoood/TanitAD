# refcv9 (E3) evidence video — what it shows, from which tensor, and how to re-render (EvalFlyWheel, 2026-12-04)

**TIER STAMP (on every frame): OPEN-LOOP, logged frames — not closed-loop driving.** The car in the video is the *logged* car; the model does not drive it. Each panel is a per-window model
inference (CPU re-forward of `model_ema.pt`) on the logged camera frames. No action-closed (T1) rollout panel exists in this video, so none is stamped T1.

## Model
* `refcv9 E3 (K2DC02)`, EMA, step 73,280. Thor `/home/nvidia/r8ns/r9e3/runs/r9e3-K2DC02/model_ema.pt` (404,048,337 B), **sha256 `1cb94f07244b90c515b97c05458fa5856bf8111bb3478ee923fb98b02790ed21`** (Thor == dev-box copy, both `sha256sum`).
  `config.json` sha256 `53963e5a63e5f8c553e5688b9ae8bdcc0818870cd8f1498003a301463d702243` (copy in `raw/E3_config.json`). Dev-box copy: `C:/Users/Admin/e3video_work/pull/`.
* **Built exactly as the eval loader builds it** (`tanitad.eval.refcv7_loader.build_model`, train() replayed, `strict=True`; the same call the E3 battery roll makes): **0 missing / 0 unexpected keys, 100,805,668 parameters == the trainer's own
  `param_breakdown.total`** (`raw/LOADER_CHECK.json`; pinned by `code/test_r9v_loader_build.py`). The refcv9 staging proxy of `run_battery_r9_e2.install_staging` is installed as in the roll child (`keys.json.r9_stage_census`).
* Code tree = git commit `10f780de90ba` (the E3 read tree's commit): `stack/`, `taniteval/`, and the FlyWheel packages the roll needs, exported to `C:/Users/Admin/e3video_work/work/tree` (see Re-render).

## Episodes and the rule (written BEFORE any render: `EPISODE_RULE.md`, sha256 `82c10049…`)
Source table: the scored E3 read's per-window dump (Thor `E3_READ/E3_R9_pf/dump_s0`, seed 0, GPU, pulled to `pull/E3_R9_pf/`; used ONLY to pick episodes, for GT/labels/fed-nav, and as a control).
Per-episode ADE 0.5–2 s over all 139 eval episodes (median 0.305 m): 2 lowest, 2 nearest the median, 2 highest, the largest ego-frame lateral displacement at 6 s (TURN), the largest GT deceleration over 6 s (STOP).

| role | episode (short clip idx) | read ADE 0.5-2 s (Thor GPU) | this video's CPU re-forward ADE | windows |
|---|---|---|---|---|
| LOW | 91 | 0.078 | 0.083 | 34 |
| LOW | 102 | 0.087 | 0.087 | 34 |
| MEDIAN | 0 | 0.305 | 0.288 | 35 |
| MEDIAN | 122 | 0.305 | 0.293 | 34 |
| HIGH | 136 | 1.564 | 1.601 | 34 |
| HIGH | 100 | 0.669 | 0.648 | 34 |
| TURN | 60 | 0.424 | 0.405 | 35 |
| STOP | 103 | 0.571 | 0.572 | 34 |

⚠ One implementation fix before any render (logged here, the rule text is unchanged): the first run of `pick_episodes_r9.py` computed TURN from the WORLD-frame `gt_future_ext` (lateral 238 m at 6 s is impossible); the rule says ego frame, so the
displacement is now rotated into the ego frame at t0 (pick changed ep 9 → ep 60). No render existed at that point. Picks: `raw/PICKS_E3.json`.

## Panels, and the tensor behind each (all per snapshot = one window every 5th stacked row = **2 Hz**; the video is 10 fps; the snapshot is HELD and re-expressed in the current ego frame with the logged poses; its age is printed)
1. **Camera (1280x520, cylindrical frame, 1.25x)**: fan = `out_anchor_traj [149,8,2]` (the candidate bank the scorer ranks), colour = `out_sel_score [149]` (indigo low → yellow high); **SELECTED (bold orange) = `out_traj [8,2]`** (the plan the read scores;
   equal to fan row `out_sel_idx`, max abs diff 0.0 m); **GT future (green dashed)** = the logged poses of the next 6 s; GT agents (blue) = obstacle.offline footprints (B1 3-D join, z=0 plane); predicted boxes (amber) = box head
   (`perception.box_slots` presence/`box3d`, p ≥ **0.266** = the E3 read's own box3d P=R detection gate `refcv8_det_presence_gates_train.json`; the head's presence is **below 0.5** in 6 of 8 episodes (per-episode max 0.19–0.75), so 0.5 would hide it); magenta ring = predicted geometric goal point `out_goal_point_tac`.
2. **BEV (640x520, current ego frame, x forward up)**: predicted map = `perception.map_chan_1m [5,100,60]` (drivable p blue, lane p white, sidewalk p green, unobserved dark; drv_sdf channel is emitted but not drawn), inverse-warped from the snapshot frame to the current frame;
   GT boxes (blue) vs predicted boxes (amber), ego box, fan + selected + GT future, goal point. 20/40/60/80 m rings.
3. **Tactical panel**: `tacv6_lat_logits` / `tacv6_lon_logits` softmax (8 + 8 classes) with argmax and the GT label (v8 eval labels `lat_v7`/`lon_v7`, green triangle; "unlabelled" where none); top-6 of the 22 goal tokens = sigmoid(`tacv6_goal_logits`);
   the FED nav token (per-frame v9, as the E3 read feeds it) beside the clip-level token (not fed); goal point; selected candidate index and score. STRATEGIC = off (`--no-strategic`; paused family, never a pass).
4. **Maps (row 2)**: predicted map alone, next to the GT map (SAM3 v3 `cart_frac`, this raw frame, 0.5 m) for the same extent.
5. **HUD**: speed (logged pose clock), **model target speed** (= mean speed over the first second of the selected plan, `|plan(1.0 s)|/1 s`; derived by this tool, the model has no scalar "target speed" output we read), fed road-type speed ceiling (extras `v_max_ms`),
   **selected-path displacement error** ADE 0.5–2 s / 0.5–6 s and error at 2 s / 6 s of the held snapshot vs the logged future (constant within a hold; "n/a" when the clip ends before the GT window), plan-vs-actual-now residual (plan position at the snapshot's age vs the logged pose),
   speed plot (logged green, plan-implied orange dots), per-snapshot ADE strip, checkpoint id + sha prefix, episode id, frame/time, tier stamp.

## Controls that make the numbers admissible (`raw/R9V_CHECK.json`, `RENDER_LOG.jsonl`)
* **Window identity / pose clock**: every captured window's fed `v0` equals the Thor roll's `v0` (max abs diff **0.0**, 274 windows, 8 episodes).
* **Fed nav parity**: the model-call token and `r8_nav` equal the Thor E3 roll's sidecar on every window (0 failures of 274; **76 windows where the per-frame token differs from the clip token**, so the check discriminates the feeds; aggregate PASS). Per-episode `keys.json` parity reads INCONCLUSIVE where an episode has no such window (91, 60, 103).
* **Sampler draw**: the diffusion decoder samples, so this CPU forward is another draw from the Thor GPU roll: selected plan differs from the Thor-banked plan by 0.15–1.18 m (mean per slot, 8 episodes), selected index equal on 62–100 % of windows, tactical argmax equal on 97–100 %;
  per-episode ADE agrees within 0.04 m (table). **Every number on screen is this CPU draw's**, never mixed with the Thor plan.
* The selected candidate is chosen by the model's selector, not by `argmax(out_sel_score)` alone (argmax equals the selection on 41–100 % of windows by episode): the selected path need not be the brightest fan line.

## Gaps (reported, not omitted)
* **No 0.25 m map class raster**: the refcv9 forward does not emit `map_hires_logits` (perception carries the banded head's 1 m channels); crosswalk / arrow / edge / hatch classes are therefore not drawn (the GT map shows them).
* **2 Hz, not per-frame inference**: CPU costs ≈ 9 s/window (ESTIMATED ≈ 30 min per 200-frame episode for every frame; GPU was off limits). Between snapshots the plan is held and re-framed; nothing is interpolated or invented; the first 9 and last ~4 raw frames show "no plan window".
* **GT tactical *goal-token* labels are not joined** (lat/lon GT labels are); the goal panel has no GT marker.
* **Box classes are not drawn** (10-class head; no name table read); box presence is uncalibrated (see above). The BEV amber boxes in HIGH-ADE episodes 136 / 100 are numerous (21–25 slots ≥ 0.266 per window).
* **Ep 136 has no GT map** (known: clips 92 and 136 lack a SAM3 file); the GT-map panel says so.
* **No T1 (action-closed) rollout panel**; strategic family off.
* Per-episode `keys.json` of the dumps hold paths to Thor config files; no clip UUIDs are stored in the package (`_windows_subset.json`, which does, is not copied).
* Tests: `code/test_r8v_geom.py`, `test_r8v_data.py` (unchanged refcv8 toolchain) + new `test_r9v_loader_build.py`: **28 pass, 1 FAIL** — `test_r8v_feed_parity.py::test_c_install_feed_is_the_pf_battery_wiring` asserts the tanitad import path contains the retired refcv8 launch-tree name `Lfb47a58376` (`C:/lgs/…`, not on this box); unmodified file, fails only on that path-name assertion (`raw/pytest/`).

## Files
`code/` adapted toolchain (`dump_heads_r9.py` NEW from dump_heads_r8; `r9v_data.py`, `render_r9_video.py`, `render_all_r9.py`, `make_reel_r9.py`, `pick_episodes_r9.py`, `r9v_check.py`, `r9v_loader_check.py`, `r9v_remap_devbox.json`, `test_r9v_loader_build.py` NEW; the `*_r8*.py` files are the refcv8 originals, unmodified),
`code/runners/` the shell drivers actually used, `raw/` (picks, checks, per-episode `keys.json`, config), `stills/` (one PNG per episode at the fresh frame of its worst-ADE snapshot, chosen by the number), `RENDER_LOG.jsonl`, `HANDOFF.md`.
Videos: `C:/Users/Admin/e3video_work/videos/` (`E3_ep###_<ROLE>.mp4`, `E3_REEL.mp4`, 1920x1080, 10 fps, H.264 CRF 18).

## Re-render (CPU only, never the GPU, one process at a time, free commit ≥ 5.5 GB)
```
# 1. code tree (once): git -C C:/Users/Admin/tanitad-push archive 10f780de90ba stack/tanitad stack/scripts stack/ops/r9e2_read stack/ops/r9e3_read stack/ops/r9e1_read taniteval \
#      FlyWheels/TanitAD_EvalFlyWheel/incoming/{2026-09-28-refcv7-standard-tests/battery/code,2026-10-15-refcv8-milestone-battery/code,2026-10-20-refcv8-perframe-final/code,2026-10-20-refcv8-nav-feed-fix,2026-11-03-refcv9-camblind} | tar -x -C <tree>
# 2. inputs: pull/{model_ema.pt,config.json}, pull/E3_R9_pf/{battery_summary.json,roll_s0.json,dump_s0/} (scp from Thor, read only)
# 3. heads dump per episode (~7 min each):  code/runners/dump_all.sh   (-> work/heads_r9/ep<N>/heads_ep<NNN>.npz)
# 4. render:  code/runners/render_run.sh   then   python make_reel_r9.py --picks raw/PICKS_E3.json --videos-dir <videos> --out <videos>/E3_REEL.mp4
```
env for all python: `PYTHONPATH=<tree>/stack;<tree>/taniteval`, `CUDA_VISIBLE_DEVICES=-1`, `OMP_NUM_THREADS=4`, `PYTHONIOENCODING=utf-8`, `R8_NO_POSE_SYNC` UNSET (the E3 read ran on the pose-sync clock), python `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -X utf8`.
