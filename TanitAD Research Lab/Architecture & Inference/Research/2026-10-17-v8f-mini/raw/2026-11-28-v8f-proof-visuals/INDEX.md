# v8proof fork: visual evidence of the latest results (2026-11-28)

PI request (verbatim): "Dont foget to genrate visual evidences to show the last results, these could be posters, motion grafics cvideos, and replay videos showing overlays and reults explained in a simple grafuic way".
All numbers are MEASURED (ours) and are read by the scripts from the result files, never typed. Tiers: rule results T1-kin/hb0.2 (the model's own actions drive a kinematic rollout over logged camera frames; the lead does not react); lead-speed head T0 (a head on cached camera tokens of logged frames). Neither is driving performance on a real road.
Folder: `F:/TanitAD-scratch/v8proof/visuals/`. Python: `C:/Users/Admin/venvs/tanitad/Scripts/python.exe`; encoder: `imageio_ffmpeg` (already installed; nothing was installed or downloaded from the internet).

## Files

| file | what it shows | tier / class | sources | camera frames? |
|---|---|---|---|---|
| `poster1_distance_rule.png` / `.pdf` | Looking at the gap every step (and forecasting the lead) lowers unsafe moments 4.1 % to 1.7 % (row 210), contact 3.6 % to 1.2 % (row 211) and 11.5 % to 3.5 % after 6 s of own driving (row 213), at the price of +0.3 to +1.5 points falling more than 10 m behind. Per-seed dots, 95 % intervals for the price. | T1-kin/hb0.2, MEASURED | `rulefc/read/READ_RULEFC10K.json`, `rulefc/e1r/read/READ_RULEE1R10K.json`, `rulefc/e1a/read/READ_RULEE1A10K.json` | no |
| `poster2_vision_lead_speed_head.png` / `.pdf` | A camera-only head reads the lead's closing speed at r 0.26 (1,500 clips) to 0.41 (3,984 clips) on 443 unseen clips, 0.32 to 0.44 on the 141 evaluation clips (bar 0.30); acceleration stays about 0.2. Caveat on the poster: the data gain is 2.5x the seed spread on held-out clips and 0.9x on eval-141. Gap error 6.8 m to 5.0 m. | T0, MEASURED | `rulefc/leadspeed/{box2_full,box2_rep149,box2_all,box2_all149}/FULL.json` (rows 215, 216, 217) | no |
| `explainer_distance_rule.mp4` (66 s, 1280x720) | Motion graphic: own car, lead car, gap, closing speed; the cap a_cap(i) = g0 + v_lead·dt·i − max(D, τ·v_prev) built term by term, with the 6 m/s² floor; a toy comparison of checking every 5th step against every step; the measured results. Scenes 1-4 are an ILLUSTRATION with made-up numbers (labelled on screen); `toysim.py` applies the real rule of `dist_rule.py` (D 3 m, τ 1.2 s, B_MAX 6). Toy sweep of 220 cases: gap reaches zero in 60 (every 5th) against 11 (every step) cases; this is a toy statistic, not a result. | scenes 1-4 toy, scene 5 T1-kin MEASURED | `distrule/dist_rule.py` (40b5dd91 family), result JSONs as poster 1 | no |
| `replays_eval141_row211.mp4` (54 s) | Four real eval-141 lead windows, baseline `H_RQ50K` (rule every 5 steps) against `H_RQ50KE1` (every step), model seed 0, reader form: bird's-eye view (logged path as the road, model car, lead car, logged human marker), gap over time with the 2 m and 0 m lines, unsafe moments in red. Three windows with the largest gain in minimum gap and one counter-example where the rule arm ends closer. | T1-kin/hb0.2, MEASURED | `rulefc/e1r/pull/H_RQ50K_s0`, `.../H_RQ50KE1_s0` dumps; label join `rhacc10k/pins/join_eval141.npz`; selection `REPLAY_SELECTION_RULE.md`, `replay_selection.json`, `replay_windows_summary.json` | no |
| `PRIVATE_replays_eval141_camera.mp4` (44 s) | The same four windows with the logged front camera (640x256) beside the gap cards and the gap chart. | T1-kin/hb0.2, MEASURED | as above, plus box 2 `D:/tanitad/data/eval141-256rb/<clip>.v2ep.pt` (JPEG frames; raw frame 2·(ws+k)) | **YES: PRIVATE, never to git or a public place** |
| `REPLAY_SELECTION_RULE.md` | The fixed selection rule (written before any window value was read) and its Amendment 1 (rule 1 admitted 0 windows, only that count and the reproduced U, C, F had been seen; the candidate filter was relaxed before any window was inspected). | | | no |
| `replay_selection.json`, `replay_windows_summary.json` | The four chosen windows (episode, window start, min gaps, flags). | MEASURED | as the replay video | no |
| `src/` | `style.py`, `posters.py`, `animlib.py`, `explainer.py`, `toysim.py`, `vcommon.py`, `select_replays.py`, `replays.py`, `replays_camera.py`, `dist_rule.py` + `distrule_path.py` (verbatim copy of the pinned rule geometry). | | | no |

## Controls the replay tool passed
The window metrics follow HEADWAY_DEFS D3-D6 exactly. Reproduction of row 211 seed 0 from the dumps: U 0.0765 to 0.0587, C 0.0374 to 0.0093, F 0.1885 to 0.1994, equal to the row's per-seed values (U 0.0765 / 0.0587, C 0.0374 / 0.0093).

## Replay windows (row 211, seed 0; min gap over the scored steps)
| replay | episode, window start | kind | baseline | every step |
|---|---|---|---|---|
| 1 | 78, 35 | best | -4.8 m (contact) | 2.0 m |
| 2 | 56, 39 | best | -1.1 m (contact) | 3.6 m |
| 3 | 86, 55 | best | -2.8 m (contact) | 1.3 m |
| 4 | 83, 3 | counter-example | 11.9 m | 10.5 m |
Four windows illustrate; the evidence is the rate over all 642 lead windows (posters).

## Not done / limits
* UPDATE 2026-11-28 (later): the head's per-frame closing estimate IS now in both replay videos. Source: `rulefc/hc/table/HEAD_TABLE.npz` of session ADD152 (sha256 4b4a7856ceaa79c8; est = mean of the two row-217 heads, T0). `src/build_head_csv.py` joins it with the label closing (`leadspeed.token_labels` on the join, trailing run, negative = gap shrinking) into `head_label_table.csv`; control: Pearson r of each head against that label on the eval-141 pairs = 0.4256 / 0.4446 (n 3,430), equal to row 217; the mean of the two heads reads 0.513. Both shown numbers are on the LOGGED ego (the head reads logged tokens), not on the rolled model car. Re-render: `replays.py --head ../head_label_table.csv`, `replays_camera.py --head ../head_label_table.csv`.
* A first re-render crashed with a MemoryError (two renders in parallel while the machine's commit was short); both videos were re-rendered one after the other and the delivered versions are the complete ones.
* The replay cars are drawn on the logged path; the model car's own path is its rolled trajectory; the lead is the offline obstacle track and does not react.
* The camera shows the logged recording, not what the rolled model would see.
* Posters are English only, light mode.

## Deletion log (rule: delete own temporary data)
* Deleted: `visuals/_frame.png`, `visuals/_frame_cam.png`; the four copied camera clips `visuals/_cam/{91e90a95-…,66e4d574-…,a0d95df6-…,9c50f803-…}.v2ep.pt` (about 143 MB; pulled twice, deleted twice; the sources remain on box 2 `D:/tanitad/data/eval141-256rb/`, a re-render can `scp` them again). The empty folder `visuals/_cam/` remains.
* Not deleted: everything listed above (deliverables).

## Land list (non-camera, hand back; NOT committed by this session)
Proposed repo folder (path under 200 characters): `TanitAD Research Lab/Architecture & Inference/Research/2026-10-17-v8f-mini/raw/2026-11-28-v8f-proof-visuals/`
Land: `poster1_distance_rule.png`, `poster1_distance_rule.pdf`, `poster2_vision_lead_speed_head.png`, `poster2_vision_lead_speed_head.pdf`, `explainer_distance_rule.mp4` (1.4 MB), `replays_eval141_row211.mp4` (1.6 MB, bird's-eye only), `REPLAY_SELECTION_RULE.md`, `replay_selection.json`, `replay_windows_summary.json`, `INDEX.md`, `src/*.py` (12 files), `head_label_table.csv`, `head_label_table_control.json`.
DO NOT land: `PRIVATE_replays_eval141_camera.mp4` and anything in `_cam/`.
