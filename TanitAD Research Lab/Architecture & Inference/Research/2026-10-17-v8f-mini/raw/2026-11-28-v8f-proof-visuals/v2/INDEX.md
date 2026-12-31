# v8proof fork: visual evidence pack 2 (2026-12-05)

Second pack, after `F:/TanitAD-scratch/v8proof/visuals/INDEX.md` (pack 1). Style, palette and helpers follow pack 1 (`style.py`, `animlib.py`, the poster helpers).
All numbers are MEASURED (ours) and are read by the scripts from the result files, never typed. Tiers: T0 = a diagnostic on logged camera frames; T1-kin/hb0.2 = the model's own actions drive a kinematic rollout over logged frames and the lead car does not react. Neither tier is driving performance on a real road. Intervals are 95 % paired bootstraps (clip-cluster for row 253, episode-cluster for the T1-kin rows).
Folder: `F:/TanitAD-scratch/v8proof/visuals/v2/`. Python: `C:/Users/Admin/venvs/tanitad/Scripts/python.exe`; encoder: `imageio_ffmpeg`. Nothing was installed or downloaded. CPU only.

## Files

| file | what it shows | tier / class | sources | camera frames? |
|---|---|---|---|---|
| `poster3_encoder_distance.png` / `.pdf` | Training the camera encoder with a distance loss makes the lead's distance at 30 to 60 m readable. Per encoder seed (E1 seeds 0, 1, 2) and read seed (0, 1): gain in read R² over the frozen encoder E0 with 95 % intervals (+0.255 to +0.323, all lower bounds above 0); the EP control (shuffled labels) reads +0.000 and -0.011; the names as read (ENCODED for E1 seeds 0 and 2, WITHHELD for E0, E1 seed 1 and EP); the f1 forgetting check (ego-speed change for E1: no forgetting; EP forgets, as a control). Status stated on the poster: row 253 verdict UNDECIDED, note N1 reads N1-REPLICATES. | T0, MEASURED | `C:/Users/Admin/v8proof_runs/add175/RESULT_ADD175.json` (row 253), `.../add175/n1/RESULT_ADD175_N1.json` (note N1); cards `F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD175.md`, `PREREG_V8F_PROOF_ADD175_N1.md` | no |
| `poster4_world_understanding.png` / `.pdf` | What the model knows: grid of 8 variables by L1 / L2 / L3 / encoder tokens, each cell ENCODED, PARTIAL or NOT. Known: lead present, lead gap under 30 m, nearest agent position (L1 and tokens). Not known: lead gap from 30 m out, lead closing speed, relative acceleration, 2 s gap change. Strip below: planner reads the lead's image cells (USED); imagined lead gap WRONG-SIGN, COPIES, BLIND. | T0, MEASURED | `F:/TanitAD-scratch/v8proof/wua/results/WUA_CARD.json` (A1, A1_tlin, A2 to A5), `wua/add164/results/RESULT_ADD164.json` (lead gap by distance), summary `wua/WORLD_UNDERSTANDING_CARD_SUMMARY.md` | no |
| `explainer_encoder_distance.mp4` (42 s, 1280x720, 20 fps) | Motion graphic of poster 3: a frozen encoder cannot read the distance (measured R² -0.018 and -0.022), fine-tune with a distance loss, three encoder seeds with their measured gains and names, the forgetting check, the stated status (UNDECIDED, N1-REPLICATES). Scenes 1 and 2 are an ILLUSTRATION (cars drawn, recipe schematic; labelled on screen); scenes 3 to 5 are read from the N1 result file. | scenes 1-2 illustration, 3-5 T0 MEASURED | `RESULT_ADD175_N1.json` | no |
| `achievements_board.png` | One page, one tile per positive result with its tier: the distance rule (rows 210, 211, 213), the vision lead-speed head (rows 215 to 217), world understanding (rows 221 to 247), the encoder distance result (row 253 and N1). Each tile names a limit. | T1-kin/hb0.2 (tile 1), T0 (tiles 2 to 4), MEASURED | `rulefc/read/READ_RULEFC10K.json`, `rulefc/e1r/read/READ_RULEE1R10K.json`, `rulefc/e1a/read/READ_RULEE1A10K.json`, `rulefc/leadspeed/{box2_full,box2_rep149,box2_all,box2_all149}/FULL.json`, the wua files above, the ADD175 files above | no |
| `src/` | `pcommon.py`, `poster3.py`, `poster4.py`, `explainer_enc.py`, `board.py`, plus copies of pack 1's `style.py` and `animlib.py`. Re-render: run each script with the venv python from `v2/`. | | | no |

## Reading the numbers (all from the files)
* Row 253 / N1: gain over E0, E1 seeds 0, 1, 2 at read seeds 0 and 1: +0.256 / +0.255, +0.323 / +0.323, +0.290 / +0.309 (intervals on the poster). EP: +0.000 [-0.012, +0.011], -0.011 [-0.035, +0.012]. Ego-speed change for E1: +0.010, +0.017, -0.004 (intervals contain 0, forgets: no); EP -0.089 (forgets: yes, the control).
* Row 253's verdict stays UNDECIDED (the file's `verdict.outcome`); N1 reads N1-REPLICATES (`N1.reading`).
* Board tile 3 shows "4 of 8": variables read ENCODED at L1 on poster 4's grid (lead present, lead gap under 30 m, nearest agent, 2nd agent).

## Not done / limits
* Poster 4 uses the labels of the result files as written (`ENCODED-BEYOND-EGO` shown as ENCODED, `INVALID (uncontrolled)` never shown; the closing speed, relative acceleration and gap-change rows come from the linear temporal probe `A1_tlin`, whose labels are NOT-ENCODED). Ego speed is not a row: the summary lists it as encoded by construction and the JSON holds no A1 cell for it.
* The row 253 intervals are clip bootstraps and answer "another draw of clips"; the three encoder seeds speak for training variance.
* The encoder-distance read is a T0 perception diagnostic on 292 clips of the 30 to 60 m bin; no driving model was trained.
* No camera frames appear in this pack, so no `PRIVATE_` file exists in it.
* Posters are English only, light mode.

## Deletion log (rule: delete own temporary data)
* Deleted (own, created this session): `v2/src/snap.py` (3 KB, a frame-preview helper), `v2/src/__pycache__/` (a few KB of bytecode), scratchpad `snap_v2.png` (about 0.3 MB). Nothing else was created outside `v2/`.

## Land list (non-camera, hand back; NOT committed by this session)
Proposed repo folder (path under 200 characters): `TanitAD Research Lab/Architecture & Inference/Research/2026-10-17-v8f-mini/raw/2026-12-05-v8f-proof-visuals-2/`
Land: `poster3_encoder_distance.png`, `poster3_encoder_distance.pdf`, `poster4_world_understanding.png`, `poster4_world_understanding.pdf`, `explainer_encoder_distance.mp4` (0.66 MB), `achievements_board.png`, `INDEX.md`, `src/*.py` (7 files).
DO NOT land: nothing in this pack carries camera pixels, so the do-not-land list is empty. Pack 1's `PRIVATE_replays_eval141_camera.mp4` and `_cam/` stay on the do-not-land list of pack 1.
