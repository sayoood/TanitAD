# HANDOFF (EvalFlyWheel E3 video v2, written 2026-12-05)
State: analysis for all six remarks is in `C:/Users/Admin/e3video_work/v2/ANALYSIS.md` (6, 1, 5 measured; 3 and 2 coded; 4 established from code/config, drawing blocked). Code fixes in `v2/code/render_r9_video.py` (top-5 camera, NMS+gate+class boxes, bilinear map, honest "1 m channels" label) and `v2/code/dump_heads_r9.py` (saves map_banded logits/unobs).
Render is RUNNING detached: `v2/render_v2.sh` (log `v2/render_v2.log`, ~2 min per episode, then reel + 720p copy; sentinel `v2/render.done`). Outputs `v2/videos/E3_ep###_*.mp4`, `E3_REEL_v2.mp4`, `E3_REEL_v2_720p_phone.mp4`, stills `v2/stills/`, `v2/RENDER_LOG.jsonl`. If the sentinel is absent, rerun `./render_v2.sh` (resumable: skips finished MP4s). Check the 720p copy < 30 MB (else raise crf), and look at one frame of ep103 for the top-5 fan and class labels.
Exact next steps (need commit headroom >= 10 GB; it was 6.3 GB; dev GPU is held, CUDA_VISIBLE_DEVICES=-1):
1. Per-frame inference for ep103 (+ep91) at 10 Hz: adapt `code/runners/dump_all.sh` with `_windows_subset.json` listing every raw row (~9 s per window, ~30 min per episode), run detached; the patched dump also stores `mapbanded_logits_{0,1,2}` for the 10 cm / 0.25 m / 0.5 m head.
2. Draw the banded head in the pred-map panel via `tanitad.eval.map_planes.planes_from_banded`; then drop the "1 m channels" caveat for that panel.
3. Remark 4's per-band MAP-2/3/4 numbers: read the E3 verdict on Thor (read only; not found under /home/nvidia/r8ns/r9e3/suite_*, those are test-suite verdicts) or the E3_READ report.
4. Remark 1: scan the full TRAIN GT set (only 61 of 4,509 files sampled) and view ~10 low-coverage frames; remark 5: confirm GT/pred frame alignment on one frame by eye.
5. Rule-Zero lever for remark 6: lon head conditioned on the TL_RED goal logit, plus standstill HOLD data (see ANALYSIS section 6 D).
Deleted (pulled copies, sources still on Thor): see `v2/deletions.log`.
