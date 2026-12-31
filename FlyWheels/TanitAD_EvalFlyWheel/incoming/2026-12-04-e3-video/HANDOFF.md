# HANDOFF — refcv9 E3 evidence video (EvalFlyWheel, 2026-12-04). Status: DONE; nothing is running; nothing staged in git (MM lands).

**Deliverable manifest (all on this dev box; nothing exists only on Thor)**
| artifact | where |
|---|---|
| reel (8 episodes + cards, 202.8 s -> see RENDER_LOG; 1920x1080 10 fps H.264) | `C:/Users/Admin/e3video_work/videos/E3_REEL.mp4` (111.9 MB) — only copy |
| per-episode MP4s (91 LOW, 102 LOW, 0 MEDIAN, 122 MEDIAN, 136 HIGH, 100 HIGH, 60 TURN, 103 STOP) | `C:/Users/Admin/e3video_work/videos/E3_ep###_<ROLE>.mp4` — only copy; re-creatable from heads (below) |
| package (code, README, rule, picks, checks, stills, RENDER_LOG.jsonl, logs, this file) | `C:/Users/Admin/e3video_work/package/` (0.5 MB, text + 8 PNG) — to be landed by the MM |
| checkpoint copy + config (sha256 1cb94f07…, 53963e5a…) | `C:/Users/Admin/e3video_work/pull/{model_ema.pt,config.json}`; source Thor `/home/nvidia/r8ns/r9e3/runs/r9e3-K2DC02/` |
| Thor E3 read dump subset used (30 MB) | `C:/Users/Admin/e3video_work/pull/E3_R9_pf/`; source Thor `E3_READ/E3_R9_pf/` |
| heads dumps (111 MB; the CPU forward outputs: fan, map, boxes, tactical) — re-render inputs | `C:/Users/Admin/e3video_work/work/heads_r9/ep<N>/` (also holds `_windows_subset.json` with clip UUIDs: never bank it) |
| code tree export (commit 10f780de90ba, 371 MB) | `C:/Users/Admin/e3video_work/work/tree` (re-creatable, command in README) |

**INTEGRATION (headline for the MM):** land `package/code/` + `README.md` + `EPISODE_RULE.md` + `raw/` + `stills/` + `RENDER_LOG.jsonl` under a new FlyWheels/TanitAD_EvalFlyWheel/incoming/<date>-refcv9-e3-video/ package. The MP4s (214 MB) are not for git; bank them (HF private / the PI's share) if they must outlive this disk.
One test of the unmodified refcv8 toolchain fails only on a retired-path assertion (README, Gaps); the new loader test passes.

**Retained inputs (kept because a re-render needs them; delete when no longer needed):** `work/tree` 371 MB, `work/heads_r9` 111 MB, `pull` 416 MB (checkpoint 404 MB, re-pullable from Thor; the ckpt is the stated keep). C: use of this job ≈ 1.1 GB (cap 8 GB).
**Next step if the PI wants more:** per-frame (10 Hz) inference = ≈ 30 min CPU per episode, or ≈ 1–2 min on the GPU under the dev-box lock (ESTIMATED): run `dump_heads_r9.py --device cuda --feed perframe_full` with a window list at every row instead of every 5th (needs a modified window list; `restrict_windows` reads `s2_windows.json`).

## Deletions (own temporary data; literal paths; none held the only copy)
  | `C:/Users/Admin/e3video_work/work/pt_tmp` | 12737 B |
  | `C:/Users/Admin/e3video_work/work/pt_tmp2` | 261 B |
  | `C:/Users/Admin/e3video_work/work/pt_tmp3` | 12998 B |
  | `C:/Users/Admin/e3video_work/work/t91.mp4` | 860371 B |
  | `C:/Users/Admin/e3video_work/work/test91.png` | 560969 B |
  | `C:/Users/Admin/e3video_work/work/smoke.log` | 3978 B |
  | `C:/Users/Admin/e3video_work/work/render1.log` | 100 B |
  | `C:/Users/Admin/e3video_work/work/render2.log` | 1231 B |
  | `C:/Users/Admin/e3video_work/work/run_battery_r9_e2.py` | 21615 B |
  | `C:/Users/Admin/e3video_work/videos/_reel_parts` | 368517 B |
Also removed mid-job (re-rendered afterwards with final code): first-pass MP4s/stills/RENDER_LOG and a pre-final reel (own outputs, superseded).
Never touched: the Claude scratchpad, the GPU lock, Thor (read-only: ls/cat/sha256sum/scp pulls of the checkpoint, config, battery_summary/roll_s0 json and dump_s0 — 30 MB).
