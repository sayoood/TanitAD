# INPUTS of the training-clip read (2026-12-17)

All four arms (BS_s0, BS_s1, BS4_s0, BS4_s1) trained on ONE pool. MEASURED, `C:/Users/Admin/lever3/runs/<arm>/argv.json`: `--cache-dir E:/TanitAD-scratch/lever3/cache_union`,
`--join-train C:/Users/Admin/lever3/merged/join_union.npz`, `--tracks C:/Users/Admin/lever3/merged/native_tracks_union.pt`, 3,000 steps, p_gt 0.2, dagger_p 0.5, no holdout flag.
The pool is 14,512 clips (4,512 `corpus` part + 10,000 `10k` part; `cache_union/train/manifest.jsonl`). The DAgger bank covers all 985,048 windows (`deepbank/bank/s0/PROVENANCE.json`, `e_complete_train_cover` pass).

| input the rollout reader needs | eval-141 read (banked argv) | training-clip read | exists? |
|---|---|---|---|
| per-clip cache `<--eval-cache>/eval/clips/<clip>.pt` (pool4x10, pose_grid, kin3, p10, a, steer, v) | `E:/Projects/TanitAD-artifacts/sfresh_inputs/cache` (141 clips, 2.8 GB, 20 MB/clip) | `C:/Users/Admin/deepbank/trainclip_tmp/cache` : 141 files COPIED from `cache_union/train/clips` (587 MB, md5 of every file checked against the train manifest) | yes, built by `make_inputs.py` (21 s) |
| tracks (`--tracks`) | `.../sfresh_inputs/inputs/native_tracks.pt` | `C:/Users/Admin/lever3/merged/native_tracks_union.pt` (14,653 tracks = 14,512 train + 141 eval; the arms' own `--tracks`) | yes, unchanged file |
| join (`--eval-join`) | `strat1/read/inputs/join_eval141.npz` | `C:/Users/Admin/lever3/merged/join_union.npz` = the arms' own `--join-train` (14,512 clips; the reader maps clip -> row by `J["clip"]`; the 141 chosen clips are all in it, asserted) | yes, unchanged file. NOT `join_train_rebuilt.npz` (aside_from_E/probe_scratch): that is a trigger-probe join, not the arms' |
| grid (`--eval-grid`) | `lever3/read_inputs/grid_p30.json` (141 clips, 1,271 windows) | `trainclip/grid_trainclip.json` (141 clips, 1,271 windows, sha256 cbc56e6f1f6e), written by `make_inputs.py` | yes |
| argv | `bsr|bs4r/out/t1/I10<KIND>_RR50E1P30_s<k>/argv.txt` | `trainclip/argv/<KIND>_s<k>.txt`: the same file with exactly 4 values changed (tracks, eval-cache, eval-grid, eval-join); the driver refuses any other difference | yes |
| checkpoint, reader, qmap, build, tree | unchanged | unchanged | yes |

Which clips (fixed rule, `SELECTION.json`): corpus part only (same encoder module sha 361bc287 as the eval-141 cache; the 10k part used encoder 308f36c9), ordered by sha256(clip id), first 139 with 101 frames and first 2 with 104 frames;
windows t = 35, 39, ... while t + 30 <= n_frames - 2. The window rule reproduces grid_p30.json on all 141 eval clips (checked inside `make_inputs.py`). Result: 1,271 windows, the eval count.

Nothing is missing. No multi-GB build was needed. Not built: the 10k-part variant (would need no new file, only a different `pick(part="10k")`).
Delete after the read (own temp, 587 MB, source stays on E:): `C:/Users/Admin/deepbank/trainclip_tmp/cache` (by literal path, log it).
