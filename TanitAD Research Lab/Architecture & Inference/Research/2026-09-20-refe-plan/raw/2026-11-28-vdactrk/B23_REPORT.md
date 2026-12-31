# B2 / B3 report: `vdt_dump.py` and the B5 contract (PREREG_VDAC_TRK; MM-assigned 2026-11-29)

CPU only, no download, no git write. Source dir: `E:/Projects/TanitAD-artifacts/vdactrk/build/b23/raw/2026-11-28-vdactrk/`. Backup of the pre-edit files: `build/b23/before_b2/` (delete once landed and verified).

## Headline (needs the MM)
**`vdt_dump.py` did NOT emit B5's contract as built.** It writes per-log npz files holding `sdf__<head>` and `logit__<head>` fields (plus `logits`, `pick`, `props8`), but `vdt_read.py` reads one npz holding `s_plan`, `k_ship` and `dk_HT_s0 / dk_HT_s1 / dk_HT_SHUF` ([N,64] metres). Nothing in the tree turned the first into the second, so the d_k step was unbuilt.
I added it to `vdt_dump.py`: `assemble(dump_dir, trk, out)` and the CLI mode `--assemble DIR --trk-glob "<trk parts>" --assemble-out nt.npz [--hc40]`. It reads the tracker parts of `trk_dump_c1.py` (`token, origin, trk_xyh`), rotates the tracked states into the t0 rear-axle frame (`to_ego_frame`), and computes d_k with the existing `min_sdf_tracked`.

**Open gap (not built, needs a decision):** the HC40 dump needs tracked states for C1's proposals on the 40 HC40 logs. `trk_dump_c1.py` covers navtest tokens only (it reads the navtest metric cache), and `sh_label.py` (B4's labeller) writes sub-scores but no tracked xyh (grep of the x150 copy for `xyh|savez|trk_` returns nothing). `assemble --hc40` accepts tracker parts in the same format, but a producer for HC40 does not exist. Without it `dk_HT_s0_flip` and the calibration d_k cannot be made.

## What changed (`vdt_dump.py`)
- New: `HEAD_KEY` (`s0 -> HT_s0`, `s1 -> HT_s1`, `shuf -> HT_SHUF`), `load_trk`, `assemble`, and the `--assemble / --assemble-out / --trk-glob / --hc40` flags in `main()`.
- navtest output keys are exactly `token, s_plan (float32 [N,64,6]), k_ship (int64), dk_HT_*` (float32 [N,64]). `--hc40` adds `dk_HT_s0_flip` (the s0 field flipped with `torch.flip(sdf, dims=[2])`), `props8 [N,64,8,3]` and `log [N]`.
- A dumped token with no tracker record is a hard failure (never skipped); non-finite values are refused; output bytes are deterministic (`save_npz_det`).
- Files were converted from CRLF to LF.

## Tests (`test_vdt_dump.py`)
- New `test_assemble_matches_the_reader_contract`: writes per-log dumps through the dumper's own writer (`V.run_heads` + `V.save_npz_det`, the same key set `main()` writes) for three real `DrivableAuxHead` heads, writes tracker parts in `trk_dump_c1.py`'s format (in a different token order), assembles, loads the result with `vdt_read.load_dump`, and asserts the key set equals the reader's docstring contract, shapes and dtypes, d_k equal to a direct `min_sdf_tracked`, the reader's own `veto_pick` runs on it, byte determinism, a missing-tracker-token refusal, and the HC40 extras.
- Whole-file pytest count: see "Result" below (PENDING until the log line is read).

## Result
PENDING: log `E:/Projects/TanitAD-artifacts/vdactrk/build/b1/logs/suite1/test_vdt_dump.log` (rc in `test_vdt_dump.rc`). The chain gates on 5.5 GB free commit and the box was at 1.5 to 4 GB.

## Not covered (unchanged from the build)
Integration of the planner on real tokens (needs a real head, the frames and the GPU lock): the first real dump runs `vdt_dump.py --require-bit-identical`, then `--assemble`. Command shapes are in the module docstring.
