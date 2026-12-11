# PREREG_V8F_LEVER3_V2 Amendment 3: the read inputs, named by content

**Frozen 2026-11-28 23:07Z (11-29 local time), before any bank, mint, training or rollout of this experiment.** Card of record: `PREREG_V8F_LEVER3_V2.md` (707c5225...), with Amendment 1 (64df96e4...) and Amendment 2 (1b6af165...).

## Why
Section 5 of the card says every read uses the eval cache of the fork's RH rollouts of row 206, named by its sha256 in an amendment frozen before any rollout. This is that amendment. It also names the other read inputs, so the beside read `D3K - RH (pod)` compares like with like.

## Where row 206 read from
* Row 206 (card ADD140) ran on box 2, with "the same tree, pins, eval cache and safe mode as card ADD139".
* The run command of card ADD139 (`rhacc10k/box2_dry.out`, in the repo) names four inputs:
  * `--eval-cache D:/tanitad/cache`
  * `--tracks D:/tanitad/cache/native_tracks.pt`
  * `--eval-grid D:/tanitad/rhacc10k/pins/eval_grid_windows.json`
  * `--eval-join D:/tanitad/rhacc10k/pins/join_eval141.npz`

## The inputs this card reads with (MEASURED 2026-11-28/29, read-only on box 2)

| input | dev-box path (the reads use this) | sha256 | box 2 |
|---|---|---|---|
| eval cache `manifest.jsonl` | `E:/Projects/TanitAD-artifacts/sfresh_inputs/cache/eval/manifest.jsonl` | `78631f832d73afdb2d68794bdad1d3649f694d528565486fcb2ef60afaff202d` | equal |
| eval cache `meta.json` | `.../cache/eval/meta.json` | `e7144a583d02ea3657984ee2ccce60d8a7af8e5967cac36280286b6e278daab8` | equal |
| eval cache, 141 clip files | `.../cache/eval/clips/*.pt` | clip digest `48113048e70c0ab5723e7f81e3d81b691dff18d7146bf3b67ef8f8701848905f` | 141 of 141 equal |
| tracks | `E:/Projects/TanitAD-artifacts/sfresh_inputs/inputs/native_tracks.pt` | `1db431f112b1bd7c426073c43c7df5fc75b2a032736c1e2020f02ffb118669e7` | equal |
| eval grid | `F:/TanitAD-scratch/strat1/read/inputs/eval_grid_windows.json` | `659c3b65e364ea5de87a4e17d076eba5645df95cdcf39d8abc08caab1b2d594c` | equal |
| eval join | `F:/TanitAD-scratch/strat1/read/inputs/join_eval141.npz` | `f0ea722f59c1a4d8ba81ce7f9b204dd3a28950fc1c16778f63c2962786e5206a` | equal |
| pre-roll grid (1,271 windows, 30 steps) | `F:/TanitAD-scratch/rollhist/lever3/read_inputs/grid_p30.json` (copied from box 2's `rhacc10k/pins`) | `0a59f173b88c77ad3c1710f52d3fe391592375f48b88c0bc8328b76b29811adc` | equal |

* **How the clips were checked** (`build/eval_cache_identity.py`, record `build/EVAL_CACHE_IDENTITY.json`, verdict PASS):
  * Every dev-box clip's size and md5 equal its manifest row.
  * Planted arm: a row with one md5 digit changed is flagged.
  * Every clip's sha256 equals box 2's `Get-FileHash` value (`build/box2_eval_hashes.txt`).
  * The clip digest is the sha256 over the sorted lines `"<clip> <sha256>\n"`.
* **The encode of this eval cache:** the `meta.json` above names `encoder_module_sha256 361bc287...`, the dev-box encode. It is the same encode as the corpus part of the training cache. The 10k part of the training cache is the pod encode `308f36c9...` (card section 2, the mixed encode). This amendment changes nothing in training.

## The rule
* ⛔ Every rollout of this card passes exactly these seven inputs.
* Before the first rollout, the read package re-hashes them and refuses on any difference.
* Everything else in the card and its amendments is unchanged.
