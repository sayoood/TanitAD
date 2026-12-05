# L7-NS-4 Stage B build plan (2026-12-05). BUILT, NOT RUN. NO GPU, NO FIT, NO READ.

Card: `PREREG_L7NS4_TRAINHEAD.md` (seal 0eacfe75..., unchanged; no bar, outcome or rule touched). Tip `483d691d`. Code: `code/l7ns4b_*.py`, `code/build_argv_b.py`; tests `tests/` (TESTS.md). Evidence classes: MEASURED (this build), ESTIMATED, UNVERIFIED.

## 1. `score_dec` module list (card sec. 15 item 3; for the Stage B amendment)
A1 = `core.decoder` of `ckpt_ema_12478.pt` (md5 0dcb5056... re-verified on the dev-box copy). The list below is MEASURED from the checkpoint's 188 decoder keys (pickle metadata read, then the real weights loaded strictly on Thor CPU). `refc.py` at the tip:

| copied (trainable, init from A1) | file:line | shape in A1 |
|---|---|---|
| `traj_proj` | 1796, used 2873 | Linear 16 -> 384 |
| `time_mlp` (the control path; never `time_embed`) | 2021, used 2874 | build_time_mlp(384) |
| `layers.0..3` = CrossAttnLayer: `cross`, `cross_agent` + `agent_gate`, `bev_wp` (+ gate), `film`, `mlp`, norms | 1804, forward 1605-1632; BEV sampler `refc_bev_coupling.py:157` | d 384, ff 1536, BEV d_bev 96, n_points 8 |
| `r8_mod.proj.0..3` (per-candidate phi, 17 -> 768) | 2520; `refcv8_conditioning.py:376` | 17-wide phi |
| `adaln.0..3` (A1 runs F4) | 2133; `refcv6_diffusion.py:268` | Mish -> Linear 384 -> 768 |

**13,827,880 parameters (MEASURED).** NOT copied (they emit the fan or sit upstream of the cached `kv`/`cond`): `conf_head`, `offset_head`, `control_head`, `cascade.*`, `feat_proj`, `cond_proj`, `ctx_to_cond`, `tgt_*`, `ego_to_cond`, `r8_rc_to_cond`, `r8_sel`, `r8_sub`. Absent in A1 and asserted absent: `wp_index`, `box_gate`, `bev_wp.offset_head`. Emitting pass = the last sampler `_decode_ctrl` call (cascade + adaln branch, 2883-2927); its q is tapped after the last layer's adaln (2907-2908).
**Two findings that change the build:** (1) A1's cascade does `q = q.detach()` after every layer (2919): a literal copy gives layers 0-2, traj_proj, time_mlp, r8_mod 0-2 and adaln 0-2 **exactly zero** gradient. `score_dec` does not detach (forward values unchanged); the gate carries a mutation arm that re-adds it and must go RED. (2) fp32 rounding alone gives 3 ulp = 1.1e-5 once |q| ~ 57 (MEASURED on the rig), so the card's absolute 1e-5 for C-STEP0 is tight if A1's q is large; the reader reports `max_abs_q` and `rel` beside the absolute bar (judged as sealed). A1's own q scale is UNVERIFIED until the 200-token fixture.

## 2. Scene-tensor cache (`l7ns4b_cache.py`)
Per token, all from the SAME forward as the fan and q (so labels, fan and cache are one object; the cache pass is the fan/q/mask dump with a `Capture` hook on `_decode_ctrl`, recording the last full-width call):

| field | shape | store | bytes |
|---|---|---|---|
| kv (`feat_proj(fmap)`, 416 positions) | 416 x 384 | fp16 | 319,488 |
| cond (final conditioning) | 384 | fp32 | 1,536 |
| agents (`agent_embed`, 300 slots) + pad | 300 x 384, 300 | fp16, u8 | 230,700 |
| bev (96 x 120 x 64, GRID_DEFAULT) | | fp16 | 1,474,560 |
| top-32: phi 17, emitted fan x 8x2, idx, X32 (Stage A's 407 columns), t | | fp32 | ~56,500 |

**~2.08 MB/token (ESTIMATED from shapes; basis: MEASURED key shapes)**: 20,000 bank tokens ~41.6 GB, 4,178 sample tokens ~8.7 GB, navtest 24,292 token-seeds ~50.5 GB. fp16 for the three large tensors is a choice (halves the bill). Top-32 only: the decoder has no candidate-candidate interaction (source comment `refc.py:2787-2791`; subset scoring equals the full set within 1e-6, MEASURED on the toy `score_dec`). A separate all-fp32 **step-0 fixture** (200 bank tokens, all 149 candidates, + `x_in149`, `q_ref149`, `phi149`; ~0.8 GB) serves C-STEP0, judged through A1's own 117 + 32 split passes (`ScoreDec.forward_split`). Which pass serves what (C-PASS): one stream over the cache trains the 5 fold models + the full model of every arm in the run; `oof_all` reads each token once for every (arm, step). The fold models read only their 4 folds; the held-out sample and navtest each need their own cache pass (scene tensors are seed-independent; only x32/phi/idx/X32/t differ per inference seed).
**Device rule (K5):** labels were built on dev-box fans, so the 5,000 existing tokens' cache must be re-run on the dev box and must reproduce the banked fan bit-exactly (C-FAN) before it is used. New tokens' fan, labels and cache come from one pass on one device.

## 3. The 600-log label pipeline (card sec. 5, unchanged)
(1) `pick_trainbank.py` (rule unchanged, seed 1; 878 eligible logs, 600 drawn x 25 = 15,000 tokens). (2) A1 fan + q + masks + cache dump (GPU; the Stage A `fan_dump_mask.py` + `Capture`). (3) NAVSIM metric cache + PDM scoring per candidate (`fan_headroom.py score`, CPU). Frames: card item 5 (Thor v2ep copy after E3, or a PI-gated download).

## 4. Estimates (ESTIMATED unless marked; none is a bar)
| step | GPU-h | CPU-h | disk | basis |
|---|---|---|---|---|
| cache pass, 5,000 bank + 4,178 sample, dev box 4060 | ~1.3 (+<=0.3 hook/IO) | - | 17 + 9 GB | MEASURED 0.511 s/token (card sec. 14) |
| new 15,000 tokens: fan+q+cache, A5000 | ~1.0 | label ~19 | 31 GB | MEASURED 0.25 s/token; CPU rates MEASURED (card sec. 5) |
| training, s0red (12 models) + s1 (6) | ~0.5-1.0 | ~0 | ckpts ~5.6 GB | FLOPs: ~13.8 GFLOP/token fwd+bwd/model (bev 1x1 conv + K/V of kv/agents dominate), ~1.2 TFLOP per stream step, ~0.15 s/step at ~8 TFLOP/s; 7,500 steps; **UNVERIFIED until the G-LIVE smoke measures s/step** |
| OOF passes | ~0.3 | - | - | forward only, IO-bound (~41 GB per read of the cache) |
| A-SUB refit on the 20,000-token nested folds (attribution (c)) | - | ~5 | - | ~4x Stage A's fits (card sec. 14: ~3 CPU-h for 5,000) |
| held-out sample passes | ~0.4 | - | in 8.7 GB | |
| **Stage B total** | **~3.5-4.5** | **~25** | **~85-95 GB incl. checkpoints** | the card's cached route said ~10-14 incl. navtest; navtest (~1.7 GPU-h, +~50 GB cache) comes after B-PASS |

## 5. Where each step can run (the MM decides)
**Disk is the binding constraint on the dev box:** today C: 18 GB, E: 4.0 GB, F: 6.8 GB free (df, 2026-12-05): none holds the ~50 GB cache; Thor has 34 GB free and is busy with A1X-C. The cache must sit beside the trainer (16 MB of random reads per step). Options: the shared A5000 pod if its volume holds ~90 GB (check by the pod's own method, not `df`); shrink (sample/navtest scene tensors shared across the two inference seeds ~-25 GB; bev int8 ~-0.7 MB/token, a numerics choice needing its own control); or the on-the-fly route (card ~20-33 GPU-h). Dev-box GPU: cache pass for the 5,000 existing tokens (device rule) under the shared lock. Pod A5000: new 15,000 tokens, training, OOF. CPU: labels, A refit. Never Thor's GPU during A1X-C.

## 6. Launch gate
Profiles `l7ns4-b-s0red` (B-s0 + B-RED, one shared pass) and `l7ns4-b-s1` in `l7ns4b_gate.py`, importing `l7ns4_gate.py`'s machinery; `launch_gate.py` untouched. Checks: ARGV, G-HYG, G-DVB (levers read back from the built optimiser groups, head, dropout rate, warm-up, stream length, decoder heads), G-LIVE (+3 mutations), G-CLOCK (+cache token order), G-EVAL, G-CKPT, G-PASS (= C-PASS), G-SUITE; each with a regression arm. `selftest` against the tip's `launch_gate.py` passes (ZZL7NS4BGATE-IMPORT-OK).

## 7. Choices the card does not fix (for the MM; none moves a bar)
1. `score_dec` forward has NO inter-layer detach (1, above). 2. Cache stores top-32 only, fp16 for kv/agents/bev, fp32 step-0 fixture. 3. One run trains B-s0 and B-RED together (card sec. 13 profile `b-s0red`); B-ID and B-UNTR are read-time arms of B-s0's models (identity pick; step-0 state), not runs. 4. Warm-up (200 steps, linear) applies to both parameter groups. 5. Stream: seeded permutation per epoch, batches of 8 (last short); a fold model steps on the batch tokens outside its fold (so its sub-batch is smaller than 8), the full model on all; the lr schedule follows the stream step. 6. Candidate dropout: per-candidate Bernoulli keep 0.5 over the 32, >= 1 survivor (best rank restored), mask drawn for the whole stream batch; the dropped candidates stay in the forward but carry zero loss weight (gradient EXACTLY 0.0, tested). 7. Head input = Stage A's 407-column matrix with the q block replaced by `score_dec`'s q (block found by content); z-score statistics from the fitting rows' step-0 features. 8. `n_heads` 8 is the source default, not recoverable from the checkpoint: a declared lever (`--dec-heads 8`), judged by C-STEP0 (UNVERIFIED for A1). 9. cv5m: step 0 excluded from selection (used for C-UNTR), steps {625,...,7500} x m; the "epoch" key of `l7ns4_stats.select_cell` carries the step. 10. B-NULL vs B-ADVERSE when (d) fails together with (a)-(c): listed order, `d_also_fails` reported. 11. Fold rule for the extended bank = rank in sampled order mod 5 (tested: the first 200 logs keep L7-NS-3's folds). 12. Sample/navtest caches are one per inference seed. 13. `l7ns4b_read.py` has the pure bars/controls/outcome table; the `main` that loads Stage B run directories is NOT written (cache locations are the MM's placement decision). 14. `main`/`prepare_b` of the trainer are verified in parts only (needs the real bank + Stage A kit): UNVERIFIED end to end.
