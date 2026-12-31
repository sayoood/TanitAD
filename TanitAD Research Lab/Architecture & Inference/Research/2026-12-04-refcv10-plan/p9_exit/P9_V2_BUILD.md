# P9-EXIT-V2 build record (2026-12-06)

Rule: `PREREG_P9_EXIT_V2.md`, sealed sha256 **2bbd670b8d7a0f26420178f60908607d90d78c90c7d662b3066e5d5859939efc**, written BEFORE any v2 output (v1 `PREREG_P9_EXIT.md` stays sealed, untouched).
Builder `build_exit_nav_labels_v2.py` (refuses on a seal or base-md5 mismatch). Tests `stack/tests/test_p9_exit_labels_v2.py`: **15 passed** (CPU, CUDA hidden, 505 s).
All numbers below: MEASURED, `exit_v2_label_counts.json` and `exit_v2_eval_set_census.json` (this folder). No clip id is in any staged file.

## Bars of PREREG section 4, PASS / MISS

| bar | result | value |
|---|---|---|
| V1 rows outside (CoT rows UNION event intervals) identical | **PASS** | 0 changed rows, train4572 and eval139 |
| V2 base md5, seal, reproducible patch | **PASS** | both base md5s verified; eval139 rebuilt twice: md5 and content equal; seal verifies |
| V3 section 3 count ranges | **MISS (1 item)** | `changed_old_follow_share` train 0.4504, eval139 0.2157, expected 0.55 to 0.85. Every other range holds (below) |
| V4 EXIT without an interval / without an event | **PASS** | 0 and 0, both splits |
| V5 independent naive reference equals builder | **PASS** | every clip of train4572 (909,651 rows) and eval139 (27,664 rows) |
| V6 superset of v1 agree rows | **PASS** | 1,966 / 1,966 (train), 39 / 39 (eval139) are the same EXIT side in v2 |
| V7 mutation arms RED | **PASS** | 8 of 8 RED: PATH_FIRST, PRE_S, MIN_RUN_ROWS, W_MATCH_S, ANGLE_MIN_DEG, EXIT_WINS_OVER_TURN, VERIFY_MD5, EVAL_TURN_EXCLUSION; plus seal tamper refused |
| **X1** R event-clip rate >= 60 % AND >= 70 clips | **MISS** | rate 70 / 128 = **0.547** (L 11 / 20 = 0.55); clips 70 (just meets 70) |
| **X2** >= 90 % of events have the whole pre-roll inside the clip | **MISS** | **0.419** (36 of 86 events start at row 0, 50 within 20 rows) |
| C eval set n | see below | E-B 239 event clips (nominal pass of n >= 40); E-A 0 |

Train4572 counts (V3 in range except the one miss): event clips R 70 (50 to 110), L 11 (9 to 20); 86 events; 6,786 run rows + 840 pre-roll rows; **7,626 tokens changed**
(L 985, R 6,641; v1 changed 1,966); 3,489 weight-0 rows (3,449 disagree, 40 undetermined = 0.68 % of CoT rows); conflict 0; 323 rows overwrite an opposite-side TURN.
Eval139: 2 event clips (R), 102 tokens changed (83 run + 19 pre-roll), 188 weight-0 rows, 4 of 6 CoT clips have no event.
CoT-row agree share: R 0.388 (v1 0.315), L 0.519 (v1 0.461). Clip-mode ceiling (side-correct run anywhere in the clip): R 77 / 128 = 0.602, L 11 / 20: so no window can lift the R rate above ~0.60.

## Reading (Rule Zero: the next lever is named, and part of it was run)

* **The CoT exit bit is a weak gate even path-first.** X1 MISSES by 5 points and the ceiling is 60 %: 51 of 128 R CoT clips never leave their heading by 15 deg for 1 s anywhere in the clip (they pass an exit). Those rows stay FOLLOW with weight 0. Path-first rejects them, as designed (the passes-an-exit clip is the first deliberate-regression arm).
* **The approach is not fully feedable.** 36 of 86 events already have their departure inside the first 50 m at the clip start, so no pre-roll exists for them; the clip window starts mid-approach. Pre-roll rows 840, ~9.8 per event, not 20. That is structural, not a rule defect, and the rule is not edited.
* **NAMED NEXT ARM on X1 MISS: EXIT-GEOM** (own prereg, not written here): R-EXIT-2P on the train split, path-only, turn-excluded, CoT gate dropped, with a SHAPE test that separates an exit from a bend. Reason it needs the shape test, MEASURED on the outside clips: path-only R-EXIT-2P fires on **239 of 470 clips (50.9 %)**, far too many to be exits (most are bends). In parallel, the predicted geometric goal point (the deployable form) stays the preferred route.
* **Cheapest arm that can run now on the existing patch:** EXIT-V2-ON vs EXIT-V2-OFF (+ replicate) per v1 section 6B, EXIT fed on the 7,626 changed rows of train4572 and read on E-B; it is allowed to run (X1 MISS does not forbid it, it names the lever that follows a null) but needs the wiring hops below and the PI's GPU go.

## The exit eval set (Q3)

Held and outside train4572 + eval139 (`exit_v2_eval_set_census.json`, digests only): ego logs 18,099 clips (4,800 flat + 18,987 zip, union 22,810); CoT records **18** (4,729 total); front-wide pixels 8 (+462 in the r0 sample).
**Pixels AND ego AND outside: 470 clips** (469 NVIDIA train, 1 test). 
* **E-A (CoT-confirmed R-EXIT-2): 0 clips.** Of the 8 CoT + pixel + ego clips none carries a text-level exit token (an upper-bound screen without the builder's gates, `diagnostics.E_A_text_level_screen`). The CoT-confirmed eval set outside train is EMPTY; the 18-clip CoT ceiling cannot reach n = 20 in any case.
* **E-B (path-only R-EXIT-2P): 239 event clips, 295 events, from 470 clips (yield 0.5085)**; 48 clips have 2 or more events; turn exclusion dropped at least one run in 289 clips. Theta reproduction control: 20 train clips, 3,980 rows, max abs difference 0.0 deg, NaN pattern equal (PASS).
* **Power:** n = 239 passes the sealed n >= 40 bar (power 0.89 at the assumed effect and SD). **Caveat, flagged and not hidden:** a 50.9 % yield means E-B is mostly bends, not exits. A read on it tests whether a model FOLLOWS a supplied EXIT command at a path departure (exit-reach), never that the departures are semantically exits; the prereg says so. The decision on E-B needs the shape test above before it is quoted as an "exit" result.
* **Download: none needed for these 470** (pixels held: `r0/camera_front_wide` 500 clips, 6.68 GB; front-wide store 4,719 clips, 61.66 GB). To go beyond 470 the 17,629 ego-only outside clips need front-wide pixels: ESTIMATED 13.1 MB per clip (`du` / clips of the local store), about 17,629 x 13.1 MB = 230 GB for all of them, source PhysicalAI-AV `camera_front_wide_120fov` on HF, chunk granularity UNVERIFIED. NOT downloaded; needs the PI's go. At E-B's raw yield 0.51 about 80 clips would give n = 40 before any shape test; a shape test lowers the yield, so the count needed is larger.

## Notes for the wiring (named, NOT built; the trainer, launch_gate and loaders are owned by another agent)

Updated from v1 `HANDOFF.md`. Hops 1, 2, 4 unchanged from v1 (nav vocab 3 -> 5 in `R8_V9_NAV_TO_NAV_CMD` / `refb.NAV_COMMANDS` / `nav_emb`; non-zero init of rows 3, 4; G-DVB entry, G-LIVE non-zero gradient on rows 3, 4 with a zero control, G-EVAL twin, a patch-ignored regression arm).
3'. Patch consumption: loader reads `nav_exit_token` (never `_ttime`) from `exit_nav_patch_v2_train4572.npz`, aligned by row index, checking `base_npz_md5`, `row_k_sha256`, `clip_n_rows_sha256`, `prereg_sha256` (= 2bbd670b...). EXIT now covers rows OUTSIDE the VLM window and the run end, so the token is a per-row input for ~7.6k rows; `nav_exit_loss_w` zero rows (3,489) must be masked in the nav loss only.
5'. Eval twin: `exit_eval_outside_v2.npz` rows sit on the grid `0.24 + 0.1 j`, not the cache clock; it has only EXIT ids (no base token). The 470 clips need pixel encode (r0 mp4s are held) and a disjointness check against the DSCALE10K 10k manifest for any arm trained on that union (UNVERIFIED, manifest is pod-side). The exit-reach measure (v1 section 5) must be implemented in the T1 instrument; it does not exist yet.
6. Nav args for EXIT rows (`v9_labels.NAV_INPUT_FIELDS`) remain an open design point.
