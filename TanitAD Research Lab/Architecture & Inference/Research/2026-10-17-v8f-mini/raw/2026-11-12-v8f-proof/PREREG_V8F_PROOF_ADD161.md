# PREREG ADD161 — the TRAIN-split read beside the World Understanding Audit (A1 on training clips), deciding nothing for the eval card

Frozen 2026-11-29 before any training-clip state was extracted, any training label was built, or any probe was fit on them. Basis: card ADD155 section 1 (*"A TRAIN read … is BESIDE only … and decides nothing"*), row 221 (A1 under Amendment 3), coordinator 2026-11-29 (the third Phase A follow-up). Row 237, hold 165. Zero training of the model. Models RH_s0, RH_s1, RH_s2 (`rhacc10k/inputs/RH_s<k>/ckpt_last.pt`, sha256 asserted at load against `rhacc10k/inputs/INPUTS.json`, as ADD155).

## 1. Question and what it can and cannot say

Does the flagship's state carry the lead (presence, gap) beyond ego motion on clips it was TRAINED on, as it does on eval-141? A train read measures FIT, not generalisation: a variable encoded on TRAIN and not on eval says the probe-visible encoding did not transfer; one encoded on both says the eval read is not a small-corpus accident; one encoded on neither says the training signal never put it there. It decides nothing about row 221's labels.

**Training-set membership (INHERITED, `CANDIDATE_SPEC_V8F_10K_2026-11-20.md` line 134):** the models of the 10k line are trained on the union clips (14,512), which contain the 4,512-clip corpus; RH was fine-tuned from UE of that line. The train corpus here is box 2 `D:/tanitad/cache_full/train` (4,572 clips, the same encode as the eval cache: encoder module sha256 361bc287…, `local256`, pool 4 x 10). Membership of each selected clip in RH's own training draws is not re-verified.

## 2. Set (declared now)

**TRAIN-200:** the clips of `cache_full/train/manifest.jsonl` (sha256 661f5d45…) that have rows in the v9 lead file `D:/tanitad/data/v9/lead_train4572.npz` (sha256 25494fd9…), ordered by sha256 of the clip id (hex, ascending), the first 200. Frames and rows exactly as ADD155 A1 (`t >= 10`, ego history t-10..t finite). The clip list and its sha256 go into the result before any read.

## 3. States, labels, probes (frozen tools, path-only changes)

* **States:** L1 = `wm.z1` of the adapter tokens, L2 = `encoders[0](L1)`, L3 = `encoders[1](L2)`, TOK-MEAN, TOK-GRID, exactly the lines of `wua/wua_extract.py` 039181c1… (model load imported from it; no rollouts), in `wua/train/wua_train_extract.py`. Clips are copied from box 2 in chunks to a dev-box temporary folder, sha256-checked against box 2, extracted, and the copies deleted after each chunk (logged).
* **Labels:** `lead_present` and `lead_gap` per frame by `rulefc/leadspeed/leadspeed.py::token_labels` (imported unedited: valid lead, 0 <= gap <= 60 m, on the 0.2 s clock k = 2 j) from the v9 lead file. Every other target of ADD155 is absent on TRAIN (no 3D agent join exists for these clips: `b1-agent-join-3d` holds the eval split only; no traffic-light or class labels are built here) and is NaN, so `wua_a1.py` skips it (n < 50) — stated, not dropped silently.
* **Probes:** `wua/wua_a1.py` 3ca2befb… (P-LIN, ridge / logistic on [state, ego history] against [ego history], inner clip CV, 5 clip folds, clip bootstrap B 2,000) and `wua/wua_a1_perm.py` 3b194028… (19 clip derangements, rng seeds 100..118) for `lead_gap` and `lead_present`, run UNEDITED by a path-only wrapper (`wua/train/wua_train_a1.py`) that points their module paths `WORK`, `EXT`, `LAB` at `C:/Users/Admin/wua_work/train/`. TOK-GRID's PCA as in ADD155.

## 4. Rule, name (committed now)

Each (representation, variable) cell is labelled on TRAIN by row 221's rule exactly: `wua/wua_card.py::lab_enc` (all three seeds' lower bounds > 0; ENCODED-BEYOND-EGO if the mean dR^2 (dAUROC for presence) >= the bar, 0.10 for `lead_gap`, 0.05 for `lead_present`, else PARTIAL; else NOT-ENCODED) AND Amendment 3's second part (above all 19 permutation refits at every seed, else NOT-ENCODED). Amendment 3's rule applies from the start here (row 221 found c1 cannot pass as written; c1 is reported, not used to invalidate).

**Name (beside, deciding nothing):** `TRAIN-READ-AGREES` if the TRAIN label equals row 221's eval label (`wua/results/WUA_CARD.json`, the "(AM3)" suffix ignored) in all ten cells (`lead_gap` and `lead_present` x L1, L2, L3, TOK-MEAN, TOK-GRID); otherwise `TRAIN-READ-DIFFERS`, with every differing cell listed and its per-seed dR^2 on both splits. HYPOTHESIS: DIFFERS, with larger dR^2 on TRAIN (fit), possibly lead gap encoded at L1 on TRAIN. Beside: TRAIN dR^2 minus eval dR^2 per cell and seed (two separate estimates, never combined into one interval).

## 5. Controls (each must read its known value; a failing one makes the read INVALID and the name is withheld)

* **kT1 extraction identity:** the train extraction function run on eval-141's first clip (from the eval cache) reproduces ADD155's banked states of that clip (`C:/Users/Admin/wua_work/ext/WUA_RH_s<k>.npz`, L1, L2, L3, TOK-MEAN and the token grid) exactly, at every seed.
* **kT2 label equivalence:** `token_labels` on the v9 eval lead file `lead_eval139.npz` (sha256 d59e1c74…) against row 221's eval labels (`WUA_LABELS.npz`, from `join_eval141.npz`) on the same frames: presence agreement >= 0.95 and median |gap difference| <= 0.5 m where both have a gap. If it fails, the TRAIN labels are another definition: the read is reported, the name is withheld, and the comparison is not made.
* **kT3 copies:** every copied clip is sha256-equal to its box-2 file before extraction.
* ADD155's own A1 controls inside `wua_a1.py` (c2 planted variable >= 0.40, c3 noise state <= 0.02, c4 ego to speed R^2 >= 0.95; c1 reported) and the permutation alignment (draw -1 equals the A1 point value).

Tier T0 (world-model diagnostic on logged frames, never driving performance). Four families: not applicable (no rollout). Estimator: clip bootstrap answers another draw of clips; the three seeds carry training variance; inference deterministic.

## 6. Limits (stated before data)

200 clips of one corpus; linear probes (a negative is about these probes); membership in RH's training draws inherited, not verified; only the two lead variables have TRAIN labels; the label of the train split comes from the v9 lead file, whose equivalence to the eval join is what kT2 measures.
