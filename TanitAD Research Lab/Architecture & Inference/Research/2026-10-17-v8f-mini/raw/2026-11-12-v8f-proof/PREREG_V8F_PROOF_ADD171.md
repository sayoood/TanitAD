# PREREG — card ADD171: a trained lead-distance read (B2-style) on frozen DINOv3 tokens, mid (30 to 60 m) and far (60 m and over)

Allocation (coordinator, 2026-12-01): card ADD171, row 248, hold 177. The PI's go, as the coordinator relayed it: "B2 trained distance read" (2026-12-01, chosen over the front tele camera, which is not part of this card).
Tier T0 (a read of frozen-encoder tokens on logged frames; never driving performance). Family LONGITUDINAL only (section 8). Zero training of the encoder or of any driving model: the only thing trained is the read itself.

## 1. Question

Rows 241 to 247 found the lead gap ENCODED-BEYOND-EGO under 30 m and nowhere from 30 m out, for every LINEAR read of the frozen DINOv3 ViT-L/16 tokens: the deployed frame, the native-resolution crop, pooled and unpooled, and with 146 clips of power on the mid bin (row 247). A negative from a linear probe is not a negative about learnability. Does a TRAINED, nonlinear read of the same frozen tokens recover the lead's distance beyond ego from 30 m out?

## 2. Inputs, labels and what deploys

* **Labels (training and scoring only, never inputs):** `lead_gap`, built from `obstacle.offline` and ego (the label layer; privileged signals are allowed there). POOL-MID: ADD164's pool400 release (sha 803ed7d6…); EVAL-FAR: eval-141 (sha 72f63e5e…).
* **Rows:** POOL-MID = ADD164's pool400 rows at 30 to 60 m (146 clips, 4,179 rows); EVAL-FAR = eval-141 at 60 m and over (25 clips, 570 rows). Built by ADD170's `crop170.py --rows`, unedited.
* **Arms (the read's input):**

| arm | tokens | what deploys | added inference cost |
|---|---|---|---|
| `MID-DEP-8x20` (primary, mid) | the deployed frame's cached 8 x 20 tokens (box-2 `cache_full/train`, md5 against the train manifest) | the deployed frame, as stage B receives it | the read only: a 1024 to 64 projection of 160 tokens (about 10.5 MFLOP), pooling and at most 500 trees of 15 leaves (ESTIMATED, negligible) |
| `MID-CROP-8x20` | the native-resolution centre crop's 8 x 20 tokens (ADD170's geometry) | a crop: vision only and admissible | one more frozen ViT-L/16 forward on a 256 x 640 crop (640 patches): about 0.39 TFLOP per frame (ESTIMATED as 2 x 304 M params x 640 tokens); dev-box CPU 3.09 s per frame (MEASURED, ADD169); Thor not measured |
| `FAR-DEP-8x20` (primary, far) | the deployed frame's 8 x 20 tokens from the eval cache | the deployed frame | the read only |
| `FAR-CROP-16x40` | the crop's unpooled 16 x 40 tokens | a crop | as MID-CROP |

* **Inference is vision only.** The trained read takes tokens alone. EGO enters only the selectivity statistic, through its ridge (wua_a1.oof_ridge), so that the bar asks whether the tokens add to ego state, as in ADD169 and ADD170. A vision-only read (the same regressor on tokens alone, no EGO anywhere) is reported beside every arm and decides nothing.
* The crop and DEP token files are re-created by ADD170's `crop170.py` (unedited) into `C:/Users/Admin/wua_work/add170/` (its earlier copy is gone); the re-created files' sha256 are compared with ADD170's banked `CROP.json` and `PULL.json`, beside.

## 3. The read (fixed here; tuned on nothing but synthetic arrays)

Tool `wua/add171/train171.py`. Outer folds: `wua_a1.fold_of` (5, clip-disjoint). For each outer fold and seed:
1. **Token features (label-free):** PCA to 64 components fitted on up to 200,000 token vectors of that fold's TRAINING rows (drawn at rng = seed; sklearn randomized, random_state 0); each channel z-scored on the training rows' tokens; each row pooled as [mean, max, min over tokens] = 192 features.
2. **EGO baseline inside the fold:** the EGO ridge; training-row residuals are inner out-of-fold (the ridge refitted on the other training folds), the test fold gets the ridge fitted on all training rows.
3. **The trained read:** sklearn HistGradientBoostingRegressor (learning rate 0.05, 15 leaves, 40 rows per leaf, l2 1.0, max_features 0.5, random_state = seed) on the 192 features, trained on the EGO ridge's residual. Its tree count (1 to 500) is chosen on an inner validation split of 20 % of the TRAINING fold's clips (rng 1 + seed). The outer test fold is never seen by any choice.
4. **Prediction** = EGO ridge + read.

Seeds 0 and 1 (H-ESTIM-SEED-1): each seed changes the token-PCA sample, the inner validation split and the trees' feature sampling, so the two seeds are two training runs, not one run read twice.

Design history, before any label: a neural attention-pooling head was tried first on synthetic arrays only. On a planted-cue toy (3,000 rows, oracle dR² about 0.11), it read +0.01 to +0.02 against +0.138 for a ridge, because it overfitted before it found the cue. The boosted-tree read recovered +0.114 and +0.111 (seeds 0 and 1) and read about 0 on a null label. The head is not used.

**EGO-only read** (beside the EGO ridge): the same regressor and recipe on EGO alone, seeds 0 and 1.

## 4. Statistics

`wua_a1.r2_stats` with `wua_a1.boot_w` (clip bootstrap, B 2,000), per arm:
* **dR²** = R² of (EGO ridge + read) minus R² of the EGO ridge, per seed, with its 95 % interval.
* **paired against the EGO-only read**, per seed: R² of (EGO ridge + read) minus R² of the EGO-only read.
* **Permutation:** 19 within-bin clip derangements (rng 100 to 118; `probe169.derange_rows`, unedited), each clip's rows in t order taking the deranged clip's labels in t order, cyclically; the whole pipeline (EGO ridge and read, seed 0) is rerun on each draw.
* The intervals resample clips with the models fixed: they answer the episode question only. The two seeds answer the training-run question.

## 5. Names (committed, every outcome accepted)

Per arm `A` in {MID-DEP-8x20, MID-CROP-8x20, FAR-DEP-8x20, FAR-CROP-16x40}:

* **`B2-A-ENCODED`:** for BOTH seeds, dR² has its lower bound above 0, dR² ≥ 0.10 and exceeds all 19 permutation draws; and for both seeds, the paired read minus the EGO-only read has its lower bound above 0.
* **`B2-A-PARTIAL`:** the same, with dR² below 0.10 for at least one seed.
* **`B2-A-NOT`:** otherwise.
* **`B2-A-INSTRUMENT-LIMITED`:** in place of the above, when the arm's planted control fails (section 6).

The deployed-frame arms are primary: they are what deploys. The crop arms are the second named read per bin and carry the inference cost in section 2.

## 6. Controls

**Withhold every name if they fail:** kL (each arm's label sha256 equals ADD164's src_sha256 and its row count equals ADD164's); kR (each arm's EGO ridge R² equals ADD164's `RESULT_A1_s0.json` L1 lead_gap cell within 1e-6); kM (146 of 146 pulled DEP files md5-equal to the train manifest); kA (the crop encoder's deployed-geometry re-encode against the pulled DEP 4 x 10 tokens, median cosine above the 1 s-shifted median; crop170 `--ka`, unedited).

**Withhold that arm's name if they fail:**
* **kX:** the linear PCA256 + EGO ridge read on the arm's tokens reproduces the banked cell within 0.01: ADD170 POOL-MID CROP-8x20 (+0.0115), POOL-MID DEP-8x20 (−0.1485), EVAL-FAR CROP-16x40 (+0.0922); ADD169 EVAL-FAR DEP-8x20 (−0.024).
* **c1:** labels deranged across clips at rng 7, the whole pipeline at seed 0: must read NOT-ENCODED.
* **shuffled:** labels permuted across rows at rng 5: must read NOT-ENCODED.

**Name the arm INSTRUMENT-LIMITED if it fails:**
* **planted:** label = lead_gap + 0.5 x sd(lead_gap) x s, where s is label-free: the z-scored maximum over tokens of each row's projection on the arm's second principal token direction (rng 11). The read must recover dR² ≥ 0.10 with its lower bound above 0. This checks that a localised token cue of that size is recoverable by this pipeline at this arm's n. It does not check every cue a lead could leave.

**Beside, deciding nothing:** the EGO-only read against the EGO ridge; seed 0 minus seed 1 (paired); the vision-only read; the tree counts; the re-created token files' sha256 against ADD170's.

## 7. Next lever, committed

* **A DEP arm ENCODED or PARTIAL:** the deployed tokens carry the distance beyond ego to a trained read. The lever is that read inside the model: a B2 distance head on stage B's frozen tokens (labels at training only, vision at inference). That is an architecture change with training, and it needs the PI's go. A further zero-training card would replicate the read on a third seed and on eval-141's other bins first.
* **DEP NOT and CROP ENCODED or PARTIAL:** resolution is the lever. The input changes to the crop token stream at the cost in section 2. That needs the PI's go.
* **Every arm NOT on a bin, planted PASS:** at this power, neither a linear nor a trained nonlinear read of this frozen encoder's tokens finds the gap beyond ego on that bin. Next levers, cheapest first:
  * **Mid:** more clips. The dev box holds native video for 4,719 clips, and only 146 have POOL-MID rows. A label build from `obstacle.offline` on more pool clips is CPU-only and zero-training: a new card.
  * **Far:** labels beyond 60 m in the pool. The pool400 labels stop at 60 m, so the far bin has 25 clips. A longer-range label build is CPU-only: a new card.
  * **Then:** fine-tuning the encoder with a distance loss (GPU, the PI), or the front tele camera (the PI).
* **INSTRUMENT-LIMITED:** the read cannot recover a planted cue of this size at this n. The lever is power (the label builds above), not a stronger read.

## 8. Families

LONGITUDINAL: this card, the lead's distance. LATERAL, TACTICAL and STRATEGIC are not measured here: the card reads one longitudinal quantity from frozen tokens on logged frames, and no lateral, tactical or strategic label or decision enters it. That is the card's scope; none of the three is paused.

## 9. Compute, gates and cost

* **Where:** dev-box CPU only. The GPU under `devbox_gpu.lock` is held by another session's job at 99 % (20:15Z). Box 2: a read-only scp pull of the 146 DEP files (3.05 GB) after `BOX2_BUSY.txt` is absent; nothing launched there. ZeroGPU: 0 min. The $2 credit: $0.
* **Time:**
  * crop encode about 3.3 h (MEASURED, ADD170: 12:57Z to 16:15Z);
  * pull about 4 min, kA about 3 min (MEASURED, ADD170);
  * reads: the synthetic step measures them; ESTIMATED under 1.5 h for all four arms.
* **Gates**, each max(5.5 GiB, measured need + 2 GB) from ADD170's measured peaks, never lowered, and each needing two consecutive open reads 60 s apart:

| step | gate (MiB) | source |
|---|---|---|
| rows, pull, kA | 5,632 | — |
| encode | 11,122 | ADD170 encode peak 9,215 + 1,907 |
| synthetic | 9,796 | ADD170 probe peak 7,889 + 1,907 |
| each arm | max(9,796, synthetic peak + 1,907) | — |

* Jobs over about 4 min run in the background behind a handoff (`wua/add171/HANDOFF_ADD171.md`).

## 10. Order

Card frozen (sha256 sidecar) → `crop170.py --rows`, `--encode`, wait for the box-2 marker, `--pull`, `--ka` → `train171.py --synthetic` → `--arm` for the four arms → `--assemble` → row 248, hold 177.
