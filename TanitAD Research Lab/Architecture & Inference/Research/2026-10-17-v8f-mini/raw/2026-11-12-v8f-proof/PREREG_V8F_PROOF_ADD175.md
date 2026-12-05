# PREREG — card ADD175: teach the encoder the lead's distance (LoRA on DINOv3 with a distance loss), read by ADD173's instrument on clips the encoder never saw

Allocation (coordinator, 2026-12-04): card ADD175, row 253, hold 182. PI, in chat, 2026-12-04, answering "Should I write the card for fine-tuning the encoder with a distance loss?": *"Yes, card it"*. This is the lever ADD173 named in its outcome table (row 252: stage 2 MID NOT with controls passing ⇒ "the tele camera or encoder fine-tuning with a distance loss (both the PI)").
Tier T0 (a perception diagnostic on logged frames; never driving performance). Family LONGITUDINAL only (section 10). No driving model is trained or changed by this card.

## 1. Question

ADD173 (row 252, MEASURED) found that the lead's distance at 30 to 60 m cannot be read from the deployed frozen DINOv3 tokens beyond ego: read minus EGO ridge −0.0099 [−0.0209, +0.0008] (seed 0) and −0.0134 [−0.0327, +0.0056] (seed 1), 292 clips / 5,625 rows, sanity-B passing.
**Does a low-rank adaptation of the encoder, trained ONLY with a lead-distance loss on clips disjoint from every read clip, make the same distance readable from the same deployed 8 × 20 tokens by the same read?** Two readings are possible and both are committed: the information is in the pixels and the frozen features discard it (the encoder can learn it), or the 256 × 640 front-wide frame does not resolve it (it cannot, at this input, and the tele camera is next).

## 2. Why this design is the cheapest discriminating experiment

* The full LoRA arm of `PREREG_V8F_LORA` (rank 32, q/v, all 24 blocks, the whole v8F-mini loss) never trained: a window reads up to 16 frames, so a batch of 64 is up to 1,024 encoder passes, and AR-2 projected 494 h per seed on box 2 (`raw/2026-10-25-lora-ar2`). That arm asks a broader question (does the driving model improve) at a cost outside the PI's compute ruling.
* This card asks only the perception question the planner's failure depends on, with ONE frame per training row and a small distance head: about 1/30 of the encoder passes per step (ESTIMATED). If the encoder cannot learn the distance here, the driving arm cannot use it either; if it can, the driving arm is the next card with a measured reason to pay for it.
* The read is ADD173's, imported unedited, so the only thing that changes between ADD173's MID cell and this card's cells is the encoder's weights.

## 3. The encoder arm

* **Encoder:** DINOv3 ViT-L/16 `facebook/dinov3-vitl16-pretrain-lvd1689m`, safetensors sha256 `dcb2e451…8179` (the cache builder's), frozen, plus LoRA exactly as `PREREG_V8F_LORA` section 2: rank 32 on the query and value projections of all 24 blocks, α 32, dropout 0, B-matrices zero-initialised (3,145,728 trainable). Code: `stack/tanitad/models/v8f_lora_encoder.py` (the AR-2 module, unedited; its device fix pinned by `stack/tests/test_v8f_lora_device.py`).
* **Preprocessing and pooling:** the cache builder's, unchanged: cache step g = raw frame 2g; (x.bf16 / 255 − mean) / std, no resize, 256 × 640 → 16 × 40 patches; CLS and the 4 register tokens dropped; pooled to 8 × 20 in fp32. For the read, the pooled tokens are stored as fp8 e4m3fn exactly as the cache.
* **Distance head (training only, discarded before the read):** on the 8 × 20 pooled tokens (fp32, not quantised during training): LayerNorm, attention pooling with one learned query (4 heads, d 1,024), Linear(1,024, 2). Outputs: presence logit (a lead in the label's range) and gap / 30.
* **Loss:** BCE(presence) + Huber(gap / 30, δ 0.1) on rows with a lead, the same units and δ as ADD174's auxiliary (`BUILD_ADD174.md`). No other term.
* **Training rows:** one frame per row (the deployed frame at the row's time t, the same t as the read's rows).
* **Training clips (disjoint by construction):** train clips (the 4,512 of `cache_full/train`) that hold at least one lead row by `wua/train/wua_train_labels.py`'s rule, in sha256(clip id) order, EXCLUDING:
  * every clip of ADD173's stage-2 MID read (the 292) and FAR build (the 50);
  * every clip of eval-141;
  * then taken until 1,200 clips (ESTIMATED enough: cost is set by steps, not clips). Rows capped at 29 per clip, evenly in t (ADD173's cap).
* **Labels (label layer only; inference reads images only):** `leadspeed.token_labels` (sha 3466cd81, unedited), gap ≤ 60 m, from `obstacle.offline` and ego. A clip-level presence-negative row set: rows of the same clips with no lead in range.
* **Optimisation:** AdamW, lr 1e-4 on the LoRA and the head, weight decay 0.01, warmup 100 steps, cosine to 0, batch 32 rows, **3,000 steps**, bf16 autocast, gradient checkpointing allowed, seeds 0 and 1.
* **Arms:**
  * **E0 (identity):** B-matrices at zero, no training. Its re-encoded tokens must equal the cached tokens (section 5, i0).
  * **E1_s0, E1_s1 (named):** the encoder arm above at seeds 0 and 1.
  * **EP_s0 (deliberate regression):** E1_s0's recipe with the training labels permuted across clips (clip-level derangement, rng 7), so it receives the same images, steps and gradient magnitudes and no distance information.

## 4. The read: exactly ADD173's stage 2, on re-encoded tokens

* Rows: ADD173 stage 2's MID rows (292 clips, 5,625 rows, its build unedited), and its FAR build beside (50 clips).
* For each arm (E0, E1_s0, E1_s1, EP_s0) the deployed frame of every read row is re-encoded with that arm's encoder and pooled and stored as section 3 says.
* The read is `wua/add173/train173.py` and `train171.py` (sha 4caec513), imported unedited: token PCA 64, pooled [mean, max, min]; HistGradientBoosting on the EGO ridge's inner out-of-fold residual; read seeds 0 and 1; 5 clip-disjoint outer folds; `wua_a1.r2_stats` with clip bootstrap B 2,000; 19 within-bin clip-permutation draws (rng 100 to 118); the fixed-share planted-B, sanity-B, null-B and share check of ADD173 section 6.
* ADD173's names, per arm: `B2F2-MID-<arm>-ENCODED / -PARTIAL / -NOT / -INSTRUMENT-LIMITED`, by ADD173 section 4's rule unchanged (dR² over the EGO ridge with its lower bound above 0, ≥ 0.10, above all 19 permutation draws, the paired read minus the EGO-only read above 0, at both read seeds).
* **The arm contrast (new, paired):** for E1_s<k> and EP_s0, the read's out-of-fold R² minus E0's on the same rows, read seed 0 and 1, by the paired clip bootstrap (B 2,000, the same resamples for both arms).

## 5. Controls (each must hold, or the stated consequence applies)

* **i0, the identity (binding):** E0's re-encoded fp8 tokens equal box 2's cached 8 × 20 tokens on the read rows: same-device max abs 0.0 (the AR-2 measurement), or, on another device, rel-L2 ≤ τ_device 1e-3 over at least 200 MID and 200 FAR rows. AND E0's read reproduces ADD173's stage-2 MID cell (seed 0 −0.0099) within 0.01. Fail ⇒ every name withheld as `-ROUTE`; the frame route is fixed first.
* **i1, mutation of the identity:** one changed normalisation constant must break i0 (it must FAIL). Fail ⇒ i0 cannot detect a broken route; withhold.
* **r1, reachability:** after 10 steps of E1_s0, the LoRA B-matrices of all 24 blocks are non-zero and the frozen DINOv3 weights are bit-identical to the checkpoint (sha256 of the state dict minus the LoRA keys); a control with lr 0 must read exactly 0.0 change. Fail ⇒ the arm is not trained as declared; stop.
* **r2, the loss reaches the encoder:** gradient norm on the LoRA parameters > 0 at step 1, and exactly 0.0 when the distance loss weight is 0.
* **d1, disjointness:** the intersection of E1's training clip ids with the read clips (MID 292, FAR 50) and eval-141 is empty, checked by id and by sha256(clip id). Fail ⇒ withhold every name.
* **ADD173's controls on every arm:** kL, kR, kX (E0 only), c1 (rng 7) and shuffled (rng 5) NOT-ENCODED, the EGO-read gate, planted-B, sanity-B, null-B, the share check.
* **f1, what the frozen tokens had (forgetting guard):** on the same MID rows, a ridge (PCA 64 of the pooled tokens, 5 folds) of ego speed and of yaw rate (ego, label layer). E1 minus E0 out-of-fold R² for each; it is reported per arm and decides `-FORGETS` (section 7).
* **Training-variance floor (H-ESTIM-SEED-1):** the two encoder seeds E1_s0 and E1_s1 are both read; a lever effect needs both.

## 6. Bars

* **PRIMARY (ENCODER-LEARNS-DISTANCE):** at BOTH encoder seeds E1_s0 and E1_s1:
  1. the MID arm names `B2F2-MID-E1-ENCODED` by ADD173's rule (both read seeds), AND
  2. E1 minus E0 (paired, section 4) has its lower bound above 0 at both read seeds, AND
  3. EP_s0 minus E0 has its upper bound below E1_s0 minus E0's point at both read seeds and EP_s0 does not name ENCODED, AND
  4. i0, i1, r1, r2, d1 and ADD173's controls hold.
* **PARTIAL:** 1 holds as `-PARTIAL` (dR² below 0.10, lower bound above 0) with 2 to 4.
* **FAR** is reported beside with its names; it decides nothing (ADD173's FAR stage 2 was withheld on kF).

## 7. Outcomes and next levers, committed before any number

| outcome | what it means | next lever |
|---|---|---|
| ENCODER-LEARNS-DISTANCE, f1 within −0.05 for speed and yaw rate | the pixels carry the distance and a distance-supervised encoder exposes it in the deployed tokens | card: re-encode the v8f cache with E1's encoder and retrain stage B on it (RH's recipe, two seeds), four-family T1-kin read against RH; compute is the PI's (the 10k cache re-encode is the cost) |
| ENCODER-LEARNS-DISTANCE with f1 below −0.05 (`-FORGETS`) | it learns the distance and loses ego motion | the same card with the distance loss beside the stage-B loss (joint), never the E1 encoder alone |
| PARTIAL | some distance is exposed, below the 0.10 bar | power: 6,000 steps or rank 64 (one lever), its own note |
| NOT at both seeds, all controls holding, EP reading about E0 | at 256 × 640 front-wide the encoder does not learn the distance from 1,200 clips | the front tele camera (the PI), or a higher-resolution crop of the front frame (its own card) |
| EP_s0 lifts like E1 | the gain is fine-tuning, not distance | withhold; diagnose before any next arm |
| i0 or i1 fails (`-ROUTE`) | the re-encode does not reproduce the cache | fix the frame route; nothing is read |

A refutation here is a waypoint: the stated next lever runs (or its blocker is named) in the same turn as the verdict.

## 8. Compute, gates, order

* **Where:** box 2 (RTX 4060), under `BOX2_BUSY.txt` (noclobber), safe mode, inside `D:\tanitad\`. Frames are built on box 2 by the production frame builder (the route AR-2 reproduced bit for bit). The dev box builds and tests the code (CPU) first.
* **Smoke and budget:** a 50-step smoke of E1_s0 measures s/step and peak memory. Projected (3 trained arms × 3,000 steps + 4 re-encodes of the read rows) must be ≤ 8 GPU-h on box 2, else STOP and report the projection (the PI decides). Realised GPU time is checked before each arm with the same stop.
* **Cost:** ZeroGPU 0, the $2 credit $0.
* **Order:** this card frozen with its sha256 sidecar; build + tests on the dev box (i1, r1, r2, d1 synthetic forms with deliberate-regression arms); box-2 frame build; i0; smoke; E1_s0, EP_s0, E1_s1; the four re-encodes; the reads; the names.
* **Banking:** the three LoRA state dicts (LoRA keys and the head only, a few MB each) to HF `tanitad-v8proof-fork-bank` under `encdist/`, hub-sha256 verified; never in git. Landing: row 253, hold 182.

## 9. What would make this card wrong (stated in advance)

* If the deployed 8 × 20 pooling, not the encoder, discards the distance, E1 can still fail while a full-resolution read would pass; PROOF-14 FULLRES (MEASURED, T0) is the prior here and is reported beside, not re-run.
* The distance head reads the same pooled tokens the read reads; a head that learned through a non-token path is impossible by construction (the head's only input is the pooled tokens), which r1/r2 check.

## 10. Families

LONGITUDINAL: this card (the lead's distance, a distance-keeping input). LATERAL, TACTICAL and STRATEGIC: outside this card's scope, no label, decision or output of those families enters it; none is paused. f1 (speed, yaw rate) is a forgetting guard on the tokens, not a family read.
