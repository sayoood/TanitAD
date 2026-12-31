# PREREG_LEVEL3: per-term scorer calibration THROUGH a LoRA copy of C1's trunk (MM, 2026-12-03, FROZEN 2026-12-03T21:37:04Z)

Status: **FROZEN 2026-12-03T21:37:04Z** (sha256 in PREREG_LEVEL3.sha256), after the pod smoke measured compute and **before any Level 2
training / OOF / CV / navtest number exists and before any Level 3 training step.** At this writing no Level 2 number exists (chain B starts in
the v8proof window, ESTIMATED 01:00-02:00Z 12-04) and no Level 3 number exists.

## 0. Why this card, and what it is not
- `PREREG_LEVEL2.md` sec 8.2 named it: "the same per-term loss through a LoRA copy of C1's trunk, which is what SCORER-FT did with rank losses."
- **What the evidence says about the trunk (MEASURED, H-SCORERFT-1):** the matched trunk fine-tune C read 92.67 [91.90, 93.40] against C1's 92.55.
  So adapting the trunk did not cost PDMS by itself. The rank loss did: T -0.9015 [-1.2021, -0.5874], with the pick moved to EP and paid in
  NC / DAC / TTC.
- **This card differs from SCORER-FT** in the loss (per-term quality-focal calibration on the tracked labels, not a rank loss) and in the
  selection (an OOF rule that cannot open on noise, not a fixed step).
- **It differs from Level 2 in ONE lever:** C1's trunk LoRA adapters are trained too. Everything else (pool, folds, loss, scorer lr, schedule,
  saved steps, arms, selection, bars) is Level 2's, so L3 - L2 isolates trunk adaptation.
- **Pre-registered independently of Level 2's outcome.** It is written before any Level 2 number, and it is read by its own bars whatever
  Level 2 reads. sec 5.7 settles the case where both adopt.

## 1. Question
Training C1's trunk LoRA adapters together with `score_q_mlp`, `score_dec` and `score_head` (all initialised from C1) on Level 2's pool, by
Level 2's per-term loss, and selecting by Level 2's CV rule: does this raise C1's navtest T1 PDMS with no separated-worse sub-score?
**H-REFE-LEVEL3-1:** yes `[H]`, at low prior (every scorer lever so far either found no signal or paid in safety; PREREG_LEVEL2 sec 0).

## 2. Data
Exactly Level 2's `index_l2` (sha256 55b07a8e..., 7,760 tokens, 107 logs, 5 folds by log, CTRL-LEAK PASS). Labels, proposals and logits are
the same cached per-token fields Level 2 reads.
- On the pod, the frames are the SAME JPEG BYTES as the dev-box files, fetched pod-side from public OpenScene (PI go 2026-12-03).
- `CTRL-BYTES` checks them: every pod frame's sha256 is listed, and a seeded sample of >= 300 equals the dev-box files. ANY mismatch = INVALID until refetched.
- The pod index differs from `index_l2` only in the `frames` path column.

## 3. Recipe (fixed now; Level 2's sec 3 unless stated)
- **Trainable (per model):**
  - C1's existing trunk LoRA adapters: rank 32 on Q and V, 24 ViT-L blocks, ~3.15 M parameters. This is SCORER-FT's placement, initialised from C1's trained adapters.
  - `score_q_mlp`, `score_dec`, `score_head` (~4.30 M), initialised from C1.
  - **Frozen:** the base ViT-L weights, `scene_proj`, positional / 3D encodings, and every planner module. The proposals stay C1's cached `props`.
- **LoRA optimiser group:** lr 5e-5 (Level 2's scorer lr), **weight decay 0.0** (decay would pull C1's trained adapters toward the base ViT-L), same warmup and schedule.
- **Scorer group:** exactly Level 2: AdamW (0.9, 0.999), wd 0.01, lr 5e-5, 50 warmup steps, then constant.
- **Loss, batch, steps, saves:** exactly Level 2: qfl gamma 2.0 on six rows, batch 8 tokens, 2,000 steps, saved at 0 / 250 / 500 / 1000 / 2000.
- **Arms:** L3_s0 (seed 0, the decision arm), L3_s1 (seed 1, R), and L3_red (Level 2's Sattolo derangement, seed 20261127, CTRL-RED).
  Each arm has 5 fold models + 1 full-pool model, as Level 2.
- **No shared trunk pass:** each model owns a private LoRA copy, so a fold model never sees its held-out fold through the trunk. That is what `CTRL-PRIVATE` checks.
- **Compute knobs, not science:** micro-batch, gradient checkpointing, and the numeric setting picked by CTRL-REPRO's procedure. Each is set by the pod smoke / REPRO, recorded in the run's argv and gate token, and none changes the loss or the data.

## 4. Selection and read
- **4.1** Level 2's `cv5m` rule, unchanged, on each arm's OOF picks. Every token is scored through its own fold model's LoRA trunk. Output: `cv_select_l3_{s0,s1,red}.json`, written before navtest is touched.
- **4.2 Navtest, only if L3_s0 is CV-eligible.**
  - For each of the 12,146 tokens:
    - the full-pool L3_s0 and L3_s1 models each run their LoRA trunk on the token's frames and score **C1's banked 64 proposals** (`stage2_p5c_c1.proposals.npz`, sha256 b258e50a...);
    - the pick is the float32 argmax of agg32;
    - PDMS is a table lookup at the pick on the sha-pinned `full_C1_s{0,1}of2.jsonl`.
  - Then CTRL-T (harness CSV == table at the pick, <= 1e-6).
  - Tier T1, paired log-cluster bootstrap over 136 logs, 10,000 draws, seed 20260927.
  - **Device:** the dev box (the device of the banked C1 seam), where **CTRL-ID** binds as Amendment 4 sec 3: C1's own trunk + scorer in the same pass must reproduce C1's banked pick on all 12,146 tokens.
  - **Pod alternative, declared now:** the read may run on the pod only under **CTRL-ID-X**. All of the following must hold:
    - C1's own pass reproduces >= 99.5 % of banked picks;
    - every token it does not reproduce has a banked top-2 agg32 margin <= 1e-3 (a numerical tie);
    - the banked pick's table PDMS is used for C1 on every token.
  - Which variance each interval answers: logs (bootstrap), training (L3_s1), inference (zero: no sampling).

## 5. Bars and outcomes (Level 2's sec 5, unchanged; s0 = L3_s0)
- **P1:** CI-lo(Δ0) > 0.
- **P2:** Δ0 >= 2·max(F, 0.1158), with F = |PDMS(s0) − PDMS(s1)|.
- **G:** none of NC / DAC / TTC / EP / C separated worse.
- **R:** Δ1 > 0, with no separated-adverse PDMS or sub-score on s1.
- **Families:** LONGITUDINAL, LATERAL, TACTICAL and STRATEGIC in full, by the D7 final reader's set (Amendment 4 sec 3).

Outcomes, in precedence order:
1. **INVALID** (a control FAILs).
2. **NULL-CV:** next §8.1 DATA-L3; the scorer line on this pool is then exhausted with the trunk adapted too.
3. **ADVERSE:** if the CV gain did not transfer, the pool-to-navtest shift is the defect: §8.1.
4. **NULL.**
5. **SEPARATED-SMALL:** next L3_s2, by these bars.
6. **ADOPT:** every bar holds, plus CTRL-T, plus the four families with none separated worse on a binding component.
7. **If BOTH Level 2 and Level 3 ADOPT,** the read-out is L3_s0 only if the PAIRED L3_s0 − L2_s0 navtest PDMS has CI-lo > 0. Otherwise it is
   L2_s0: the simpler system, with no second trunk pass at inference. The **deployment cost** of L3 (a second ViT-L pass per frame) is reported
   in every L3 verdict (PI ruling 2026-11: results first, latency later).

⛔ Every outcome is reported as written. No bar, step grid, lr, pool or fold moves after a number is seen.

## 6. Controls (any FAIL = INVALID)
- **CTRL-BYTES:** sec 2.
- **CTRL-REPRO:** on the pod, Level 2's bar (argmax-agg32 agreement >= 99 % on the first 300 sorted pool tokens, median max-|Δlogit| <= 0.01, against the cached logits), at Level 2's picked setting (b) first. If (b) fails, Amendment 2's setting procedure applies, with cache clears per setting (Amendment 3).
- **CTRL-STEP0:** step-0 logits equal C1's for every model (LoRA = C1's adapters at init); OOF gain(0) = 0 exactly.
- **CTRL-PRIVATE:** on a 2-step fixture, a fold model's LoRA and scorer receive gradient only from its training folds. Deliberate regression: a fold model fed its own held-out fold must turn the test RED.
- **CTRL-FROZEN:** the base ViT-L, `scene_proj` and planner state sha256 are equal before and after; the optimiser holds only the LoRA and scorer groups.
  ZG: every trainable tensor has non-zero `exp_avg`; a frozen control tensor reads exactly 0.0 gradient.
- **CTRL-RED:** L3_red must choose step 0.
- **CTRL-RESUME:** on a CPU fixture, a run split into two units must equal the uninterrupted run bit for bit (parameters and optimiser state).
  Deliberate regression: dropping the optimiser state on resume must turn it RED.
- **CTRL-PRECISION:** training and OOF run at the numeric setting CTRL-REPRO certified on the pod, recorded in argv and the gate token.
- **CTRL-MARGIN, CTRL-CV, CTRL-LEAK, CTRL-INDEX:** as Level 2.
- **CTRL-ID / CTRL-ID-X, CTRL-T:** as sec 4.2.
- **Launch gate:** profiles `refe_level3_{s0,s1,red}` (built 2026-12-03, `PK/raw/2026-12-03-level3/build/`). Every new flag has a G-DVB entry and a deliberate-regression arm; G-LIVE; no hand-written token.
  The gate patch lands into `refe/` only after the running arms finish (closure change). `test_safehead_ds::test_cv5_unchanged` must be shown to behave the same on the unpatched tip before that land.

## 7. Compute
- Training and OOF run on the shared A5000 pod, at the LOWEST priority, in resumable units of <= 1 h that yield to PRIORITY_refcv9 (SHARING.md).
- **MEASURED pod smoke** (2026-12-03 21:25Z, `level3/pod/SMOKE.json`): real C1, arms s0 + red (12 models), batch 8, 8 real pool tokens, 1 warmup + 4 timed steps.
  - grad-ckpt off: **33.10 s/step**, nvidia-smi peak 10,379 MiB, host RSS 3.0 GiB.
  - grad-ckpt on: 45.26 s/step, 6,077 MiB.
  - All checks passed in both: loss finite; 96/96 LoRA tensors with gradient; frozen trunk grad exactly 0.0; trunk sha unchanged; ZG 174/174; step 0 == C1 (max |diff| 0.0).
  - **The run uses grad-ckpt off.**
- **GPU-h, ESTIMATED from that:**
  - s0 + red: 2,000 x 33.1 s = 18.4 h;
  - s1 (6 models): ~9.2 h;
  - OOF: ~4.5 h (its forward cost is ASSUMED at 1/4 of a fwd+bwd, not measured);
  - total **~32 A5000-h** (~11 USD at 0.34 USD/h).
- **Units:** training runs in resumable units of <= ~45 min. Each unit saves the full state atomically (every model's LoRA + scorer, optimiser, schedule, RNG, sampler position), so the GPU can yield to PRIORITY_refcv9 between units. CTRL-RESUME (sec 6) proves the split changes nothing.
- **Navtest read:** ~3 trunk passes over 12,146 tokens (C1 identity + L3_s0 + L3_s1), ESTIMATED ~10-12 GPU-h on the dev box. The pod is allowed under CTRL-ID-X if the navtest frames are on it (a separate PI download decision).

## 8. Named next arms (specified now; none is computed under this card)
- **8.1 DATA-L3:** a navtest-like training pool (the trainval re-stream of PREREG_LEVEL2 sec 8.1), with the trunk adapted. Needs a PI download decision.
- **8.2 SCHEDULE:** the same with a longer schedule, if the OOF table peaks at step 2000.
- **8.3 PLANNER-JOINT:** proposals re-generated by the adapted trunk (planner + scorer jointly). This is a different system and needs its own card.

## 9. Registration
`Project Steering/GOALS_AND_CLAIMS.md` row **H-REFE-LEVEL3-1 (CARD FROZEN)** lands in the same commit as the frozen card and its sha256.
