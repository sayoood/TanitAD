# PREREG L7-NS-4: a TRAINED selection head on A1 with per-term NAVSIM sub-score targets (SEALED 2026-12-04T22:08:01Z)

* **Status: SEALED by the MM, 2026-12-04T22:08:01Z, sha256 `0eacfe751096e7c5497d5c067ac7ab2aea6c0e2f52df32aa153e5479d5527424`**
  (the hash of this file before this header edit; `PREREG_L7NS4_TRAINHEAD.sha256.txt`). No Stage A fit, read or number existed
  at seal. Drafted 2026-12-04 by a design agent; the MM closed sec. 15 items 1, 2 and 4 and deferred items 3 and 5 with a rule.
  Every bar below is numeric and fixed at seal; none may move after any L7-NS-4 number.
* **PI go, 2026-12-04, verbatim "Go"** to "Go for the trained selection head (A1 fine-tune with a PDMS target)?". It covers the
  architecture change and its compute. It does NOT cover a new pod, displacing Thor's queue, or a navtest decision read before a
  sealed card.
* **Model:** A1 = `nt-a1-s0` EMA-12,478 (`ckpt_ema_12478.pt`, md5 0dcb5056cde01233cb43185d52cb0118), navtest 83.28 (s0 83.3449 /
  s1 83.2153), `Project Steering/MODEL_REGISTRY.md` sec. 18 [MEASURED, registry].
* **Parents:** L7-NS-0 FAIL, L7-NS-1 WEAK, L7-NS-2 FAIL, L7-NS-3 PARTIAL (package
  `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-02-nt-a1-navtest-read/`, `results/l7ns*/README.md`). L7-NS-3's sealed consequence
  names this arm: "TRAINING the selection head with the PDMS target (an A1 fine-tune)".

## 0. What the author has seen (disclosure)

* Every L7-NS-0..3, E-NS-HEAD, X2, X3 and E-GATE-K number in the package and the registry.
* **Descriptive label statistics on the 5,000-token train bank, computed 2026-12-04 by this agent** (no fit, no pick, no
  held-out or navtest number): `design_inputs/BANK_DESCRIBE.json`, `design_inputs/BANK_TOPK_KNOWN.json` (scripts beside them;
  input `C:/Users/Admin/l7ns2_work/fans/bank/fan_R8_LEGAL.npz`, sha256 prefix e830e77aa5621b63, and `scores_bank/`). They fixed
  K = 16 and the training subset (sec. 3.3) and give the controls their known values (sec. 10). They are computed WITHOUT A1's
  ceiling and emission masks (the bank does not hold them), so the masked values are recomputed at build (sec. 15, item 1).
* The 2,089-token held-out selection sample has already been read by A1's selection, E-NS-HEAD, L7-NS-0, L7-NS-1 and L7-NS-2.
  It stays log-disjoint from every training token here, but it is a REUSED evaluation set (forking paths across arms). This is
  why the navtest read (sec. 12), not the sample, is the decision on shipping.

## 1. Question and hypothesis

Can a selection head TRAINED on per-candidate NAVSIM sub-score labels of A1's own fan, reading only A1's inference-time features,
pick a better candidate than A1's own `sel_idx` on logs it was not trained on, without trading one sub-score for another?

**H-L7NS4-1 [H]:** yes. Stage A (frozen A1, head on cached features) captures more of H than the L7-NS-3 regressor on the same
features; Stage B (a trainable copy of A1's emitting decoder pass reading A1's frozen scene tensors) captures more than Stage A.

## 2. The evidence that fixes the design

| fact | value | evidence |
|---|---|---|
| bank headroom | own 85.98, oracle 99.01, **H 13.02** (x100, 5,000 tokens, 200 logs, s0) | MEASURED, `results/l7ns2/controls/K7.json`; re-derived in `BANK_DESCRIBE.json` |
| PDMS formula on our scorer | PDMS = NC x DAC x (5 TTC + 2 C + 5 EP) / 12, max abs error **3.97e-8** over 745,000 rows; multiplying by DDC errs by **1.0** (DDC is NOT in v1.1 PDMS) | MEASURED, `BANK_DESCRIBE.json` |
| label value sets | NC {0, 0.5, 1}; DAC, TTC, C {0, 1}; EP continuous in [0, 1]; DDC {0, 0.5, 1} | MEASURED, same |
| per-candidate failure rates (all 149) | NC<1 18.9 %, DAC<1 33.3 %, TTC<1 25.7 %, C<1 3.6 %, DDC<1 27.6 %, mean EP 0.412 | MEASURED, same |
| where the regret sits | own pick gated (NC x DAC < 1) on 7.84 % of tokens, and those tokens carry **7.59 of H 13.02**; ungated 5.43 | MEASURED, same |
| per-term gap (oracle minus own) | EP +16.87, DAC +6.02, TTC +5.92, NC +1.89, C 0.00 (raw sub-score means x100) | MEASURED, same |
| A1's own ranking | within-token Spearman sel_score vs PDMS 0.493 (sample: 0.499); sel_score vs EP 0.495; path length vs EP **0.215** | MEASURED, same; sample value MEASURED `results/fanhead_pod/README.md` |
| A1's own masks and rank key | *(corrected at seal, MM 2026-12-04, PRESEAL note 1)* The 89.5 % was the RANK KEY, not the masks. A1 emits `sel_idx = argmax(e9_rank(sel_score_v3))` (`refc_v3.py:2757-2784`); argmax of the base `sel_score` agrees on 89.5 % (bank) / 91.8 % (sample s0) / 91.2 % (s1). The mask re-dump stores `ceil_keep`, `r8_emit_keep`, `reach_keep`: they keep **all 149 candidates on every token** of the bank and both sample seeds (survivors_min 149), so masked = unmasked on A1 | MEASURED, `l7ns4_work/redump/{bank,sample_s0,sample_s1}/C_MASK.json`, 2026-12-04T22:02Z |
| top-K headroom by A1's rank key `sel_score_v3` (masked = unmasked) | H inside top-8 8.80, **top-16 10.48**, top-32 11.81, all 13.02; own pick inside top-16 on 100 % of tokens; uniform random pick inside top-16 **-6.38**, inside all 149 **-36.99**. By the base `sel_score` (the draft's key): top-16 10.54, random-in-top-16 -6.59 | MEASURED, `MASKED_KNOWN.json` (`masked_known.py` on the re-dump, 5,000 bank tokens); draft values `BANK_TOPK_KNOWN.json` |
| zero-training re-rankers | HGB on 407 features (23 fan + 384-d q), PDMS target: in-pool out-of-fold G +1.193 [+0.634, +1.728] / +0.803 [+0.164, +1.399] (training seeds 0 / 1); on the held-out sample G -0.46 / +1.00 / -0.19 / +0.50; L7-NS-1 bought TTC +3.9..+4.4 with EP -2.0..-2.7; every human-log family row separated worse | MEASURED, `results/l7ns3/L7NS3_VERDICT.json`, `results/l7ns2/devbox/L7NS2_VERDICT.json`, `results/l7ns1/README.md` |
| A1 already holds four X1h "sub-score" critics | `SubScoreHeads` (Hydra-style MLP on [q, phi, 8 geometry features]) trained on IMITATION targets (direction class, progress within 10 %, heading within 15 deg, hypothesis tag), never on NAVSIM sub-scores; combined into sel_score by zero-init weights | code read, `stack/tanitad/refs/refcv8_conditioning.py:514-559`; A1 argv `--w-r8-subscore 0.5` |
| REFe, absolute vs gain target | an absolute-PDMS target learns scene difficulty (C1 delta -0.45, picks changed 4,385 / 6,251); a gain target with switch threshold switches 14 / 6,251 (no signal) | MEASURED by REFe, `GOALS_AND_CLAIMS.md` D-REFE-SRERANK-1 [INHERITED here] |
| REFe, rank loss through the trunk | pick-level L_rank: -2.5453 [-3.0485, -2.0851] PDMS; NC -1.27, DAC -1.71, TTC -4.07 separated adverse, EP +0.64 | MEASURED by REFe, H-SCORERFT-2 [INHERITED] |
| REFe, heads-only refit | safety rows refit: calibration only; switches 87-90 % of held-out picks and costs ~5 EP by reshuffling near-ties | MEASURED by REFe, H-REFE-SAFEHEAD-1 [INHERITED] |
| REFe, binding constraint | safety misses carry 4.20 of 6.67 regret points on C; T traded EP regret 2.47 -> 1.59 for safety regret 4.20 -> 6.01 | MEASURED by REFe, D-REFE-SAFETYMISS-1 [INHERITED] |
| Hydra-MDP, single vs multi-target | V8192 multi-target: NC 97.9, DAC 91.7, EP 77.6, TTC 92.9, PDMS 83.0; distilling ONLY the overall PDM score: NC 97.5, DAC 88.9, EP 74.8, TTC 92.5, PDMS 80.2; inference up-weighting (W): DAC 96.1, PDMS 85.7 | PUBLISHED, arXiv 2406.06978 p.4 table + Eq. 10 (per-sub-score BCE), banked `TanitAD Research Lab/Library/papers/2406.06978_*.pdf` (sha256 8927b0ff...), checked against the PDF 2026-12-04 |
| DriveSuprim, coarse-to-fine | per-metric BCE scorer; oracle best-of-top-K on its predicted ranking: K 1 PDMS 91.9, K 4 94.5, K 16 96.1, K 256 98.7; hard negatives and imbalance named as the failure | PUBLISHED, arXiv 2506.06659 p.1 Table 1, p.4 Eq., banked (sha256 33cf828e...), checked 2026-12-04 |
| GTRS, scorer generalisation | trajectory/vocabulary dropout (half the vocabulary removed in training) lifts EPDMS 42.0 -> 43.4 (navhard) | PUBLISHED, arXiv 2506.06664 p.3-4, banked (sha256 8ecd35af...), checked 2026-12-04 |

## 3. Decision 1: the target

### 3.1 Chosen: per-term heads, aggregated by the NAVSIM v1.1 formula, picked inside A1's top-16 with a switch margin

* **Five trained terms:** NC (soft target in {0, 0.5, 1}), DAC, TTC, C (binary) and EP (soft, [0, 1]). Loss per term: quality
  focal loss, gamma 2.0 (REFe DATA-SCALE's form, `GOALS_AND_CLAIMS.md` H-REFE-LEVEL2-1), equal weights, mean over the training
  candidates and tokens. A sixth output, **DDC, is trained as an auxiliary and never enters the pick** (DDC is not in v1.1 PDMS,
  MEASURED sec. 2); it is reported because the PDMS oracle is WORSE on DDC than A1's own pick (-4.60 on the bank, MEASURED).
* **Aggregator (fixed, not learned):** S_k = p_NC,k x p_DAC,k x (5 p_TTC,k + 2 p_C,k + 5 e_EP,k) / 12, the expected PDMS under
  independent calibrated terms. No inference weights (Hydra-MDP's W is a named next arm, sec. 9.3).
* **Pick:** among A1's survivors (`ceil_keep` AND `r8_emit_keep` AND `reach_keep`, the exact set A1's argmax ranks over), take
  the top-16 by A1's rank key `sel_score_v3` (the e9 ranking A1's own argmax uses; corrected at seal from `sel_score`, sec. 2);
  c* = argmax S over those 16; **switch from A1's own pick to c* only if
  S(c*) - S(own) > m**, else keep own. m is selected by in-pool CV from {0, 0.02, 0.05} (sec. 7); m = +inf is the identity arm.
  Ties in S go to the better `sel_score_v3` rank.

### 3.2 Why not the alternatives

* **Not a single absolute-PDMS score.** On A1 it is the L7-NS-0..3 family: in-pool G about 1 (6-9 % of H) and a TTC-for-EP
  trade; on C1 it learned scene difficulty (REFe S-RERANK A); in Hydra-MDP's own ablation it loses 2.8 PDMS and 2.8 DAC to the
  multi-target heads. Stage A still trains it as the ATTRIBUTION arm (A-PDMS, sec. 6.1), on the same features, folds and pick,
  so the target lever is measured on A1, not assumed.
* **Not a within-token ranking loss.** REFe's pick-level rank loss is the measured safety-for-progress trade (H-SCORERFT-2). A
  rank loss puts every term into one scalar gradient; on A1 the EP gap (16.87) dwarfs NC (1.89) and is present on most tokens,
  so the same pull is expected.

### 3.3 Why this will not repeat REFe's safety-for-progress trade (nor L7-NS-1's progress-for-TTC trade)

1. **No pathway exchanges one term for another in training.** Each term head is fit pointwise to its own label. The only place
   terms meet is the fixed aggregator, which IS the metric: NC and DAC multiply (a predicted collision or off-road vetoes any
   progress), TTC and EP weigh 5 : 5. REFe P's trade came from a shared scalar score trained by a progress-dominated gradient.
2. **Near-tie reshuffles are bounded.** REFe SAFEHEAD lost ~5 EP by re-scaling probabilities over all proposals. Here the head
   moves only inside A1's top-16 (81 % of H, MEASURED) and only past the CV-selected margin m; with no eligible m it IS A1.
3. **The safety boundary is where the regret is.** Own-gated tokens carry 7.59 of 13.02 on the bank (MEASURED), the same
   finding as REFe's D-REFE-SAFETYMISS-1. Per-term heads give NC and DAC their own capacity and calibration; their
   within-token AUC on the top-16 is reported per term (sec. 11).
4. **Both trade directions are refused by the bars.** The guard (sec. 9) fails the arm if ANY of NC, DAC, TTC, EP, C is
   separated worse, in CV selection, on the held-out sample and on navtest.
5. **Training subset = A1's top-32 survivors** (91 % of H inside; the DriveSuprim refinement setting, hard negatives near the
   pick), with GTRS-style candidate dropout 0.5 in Stage B only. The pick uses the top-16; the top-32 gives the head the boundary
   candidates just outside it.

## 4. Decision 2: where the gradient reaches (staged; each outcome names its next arm in sec. 9)

| stage | trainable | frozen | input | labels | cost class |
|---|---|---|---|---|---|
| **A** (cheap) | a per-term MLP head (~0.34 M params, ESTIMATED) | ALL of A1 (no A1 forward in training) | cached: exactly L7-NS-3's 407 features (23 sealed fan features + 384-d pre-graft q) per candidate | the 5,000-token bank (exists) | minutes of compute |
| **B** (scene reading) | a COPY of A1's emitting decoder pass (4 layers: trunk-token, agent and BEV-waypoint cross-attention, init from A1 EMA-12,478) + the per-term head | A1's trunk, perception, map and agent heads, A1's own decoder (so the fan and its labels do not move) | A1's own frozen scene tensors for that pass (trunk tokens, BEV map, agent slots, conditioning), cached once per token; the copy reads the EMITTED fan's waypoints | a 20,000-token bank (5,000 existing + 15,000 new) | single-digit GPU-h (ESTIMATED, sec. 14) |
| **C** (through the trunk; named, not specified) | LoRA adapters on a SCORING copy of A1's trunk + Stage B's modules | the generating trunk and decoder (the fan stays fixed, so labels stay valid) | frames | Stage B's bank | tens of GPU-h, UNVERIFIED; own amendment + a GPU-priority decision |

* **Why a decoder COPY and not a fine-tune of A1's decoder:** the emitting pass's query produces both the waypoint offsets and the
  confidence (`conf_head(q)` and `offset_head(q)` / `control_head(q)` on the same q, `refc.py:2844-2845, 2924-2925`), so training it moves the fan and voids every offline label. A copy that reads the frozen
  fan keeps the labels exact and starts from A1's own scene reading: at step 0, fed the pass's own input waypoints, it reproduces
  A1's q (control B-STEP0). It is trained on the EMITTED waypoints, so the object scored, supervised and emitted is one object
  (refc's own S1b reasoning, `refc.py:909-917`).
* **Why not straight to the trunk:** REFe's only through-trunk selection fine-tune with a pick-level loss FAILED (-2.55), and its
  LoRA-trunk per-term scorer (H-REFE-LEVEL3-1) has no number yet. Stage C is committed as the next arm where sec. 9 says so.

## 5. Decision 3: labels, splits, admissibility

* **Source:** NAVSIM v1.1 PDM sub-scores (NC, DAC, TTC, C, EP, DDC, PDMS) of every candidate of A1's own 149-candidate fan at
  inference seed s0, from the navsim metric cache of each token (privileged simulation: ground-truth agents, map, future; labels
  only). Scorer: E-NS-HEAD's per-candidate scorer `fan_headroom.py score`, unchanged (K2: matches the harness CSV within 1e-3).
* **Stage A labels:** the existing L7-NS-2 bank, 5,000 tokens / 200 logs x 25 (`l7ns2/trainbank/TRAINBANK_TOKENS.json`, sorted
  sha256 6105da44...), 745,000 scored rows [MEASURED, K7].
* **Stage B labels:** that bank plus **15,000 new tokens = 600 new logs x 25**, drawn by `pick_trainbank.py` (rule unchanged,
  seed 1) from A1's pool logs with >= 25 tokens (**878 eligible, MEASURED** `PICK_REPORT.json`), excluding the 200 bank logs, the
  38 selection-scan logs and the 136 navtest logs. Total 20,000 tokens / 800 logs.
* **Label cost (rates MEASURED, totals ESTIMATED):** metric cache 3.12 s/token sequential (dev-box smoke, 20 tokens,
  `l7ns2/smoke_data/SMOKE_MEASUREMENTS.json`) -> 15,000 tokens ~13.0 CPU-h; fan scoring 1.17 cpu-s/token (pod, E-NS-HEAD
  `score_s0.out`) -> ~4.9 CPU-h; frame decode 0.16 s/token + AgentInputs export 0.10 s/token -> ~1.1 CPU-h; fan + q + mask dump
  ~0.25 GPU-s/token on the A5000 (4,218 rolls in a 17.5-min hold, `fanhead_chain.out`) -> ~1.0 GPU-h. **~19 CPU-h + ~1 GPU-h.**
* **Splits (all log-disjoint):** (i) in-pool CV: 5 folds by log, fold = rank of the log in its sampled order mod 5 (the 200
  existing logs keep L7-NS-3's folds; the 600 new logs use their own sampled order); (ii) held-out navtrain = the 2,089-token
  selection sample (30 of the 38 never-trained selection-scan logs), inference seeds s0 and s1, banked fans and per-candidate
  scores (E-NS-HEAD); (iii) navtest (12,146 tokens, 136 logs), read once (sec. 12). Asserted: train logs n (38 selection-scan
  logs u 136 navtest logs) = empty.
* **Admissibility (CLAUDE.md goal-input and vision-only rules).** At inference the head reads ONLY tensors A1 computes in its
  own forward from what the R8_LEGAL bridge feeds A1 (cameras, the NAVSIM driving command as nav input, ego status as A1
  already consumes it): q, the fan's waypoints, sel_score, refined_logits, the masks, and (Stage B) A1's trunk tokens, BEV map
  and agent slots. No metric-cache field, PDM-Closed output, sub-score, ground truth or future enters any input. **The head adds
  no goal input and no ego channel.** It reads A1's tactical conditioning only as A1's own pre-existing features (q, sel_score),
  which A1's build already guards against a situation feed (`r8c.assert_no_situation_feed()`, `refc.py:2517`); the situation
  classifier is not in A1 (`--no-strategic`). Check: "could any input have been computed from the label source (the metric
  cache)?" No by construction; control C-LEAKIN (sec. 10) proves it at runtime.

## 6. Recipes (every value fixed at seal)

### 6.1 Stage A
* **Arms:** A-SUB (decision arm, sec. 3.1), A-PDMS (same everything, one output = PDMS, BCE on the soft target), A-RED (A-SUB on
  permuted labels, sec. 10), A-ID (m = +inf), A-UNTR (A-SUB at step 0). Training seeds 0 and 1 for A-SUB and A-PDMS.
* **Features:** exactly L7-NS-3's `build_X32` 407 columns in order; z-scored with statistics of the fitting logs only.
* **Head:** LayerNorm(407) -> Linear 512 -> GELU -> Dropout 0.1 -> Linear 256 -> GELU -> Linear 6 (NC, DAC, TTC, C, EP, DDC).
* **Optimiser:** AdamW (0.9, 0.999), lr 1e-3, weight decay 0.01, batch 32 tokens (top-32 survivors each), 40 epochs, saved
  epochs {0, 5, 10, 20, 40}; seed = training seed (init and data order).
* **Selection of (epoch, m): NESTED CV.** Inside each outer fold's 4 training folds, an inner 4-fold log split chooses the cell
  of {5, 10, 20, 40} x {0, 0.02, 0.05} by the sec. 7 rule; the outer fold is predicted by the model refit on its 4 folds at that
  cell. The full-bank model for the held-out sample takes the cell the same rule picks over the 5 outer folds' OOF table.

### 6.2 Stage B
* **Modules:** `score_dec` = a deep copy of A1's emitting-pass decoder modules (the layers with their agent, BEV-waypoint and
  conditioning sub-modules; the exact module list is pinned by the build, sec. 15 item 3), init from A1 EMA-12,478; its output
  query per candidate, concatenated with the 23 sealed fan features, feeds a fresh head of sec. 6.1's shape (input width
  d + 23). Candidate dropout 0.5 (GTRS) on the top-32 in training only.
* **Optimiser:** AdamW, lr 2e-5 for `score_dec` and 1e-3 for the head, weight decay 0.01, warmup 200 steps, batch 8 tokens,
  3 epochs of the 20,000-token bank (7,500 steps), saved steps {0, 625, 1250, 2500, 5000, 7500}.
* **Arms:** B-s0 (decision), B-s1 (training replicate), B-RED (permuted labels; shares B-s0's cache passes), B-ID, B-UNTR
  (copy at step 0, head at init). One cache pass serves the 5 fold models and the full-bank model of each arm (REFe CTRL-PASS
  pattern; control C-PASS).
* **Selection of (step, m):** `cv5m` over the 5 folds (sec. 7), NOT nested (cost); its optimism is disclosed and bounded by the
  held-out sample and navtest.

## 7. Selection rule (cv5m, REFe DATA-SCALE sec. 4.3 form)
For each candidate cell (step or epoch, m): every token's out-of-fold pick; gain = mean(PDMS(pick) - PDMS(own)) x 100 with the
paired log-cluster bootstrap over the fitting logs; **a cell is eligible iff CI-lo(gain) > 0 AND none of NC, DAC, TTC, EP, C is
separated worse (OOF)**; choose the eligible cell with the largest gain, ties to larger m, then the earlier step. **No eligible
cell => the arm IS A1** (identity) for every later read. Everything is written to `cv_select.json` before any held-out token is
touched.

## 8. Statistics, estimator, floors, tier
* **G** = mean over tokens of (PDMS(pick) - PDMS(own)) x 100, own = A1's `sel_idx`. Beside: captured share G / H_top16, picks
  changed, per-term deltas, own-gated tokens rescued.
* **Estimator:** paired log-cluster bootstrap, B 2000, seed 0, the package reader `fan_headroom.bootstrap_H`, over the bank's 200
  (Stage A) / 800 (Stage B) logs, the sample's 30 logs, navtest's 136 logs. It answers "would another draw of LOGS say this".
  **Training variance:** the seed-1 replicate, F_train = |G(seed 0) - G(seed 1)|. **Inference variance (A1's sampler):** F_inf =
  |G(s0) - G(s1)| on the sample and navtest; the bank holds s0 fans only, so in-pool reads carry NO inference floor (disclosed).
* **Tier stamp (package convention):** "T1-family NAVSIM v1.1 PDMS, non-reactive open loop", plus the split: in-pool = navtrain
  TRAIN tokens, a diagnostic that decides the next lever, never a driving number; held-out = the navtrain selection sample;
  navtest = the driving number.

## 9. Bars and outcomes (fixed; each outcome names its next arm)

### 9.1 Stage A (A-SUB, decision; outcomes in precedence order)
* **A-CV bars:** (a) both training seeds' nested G_cv CI-lo > 0; (b) min G_cv >= max(2.0, 2 x F_train); (c) ATTRIBUTION: paired
  G_cv(A-SUB) - G_cv(L7-NS-3 HGB re-run on the same folds and seed) CI-lo > 0 on both seeds; (d) GUARD: none of NC, DAC, TTC, EP, C
  separated worse vs own, OOF, either seed.
* **A-HO bars (sample, 4 cells = training seed x inference seed, L7-NS-2's PASS bar unchanged):** every cell G >= 1.0, every
  lower bound > 0, every G > 2 x max(F_train, F_inf); and the GUARD on the training-seed-0 cells.

| outcome | rule | committed next |
|---|---|---|
| INVALID | any sec. 10 control FAILS | fix under a dated amendment, re-read; no bar moves |
| A-PASS | A-CV and A-HO hold | the A head is the fallback navtest candidate (sec. 12); Stage B runs to capture more of H |
| A-CV-ONLY | A-CV holds, A-HO fails | Stage B runs; the transfer gap is carried as B's sec. 9.2 B-CV-ONLY branch |
| A-TARGET-NULL | (a), (b), (d) hold but (c) fails | the target is not the lever on frozen q; Stage B runs (the representation is the limit, REFe D-REFE-SRERANK-1) |
| A-ADVERSE | (d) fails | per-term weights are mis-calibrated at the boundary: Hydra W re-weighting (sec. 9.3) is run on A's OOF table, CPU only, then Stage B |
| A-FAIL | anything else | Stage B runs |

Every Stage-A outcome except INVALID leads to Stage B: Stage A's job is the cheap test of target, pipeline and controls, the
attribution of the target lever, and a fallback head.

### 9.2 Stage B (B-s0, decision)
* **B-CV bars:** (a) both seeds' cv5m G_cv CI-lo > 0 on the 800-log bank; (b) min G_cv >= max(3.0, 2 x F_train); (c)
  ATTRIBUTION: paired G_cv(B) - G_cv(A-SUB refit on the same 20,000-token folds, nested) CI-lo > 0 on both seeds; (d) GUARD as A.
* **B-HO bars:** as A-HO, plus paired G_ho(B) - G_ho(A) > 0 in all 4 cells (reported with CIs; not each separated).

| outcome | rule | committed next |
|---|---|---|
| INVALID | any control FAILS | amend, re-read |
| B-PASS | B-CV and B-HO | ONE navtest read of B (sec. 12). Then Stage C (scoring-trunk LoRA) as the next capture lever, own amendment |
| B-CV-ONLY | B-CV holds, B-HO fails | the defect is transfer to never-trained logs: (1) a bank from A1's 9,359-step snapshot (sealed SHIFT clause of L7-NS-2 sec. 8; snapshots exist on the pod `nt/runs/nt-a1-s0`), dev box + pod, no new data; (2) a held-out-log bank needs frames of the 38 selection-scan logs, i.e. a pod-side public OpenScene download: a PI decision |
| B-NULL | (a) or (b) fails, or (c) fails | the frozen scene tensors do not carry the margin: Stage C (gradient into a scoring copy of the trunk); blocked on GPU priority (shared A5000 with REFe Level 3, ~69-76 GPU-h queued; Thor busy) = a PI decision; REFe Level 3's verdict is reported beside as a prior, never as a gate |
| B-ADVERSE | (d) fails | Hydra W re-weighting on B's OOF table (sec. 9.3), then re-read B-HO under it |

If A-PASS and not B-PASS: navtest reads A (sec. 12). If neither passes HO: no navtest read; the named blocker is the next arm above.

### 9.3 The committed zero-training fallback for an ADVERSE guard: inference re-weighting
S_k^w = p_NC^(w1) x p_DAC^(w2) x (5 p_TTC + 2 p_C + 5 e_EP)/12, (w1, w2) from {1, 2, 4}^2, chosen by the sec. 7 rule on the OOF
table (PUBLISHED precedent: Hydra-MDP W, DAC 91.7 -> 96.1, arXiv 2406.06978 p.4). Its multiplicity (9 cells) is disclosed.

### 9.4 Forbidden reading
A G that clears its bar while the guard fails is NOT a pass. A sample pass with a CV failure is NOT a pass. No outcome is
reported as anything but its row.

## 10. Controls (each can FAIL; any FAIL = INVALID; known values from `design_inputs/`, re-computed masked at build)

| control | what | must read |
|---|---|---|
| C-ID | m = +inf (pick = own) | G = 0.0 EXACTLY on every token of every read |
| C-MASK | argmax of `e9_rank(sel_score_v3)` over the dumped survivors (`ceil_keep` AND `r8_emit_keep` AND `reach_keep`) vs A1's `sel_idx` (definition corrected at seal, sec. 2) | 100 % agreement (bank, sample, navtest; MEASURED 1.0 on bank / s0 / s1 at the re-dump). MUT: the WRONG rank key (argmax of the base `sel_score` over the survivors) -> agreement <= 0.95 (MEASURED 0.895 / 0.918 / 0.912). The draft's mutation (drop the masks) cannot go red on A1, because the masks keep all 149 candidates (MEASURED 1.0 with the masks dropped); it is reported, not judged |
| C-FAN | the mask re-dump vs the banked fan and q | `anchor_traj`, `sel_idx`, `sel_score`, `refined_logits`, q bit-exact on 100 % of tokens on the same device class; MUT: a changed inference seed must FAIL |
| C-FORM | the aggregator on the TRUE sub-scores | reproduces PDMS within 1e-6 on all rows (MEASURED 3.97e-8); the ORACLE-TERMS arm (true sub-scores as predictions, m = 0) reaches >= 0.8 x H_top16 (H_top16 = 10.48, rank key `sel_score_v3`, masked = unmasked, MEASURED `MASKED_KNOWN.json`) |
| C-RED | labels permuted across tokens by a Sattolo derangement (seed 20261204), whole label sets kept | the sec. 7 rule chooses identity (no eligible cell); its m = 0, last-step G_cv has CI-hi < 0 (known value near random-in-top-16, -6.38 by `sel_score_v3`, MEASURED `MASKED_KNOWN.json`) |
| C-UNTR | head at initialisation (Stage B: copy at step 0 + fresh head), m = 0 | G_cv CI-hi < 0; per-term within-token AUC reported |
| C-REACH | reachability, from the actual trainer argv | (i) every new parameter group: finite, NON-ZERO gradient on a real 20-token smoke; (ii) ZERO control: every A1 parameter (Stage B: trunk, perception, map, agents, A1's own decoder) reads gradient EXACTLY 0.0 and holds no optimiser state; Stage A's features are non-grad leaves; (iii) MUTATION: deleting the per-term loss line, or a default-0 loss weight not named in the argv, must turn G-LIVE RED; (iv) every lever flag whose default disables it is named in the argv |
| C-STEP0 (B) | the copy at step 0, fed the emitting pass's own input waypoints, vs A1's dumped q | max abs <= 1e-5 on 200 bank tokens, both seeds; MUT: candidate rows permuted -> FAIL |
| C-FROZEN (B) | A1's state_dict sha256 before vs after training | equal |
| C-PASS (B) | one cache pass with N fold models vs N separate runs, 2-step, 16-token fixture | bit-identical parameters; deliberate regression (a fold model updating on its own held-out fold) -> RED |
| C-FOLD | log-disjointness | every fitting log in one fold; no token in both fit and prediction; train logs n (38 selection-scan u 136 navtest) = empty |
| C-LEAKIN | the feature/cache builder with the metric-cache path made unreadable | features bit-identical; the builder imports nothing from the scorer or the cache (static check) |
| C-DET (navtest) | the navtest re-dump's own pick vs X2's banked seam | bit-exact on 12,146 / 12,146 tokens, both seeds |

## 11. The four families (every read that reaches the sample or navtest)
Computed by the package's paired families tool (`l7ns2/devfam/paired_families_navsim.py` pattern, pick minus own, against the
human log), training-seed-0 picks, both inference seeds, paired log-cluster bootstrap, with n.

| family | rows | NAVSIM sub-scores mapped to it |
|---|---|---|
| LONGITUDINAL | speed MAE, along-track, accel MAE; **distance keeping UNAVAILABLE** (no lead-agent track on the NAVSIM bridge, n 0; a work item) | **EP** (progress), **TTC** (time-to-collision along the path: the nearest computable proxy for distance keeping, reported as TTC, never as headway), **NC** (collision, also LATERAL), **C** (longitudinal accel / jerk bounds) |
| LATERAL | cross-track, heading, yaw rate, curvature | **DAC** (drivable area), **DDC** (direction compliance; not in v1.1 PDMS, reported), NC, C (yaw rate / yaw accel bounds) |
| TACTICAL | trajectory lateral / longitudinal decision correct vs the human log; selection quality: G / H_top16, picks changed, own-gated tokens rescued, per-term within-token AUC on the top-16 | the selection itself is the tactical decision of which candidate to drive |
| STRATEGIC | **UNAVAILABLE** (NAVSIM scores no strategic decision, A1 runs `--no-strategic`, the bridge exports none; n 0) | none |

* The PDMS-oracle picks are FURTHER from the human log on every computable family (E-NS-HEAD, MEASURED); a PDMS-trained head is
  expected to move the same way. **Every separated-worse family row goes to the PI with the PDMS change beside it**; family
  rows do not gate (the committed target is NAVSIM PDMS), the sub-score GUARD does.

## 12. The navtest read (once)
* **Precondition:** a sealed card (this file + an amendment that pins the chosen arm's weights by sha256, its (step, m) cell and
  the pick code by git blob), and the arm's held-out navtrain PASS (sec. 9). Which arm: B if B-PASS, else A if A-PASS, else none.
* **Procedure:** A1's fan, masks, q (and Stage B's scene cache) on navtest, both inference seeds (pod A5000, ~1.7 GPU-h ESTIMATED);
  C-DET; both training seeds' heads pick (4 cells); PDMS of the picks by the pinned harness on the navtest metric cache (pod CPU).
* **SHIP bar:** every cell's paired delta vs A1 own (A1 own 83.3449 / 83.2153) has CI-lo > 0; the mean delta >= 1.0; mean delta >
  2 x max(F_train, F_inf); GUARD on the training-seed-0 cells (none of NC, DAC, TTC, EP, C separated worse). Beside: the result
  against L_D 84.5 (PREREG_NT_DECIDE), H on navtest, the four families.
* **Outcomes:** SHIP -> the head becomes A1's selection read-out (a registry row and a SPEC amendment by the MM); next: Stage C, and
  the head retrained on A1X-C's fans if A1X-C replaces A1. NOT-SHIP -> reported as written; the next arm is the matching sec. 9
  branch (B-CV-ONLY if the sample passed but navtest did not: the transfer branch).

## 13. Launch-gate route (detail in `BUILD_PLAN.md` sec. 4)
No L7-NS-4 training starts without a PASS token from `stack/scripts/launch_gate.py`. New profiles `l7ns4-a-s0`, `-a-s1`,
`-a-red`, `-b-s0red`, `-b-s1` in a new module `stack/scripts/l7ns4_gate.py`, plugged in as REFe's head-only trainers are
(`refe/launch_gate.py:1448-1470`), so no existing profile fingerprint moves. Stage B binds `--init-from` by content to A1 EMA md5
0dcb5056... (the `refcv8-mapft` freeze-all-but route, `launch_gate.py:1244-1300`). The gate patch is a closure change: it lands
only after A1X-C's and E3's tokens are minted and their runs launched.

## 14. Compute (A5000 24 GB shared pod; Thor NOT used)

| item | GPU-h | CPU-h | class |
|---|---|---|---|
| A: mask + q re-dump of bank (5,000) and sample (2 x 2,089), on the DEV BOX (the bank's device; K5 found cross-device fans differ) | ~1.3 (dev box 4060; ~0.6 if on the A5000) | - | ESTIMATED from MEASURED 0.25 s (A5000) / 0.511 s (4060) per token |
| A: all fits (nested, 2 seeds, A-PDMS, RED, HGB re-run) | <= 1 | ~3 | ESTIMATED (0.34 M-param MLP on 160,000 rows; HGB re-run MEASURED 782 s per L7-NS-3) |
| B: bank extension (15,000 tokens) | ~1.0 | ~19 | rates MEASURED (sec. 5), totals ESTIMATED |
| B: scene-tensor cache (20,000 + 4,178 sample) | ~1.7 | - | ESTIMATED at 0.25 s/token; size ~2 MB/token = ~50 GB UNVERIFIED (build step B0 measures) |
| B: training, all arms (cached route) | ~3-6 | ~1 | ESTIMATED, UNVERIFIED until the G-LIVE smoke measures s/step |
| B: training if caching is infeasible (on-the-fly A1 forward) | ~20-33 | - | ESTIMATED |
| OOF + held-out passes | ~1-2 | ~1 | ESTIMATED |
| navtest read | ~1.7 | ~1-8 (picks only / full fan at 1.17 cpu-s/token) | ESTIMATED from MEASURED rates |
| **total, cached route** | **~10-14** | **~30** | ESTIMATED |

All GPU work runs under `flock /workspace/locks/gpu.lock` in resumable units of <= 1 h, yields to `PRIORITY_refcv9`, and goes
ahead of REFe Level 3's long units by the agreed order (short jobs first) (`/workspace/SHARING.md`, read 2026-12-04). Pod CPU is
contended: cgroup quota 7.65 cores, memory limit 50 GB (MEASURED `cpu.max` 765000/100000, `memory.max` 49,999,998,976 B);
REFe's `l3_train.py` held ~5.5 cores and 17.3 GB RSS at the read. Label building therefore uses <= 3 workers.

## 15. Open items the MM closes before sealing
*Closed by the MM at seal, 2026-12-04 (items 1, 2, 4), or deferred with a rule (items 3, 5):*
1. **CLOSED.** Re-dump finished 2026-12-04T22:02:53Z (`REDUMP_DONE.json`): C-FAN bit-exact on bank (5,000), sample s0 (2,089)
   and s1 (2,089), sel_idx agreement 1.0, max endpoint difference 0.0 m; C-MASK 1.0 on all three. Known values on the masked
   survivors (masked = unmasked: every token keeps 149): H_top16 **10.48**, random-in-top-16 **-6.38**, own-in-top-16 100 %,
   H all 13.02, own 85.98, by A1's rank key `sel_score_v3`. The 0.895 level is the wrong-rank-key mutation, not a mask effect
   (sec. 2, sec. 10 C-MASK). K = 16 and the top-32 training subset stay fixed, as written.
2. **CLOSED.** The A-CV (c) comparator is pinned in code at blob `fb9baeb26bd293cf3a40f93319b750bd43961d2f`.
3. **DEFERRED, with a rule.** Stage B's module list and forward from `refc.py` (sec. 6.2) and the exact cached tensors are
   pinned in a dated amendment to this card BEFORE any Stage B training step runs. Stage A does not depend on them.
4. **CLOSED: Stage A is gated** (sec. 13); every arm-seed runs from a launch-gate PASS token.
5. **DEFERRED, with a rule.** Stage B's frames default to a read-only copy of the 600 logs' v2ep files from Thor once Thor's
   scored E3 read has ended (no GPU, no queue change). A pod-side download would need the PI's decision. Either is fixed
   in the same amendment as item 3, before any Stage B data.

## 16. What this does not answer
One A1 training seed (H-ESTIM-SEED-1); in-pool reads carry no inference floor; the sample is a reused evaluation set with
winner's curse in A1's favour; the head is trained on EMA-12,478's fans and must be retrained for any other A1 checkpoint
(A1X-C); NAVSIM PDMS is non-reactive open loop; distance keeping and STRATEGIC are not computable on this bridge.

## 17. Forbidden after any L7-NS-4 number exists
Changing K, the training subset, the terms, the aggregator, the m grid, the epoch/step grids, the folds, the bank draw, the
bars, the guard, the controls or the outcome table; adding a seed, a fold count, a margin or a weighting and reporting the
better one; reading navtest before sec. 12's precondition holds, or more than once.
