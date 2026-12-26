# REFCV10_PLAN: making the hierarchical refc line drive at DiffusionDrive level and above

* **For:** the PI, via the Master Mind. **Question (PI, verbatim):** *"Im missing our big plan to progress with diffusion drive like systeme. Are planning a refcv10 and what will we be improve to finally achieve high quality results"*
* **Written:** 2026-12-04 by a Research Lab design agent (Architecture & Inference), read-only. Nothing was trained, rolled or launched. Repo files read from the git mirror, `agent/arch-inf-20260803` at `3c310d19` (2026-12-04 18:54 +0100).
* **Status: PLAN (DRAFT).** Every bar below is a proposal. The MM seals each stage's card by sha256 before that stage produces data. This file seals nothing.
* **Evidence classes:** MEASURED (ours, artifact path) · PUBLISHED (paper, library key) · INHERITED (our doc, not re-verified here) · ESTIMATED · HYPOTHESIS. "Re-verified" means I re-read the raw JSON in this session.
* **Tier:** every PDMS is NAVSIM v1.1 PDMS x100, **T1-family (non-reactive open loop, the model's own plan tracked against logged agents)**, on all 12,146 navtest tokens / 136 logs, unless it says "sample". The "sample" is the 2,089-token navtrain selection sample (30 logs). It is a development read and never a driving number.

---

## Executive summary (one page)

**Yes, there is a refcv10. It is the hierarchical refc model trained in-domain on NAVSIM navtrain, the "A1" base, plus three things DiffusionDrive and REFe have and refc lacks:**
1. REFe's PDM-target scorer, built into the model.
2. A scene-grounded BEV under the planner's waypoint attention, with labels.
3. Training long enough.

**It also wires the hierarchy so that its contribution can be measured, and it carries a pre-registered ablation that proves or refutes that the hierarchy earns its place.**

**Where we stand (navtest PDMS)**

| model | PDMS | class |
|---|---|---|
| DiffusionDrive v1 | 88.1 | PUBLISHED |
| DiffusionDriveV2 | 91.2 | PUBLISHED |
| REFe P6 (ours: flat, 4 cameras, frozen DINOv3) | 91.20 [90.41, 91.98] | MEASURED |
| REFe C1 (best REFe; not adopted) | 92.55 [91.80, 93.26] | MEASURED |
| **A1 = refc retrained 2 epochs on navtrain** | **83.28** (s0 83.34 / s1 83.22) | MEASURED, re-verified |
| refcv7 / refcv8 / WiSE blend (zero-shot, PhysicalAI-trained) | 70.20 / 57.84 / 72.78 | MEASURED |
| refcv9 E3 | never scored on NAVSIM; PhysicalAI verdict due tonight | — |

**What we learned 12-03 and 12-04 (all MEASURED, 12-03/04)**
* **In-domain data was the biggest lever: +13.13 PDMS** (A1 minus A0, separated at both inference seeds).
  * The hierarchical refc now drives at the level of a camera-only TransFuser (83.8, INHERITED). The verdict is UNDERTRAINED.
  * A1 saw about 0.2 M samples. DiffusionDrive v1 saw about 10 M (ESTIMATED from its published recipe) and REFe P6 2.6 M (MEASURED).
* **The remaining gap is 4.8 PDMS to DiffusionDrive v1 and 7.9 to DDv2 / P6.** By sub-score against DD v1 (A1, seed 0):
  * DAC −3.2 (drivable-area compliance);
  * TTC −3.2 (time to collision);
  * EP −3.6 (ego progress);
  * NC −1.3 (no collision).
* **The planner's grounded BEV attention is load-bearing.** Knocking it out costs A1 **23.37** PDMS. On navtrain, however, the BEV it samples never had a map label.
* **A1's own 149-candidate fan holds a plan 10.09 PDMS better than the one A1 picks** (an oracle ceiling on the sample). Four zero-training re-rankers recovered about 1 of it at most.
  * ⇒ Selection must be TRAINED on PDM targets. That is REFe's largest measured lever (+3.79 [+3.05, +4.54]).

**refcv10 levers, ranked by measured effect (§3)**
* **L2 — a trained per-term PDM scorer on the model's own fan.** Adopt REFe here.
  * Expected **+2 to +4.5 PDMS** (ESTIMATED from REFe's matched steps).
  * Method-matched arithmetic: A1 83.28 plus REFe's scorer step (+4.53) ≈ **87.8, about DD v1** (ESTIMATED).
* **L3 — supervise the BEV that the decoder samples** with NAVSIM map and agent rasters (TransFuser's auxiliary task), with the grounded attentions trained open.
  * Targets the DAC deficit. The effect is not priced (HYPOTHESIS).
* **L1 — length.** A1X-C is already approved and queued.
  * The sample curve says about +0.4 to +0.7 PDMS per further doubling (ESTIMATED, sample). A full run at DD/REFe sample scale is HYPOTHESIS.
* **Later:** planning gradient into the trunk (probe first), cameras (an E-FOV upper bound first), DDv2-style RL post-training (+2.1 PUBLISHED on DD), and a backbone swap only if L2 and L3 stall.

**The hierarchy**
* refcv10 gives the tactical layer a job the planner cannot do alone: a **predicted goal point or maneuver that conditions both generation and selection**.
  * It must stay information-disjoint from any situation classifier.
* It re-enables the strategic layer (unpaused 11-16) on the nav command.
* **Two zero-training probes on A1 run first:**
  * a tactical knockout;
  * a tactical oracle-headroom read.
  * If a perfect tactical input buys less than 1 PDMS, the wiring is redesigned before any hierarchy arm is trained.
* The main run carries a **matched H-OFF arm at two seeds**. A hierarchy gain is claimed only if H-ON minus H-OFF has CI-lo > 0 and the gain exceeds twice the seed floor.

**Bars (proposed; §4)**

| bar | condition |
|---|---|
| R10-DD | navtest ≥ 88.1 AND separated above A1X-C |
| R10-SOTA | ≥ 91.2 |
| HIER-1 | the hierarchy gain clears the seed floor |

* Four families on every read.
* A training-seed replicate for every lever claim.

**Tonight's E3 verdict changes one design input (§4.2)**
* **E3 PASS:** refcv10's BEV is refcv9's banded map head, retrained on NAVSIM labels, plus one zero-shot E3 navtest read.
* **E3 FAIL:** refcv10 uses A1's own BEV branch with NAVSIM labels, and the refcv9 levers stay a PhysicalAI line that competes for Thor.

**PI asks (§5)**
1. Thor order after E3.
2. About 70 Thor-h for two Stage-2 lever arms, plus a replicate.
3. Faster compute for the Stage-3 main run (Thor alone: 8 epochs ≈ 127 h, 25 epochs ≈ 396 h, ESTIMATED).
4. The refcv10 architecture go.
5. Four small read go's.
6. A possible 4-camera navtrain re-extract or download.

---

## 1. Where we stand, measured

### 1.1 The standing table

**External references and REFe**

| model / arm | navtest PDMS x100 | sub-scores x100 | class | artifact (primary) |
|---|---|---|---|---|
| DiffusionDrive v1 (camera + LiDAR, ResNet-34, navtrain 100 ep) | **88.1** (no interval) | NC 98.2 · DAC 96.2 · TTC 94.7 · C 100 · EP 82.2 | PUBLISHED, 2411.15139 Tab. 1 p.6 (library key `2411.15139`, sha256 `6ad4f8a3…`); values as read from the PDF by `WORKS_RECIPE.md` (INHERITED read, PUBLISHED source) | `TanitAD Research Lab/Library/papers/2411.15139_…pdf` |
| DiffusionDriveV2 (v1 + RL + selector) | **91.2** (no interval) | NC 98.3 · DAC 97.9 · TTC 94.8 · C 99.9 · EP 87.5 | PUBLISHED, 2512.07745 Tab. 1 p.7 (`2512.07745`, `076ce47e…`) | same Library; our analysis `…/2026-09-05-diffusiondrive-v2-analysis/RESULT.md` |
| **REFe P6** (paper-faithful, 4 cameras, frozen DINOv3 ViT-L + LoRA, online PDM scorer) | **91.20 [90.41, 91.98]** | NC 98.85 · DAC 97.95 · EP 87.03 · TTC 95.08 · C 100.00 | MEASURED (registry; one training seed; deterministic planner) | `Project Steering/MODEL_REGISTRY.md` §14.3; `TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/raw/2026-11-09-p6-navtest-read/P6_RESULT.md` (`level_ci.json`) |
| **REFe C1** (P7 + 2,000 steps on optimised-driver labels), LQR-tracked | **92.5548 [91.7982, 93.2579]** | NC 98.80 · DAC 98.22 · TTC 95.33 · EP 89.72 · C 99.98 | MEASURED; verdict **GUARD-FAIL (TM+C), NOT ADOPTED**; transparent-frame −2.31 vs C0 | registry §14.6; `…/2026-09-20-refe-plan/raw/2026-11-20-p5c-read/read.json`, `VERDICT.txt` |
| ⚠ the brief's "C1 tracked 92.67" | 92.6706 [91.9481, 93.3795] is **C1r**, C1's seed-1 replicate. The SCORER-FT matched control C (C1 + 1,000 steps) also reads 92.67 [91.90, 93.40]. C1r − C1 = +0.1158 (R-NULL) ⇒ REFe seed floor F_REFe = 0.1158. **C1 (92.55) stays the quoted REFe best** | — | MEASURED | registry §14.6 rows "seed replicate C1r", "SCORER-FT P" |
| logged human future (ceiling reference) | 94.55 [93.78, 95.23] | — | MEASURED (our harness) | registry §14.6 |

**The refc line**

| model / arm | navtest PDMS x100 | sub-scores x100 | class | artifact (primary) |
|---|---|---|---|---|
| refcv7 step 50,400, LEGAL inputs (PhysicalAI only, zero-shot) | **70.2048 [68.55, 71.82]** | NC 89.81 · DAC 87.37 · EP 68.27 · TTC 79.13 · C 99.94 | MEASURED | registry §15.4; `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/raw/milestones/step50400/thor_scores/navtest/summary_navtest_vmaxoff_legal.THOR.json` |
| refcv8 EMA-48,852 (shipped), zero-shot | **57.84 [55.79, 59.86]** (s1 57.92) | NC 85.31 · DAC 76.84 · TTC 77.15 · EP 52.07 · C 99.52 | MEASURED; N1 FAIL (−3.98 vs STOP), N4 FAIL (−12.36 vs refcv7). Re-verified cross-backend: the pod reads 57.8219 / 57.8588 (`X3_VERDICT.json` `PDMS.r8off`) | registry §16.4; `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-21-refcv8-navtest-read/result/` |
| refcv8 WiSE blend θ0.5 (0.5·refcv7 + 0.5·refcv8, no training) | **72.78 / 72.90** (s0 / s1) | NC 92.30 · DAC 88.28 · TTC 84.00 · EP 67.85 · C 99.99 (s0) | MEASURED | registry §16.8; `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-21-refcv8-wiseft/result/stage2_navtest/` |
| **A0** = θ_DEC (refcv8 decoder blend; A1's init) | **70.1513** (70.0815 / 70.2211) | NC 91.75 · DAC 86.77 · TTC 82.87 · EP 64.34 · C 99.95 (s0) | MEASURED, **re-verified** | `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-02-nt-a1-navtest-read/results/x2_pod/verdict/X2_VERDICT.json` |
| **A1** = `nt-a1-s0` EMA-12,478 (θ_DEC + 2 epochs on navtrain, refc architecture unchanged) | **83.2801** (83.3449 / 83.2153) | NC 96.95 · DAC 93.03 · TTC 91.55 · EP 78.65 · C 100.00 (s0) | MEASURED, **re-verified**. A1 − A0 **+13.26 [12.16, 14.40]** (s0), **+12.99 [11.85, 14.19]** (s1), separated at log and drive level. Verdict **UNDERTRAINED**: plateau gap 1.08 > 1.0; D 0.697; **D_M 0.918** ("keep the refc trunk, port the PDM scorer first"); residual to REFe P2 88.99 = 5.71 | same file; registry §18 |
| A1 with the `bev_wp` gates zeroed (X3) | **59.91** (60.26 / 59.56); cost **+23.37** | DAC 93.03 → 71.44, EP 78.65 → 56.93 (s0) | MEASURED, **re-verified**; refcv8 knocked 43.82 (cost 14.02) | `…/results/x3_pod/verdict/X3_VERDICT.json` |
| A1 fan oracle (best of 149 candidates, ground-truth pick), **sample, not navtest** | own 89.67 / 89.46, oracle 99.65 / 99.66, **H 10.09** | gap EP 12.02 · TTC 8.57 · NC 2.68 · DAC 2.01 · C 0 (s0) | MEASURED, **re-verified**; an oracle CEILING, never a capability | `…/results/fanhead_pod/verdict/FANHEAD_VERDICT.json` |
| **refcv9 E3** (K2DC02 recipe, 73,280 steps, warm start refcv8 EMA-48,852) | **never scored on NAVSIM** | — | Its bars are perception bars and PhysicalAI T1 bars (`REFCV9_DESIGN.md` §5.2). **Final verdict PENDING (tonight).** | `TanitAD Research Lab/Architecture & Inference/Research/2026-10-27-perception-redesign/e3/` |

**refcv9 E2 and D1 (PhysicalAI)**
* E2 was REFUTED → NO-GO.
  * Map primary `nf_swedge_prec_lv_5_20` (T0, default cut): K2 0.4137, K2DC02 **0.4066**, K2DC02s1 **0.4602**, against K0 **0.7505**. MEASURED.
  * Sources: register `H-R9-E2`, `H-R9-E2-K2DC02`, `H-R9-E2-K2DC02S1`; `…/e2/read_K2M1N20/read/E2_VERDICT.md`, `…/e2/read_K2DC02/`, `…/e2/read_K2DC02s1/`.
  * E3 fired by PI acceptance (`H-R9-E2-ACCEPT`).
* D1 early branch: **CONTINUE**. Map primary 0.4954 against K2 0.4066. MEASURED, `…/e3/d1read/result/read/D1_VERDICT.json`.

**Floors and a reference** (MEASURED, `X2_VERDICT.json` `floors`; registry)
* STOP 61.82.
* Constant velocity 20.65.
* PRIOR_ha0p 58.66.
* **Camera-only TransFuser (LTF)**, 3 front cameras stitched to 1024x256, ResNet-34, trained on navtrain: **83.8** (83.5 ± 0.6 over 3 seeds).
  * INHERITED: cited as PUBLISHED in `…/2026-10-21-nt-decide/DESIGN_AND_COSTING.md`.
  * Primary is the NAVSIM paper `2406.15349`, banked `d3bc66d3…`, not re-read here.

### 1.2 Three facts the table implies

**1. The gap left to DiffusionDrive is now in sub-scores we can name** (A1 seed 0 minus reference)

| term | vs DD v1 | vs P6 |
|---|---|---|
| NC | −1.25 | −1.90 |
| DAC | −3.17 | −4.92 |
| TTC | −3.15 | −3.53 |
| EP | −3.55 | −8.38 |
| C | 0.00 | 0.00 |

* MEASURED for A1 and P6; PUBLISHED for DD.
* Turns are weaker than straight driving: A1's turn cell reads 78.99 and its straight cell 85.55 (s0), a **−6.6** deficit (MEASURED, `X2_VERDICT.json` `cells`).

**2. A1 is trained on a sliver of DD's data exposure.**

| model | samples seen | class |
|---|---|---|
| A1 | 12,478 steps × batch 16 = **199,648** (2 epochs of 99,824 tokens) | MEASURED from the argv `stack/ops/runs.d/nt-a1-s0.argv.json` |
| REFe P6 | **2,575,925** sample-passes | MEASURED, registry §14.3 / `SPEC_P6` |
| DD v1 | ≈ **10.3 M** (100 epochs × 103,288) | ESTIMATED from its PUBLISHED recipe |

A1 started from a PhysicalAI-pretrained refc, so the ratio overstates the deficit. The direction is not in doubt.

**3. A1's NAVSIM numbers sit beside REFe's matched steps.**
* A1 83.28 ≈ REFe without its scorer 84.46 (D_M 0.918).
* REFe then gained, MEASURED (`Project Steering/GOALS_AND_CLAIMS.md` `D-REFE-SFT-4`, `D-REFE-P2-R2`, `PREREG_P6 RESULT`):
  * **+3.79** from a PDM-target scorer;
  * +0.57 from a joint fine-tune;
  * **+2.38** from a full retrain with online PDM labels on its own proposals.
* That ladder is the cleanest existing map of what refc's selection is missing.

---

## 2. The causes, ranked by measured effect (G1–G6 re-verified)

The source is `GAP_ANALYSIS.md` (12-02). Each load-bearing number was re-read at its source. **Two of its readings changed after 12-02.**
* G5's "the gates are nearly shut" is superseded: X3 measured the branch load-bearing. A weight-scale reading is not a function reading.
* G1's "never scored" is superseded: X2 scored it.

| rank | cause | measured size now | class / where re-verified | status vs 12-02 | what DD / REFe do |
|---|---|---|---|---|---|
| **1 (cashed)** | **G1 domain / data** | **+13.13** (A1 − A0, navtest). Plateau not reached: sample EMA means 80.57 / 85.43 / 88.49 / 89.22 / **89.57** at steps 1,560 / 3,120 / 6,239 / 9,359 / 12,478 | MEASURED, `X2_VERDICT.json` `selection`, re-verified | Was "never scored"; now the largest MEASURED lever, already taken. Residual = UNDERTRAINED | DD: navtrain, 100 epochs. REFe: navtrain, 25 epochs |
| **2** | **G3 selection** | Fan ceiling **H 10.09** (sample; oracle). The gap sits in EP and TTC. The own pick ties the fan's best on 41 % of tokens. Within-token Spearman of A1's score against PDMS is 0.50 | MEASURED, `FANHEAD_VERDICT.json`, re-verified | Sharper than 12-02; zero-training routes are exhausted (row below) | DDv2: sub-score selector + RL. REFe: per-term scorer trained on NAVSIM PDM labels of its own proposals |
| | zero-training re-rankers on A1's fan | L7-NS-0 **FAIL** (G ≈ +0.3); L7-NS-1 **WEAK** (mean +0.96, one cell separated); L7-NS-2 **FAIL** (train-bank does not transfer); L7-NS-3 **PARTIAL** (in-pool +1.19 / +0.80). Every human-log family row is separated worse | MEASURED, `…/results/l7ns{0,1,3}/…VERDICT.json`, `…/l7ns2/devbox/L7NS2_VERDICT.json` (register rows read) | New | — |
| | REFe's own post-hoc heads on C1's frozen trunk | DATA-SCALE NULL-CV (both levers), SHMLP NULL, EPHEAD ADVERSE. Level 2 (trainable scoring decoder) and Level 3 (trunk LoRA) are running, unread | MEASURED by REFe (register `H-REFE-DATASCALE-1`, `H-REFE-SHMLP-1`, `H-REFE-EPHEAD-1`, `H-REFE-LEVEL2-1`, `H-REFE-LEVEL3-1`); INHERITED here | New: **post-hoc heads on frozen features fail on REFe too**. ⚠ C1's scorer was already PDM-trained and A1's never was, so A1 sits where u400 started (+3.79) | — |
| **3** | **G5 grounding (BEV under the waypoint attention)** | Knocking out `bev_wp` costs A1 **23.37** and refcv8 14.02 (both seeds, separated). Scaling the trained gates by k ∈ {0.5, 2, 4} loses 1.5–17.5 on the sample: no zero-training gain | MEASURED, `X3_VERDICT.json` (re-verified), `GATEK_VERDICT.json` | **Reading reversed**: the channel is live. The open question is what the BEV *contains*. On A1, map supervision was off (`--map-min-coverage 0.0`; 12 map-only parameter groups admitted dead and confirmed zero-gradient, `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-nt-a1-zerograd/README.md`) | DD: waypoint-indexed sampling of a camera+LiDAR BEV that is SUPERVISED by BEV semantic segmentation and boxes. DD's own ablation prices grounding at **+32.0** (55.1 → 87.1) (PUBLISHED, DD1 Tab. 3, re-read from the rendered PDF by `GAP_ANALYSIS.md`) |
| **4 (unpriced)** | **G4 planning gradient into the trunk** | refcv7: trajectory loss = **0.016 %** of the trunk update (agent 50.1 %, box3d 35.7 %, map 0.014 %). **A1: not measured**, although its argv records grad shares (`--grad-share-at 1000,6250,12450`) | refcv7 INHERITED (P-GRAD via R8-WHYPOOR); A1 UNVERIFIED | Unchanged | DD/TransFuser train trunk and planner jointly. REFe P2/P6 un-detach the scorer context so the PDM loss reaches LoRA (P2 +0.57 [+0.02, +1.18], a bundle) |
| **5 (unpriced)** | **G1b sensors / backbone** | No measured share. D_M 0.918 says the method-matched residual after data is mostly the scorer. A1 83.28 ≈ LTF 83.8. A1 sees one 416x1024 stitch of L0/F0/R0, **0.63×** REFe's angular resolution, with no rear camera | MEASURED (D_M); INHERITED (LTF; the stitch geometry from `DESIGN_AND_COSTING.md` row 2) | The E-FOV probe registered in `PREREG_NT_DECIDE.md` as optional was never run | DD: 3 front cameras 1024x256 + LiDAR. REFe: 4 cameras 512x960 each, per-camera PETR rig, frozen DINOv3 ViT-L |
| **6 (moot in-domain)** | **G2 decoder drift** | refcv8 lost 12.36 against refcv7; a decoder-only blend recovered +12.97 (navtrain sample) | MEASURED, registry §16.4 / §16.11–16.12 | Moot for the navtrain line: A1 started from θ_DEC and in-domain training dominated. **Live only if E3 (warm start from the drifted EMA-48,852) becomes an init** | DD trains once from scratch |
| **7 (zero so far)** | **G6 hierarchy** | **0 measured.** R8-ORACLE (T0, PhysicalAI): a PERFECT tactical layer buys S6 ADE +0.0427 [−0.1091, +0.1969] / +0.0916 [−0.0508, +0.2464] m, not separated. On NAVSIM, A1's TACTICAL family improved with data (lat +7.6 pp, lon +15.4 pp vs A0), but **no NAVSIM ablation of the hierarchy exists**; the strategic layer is off (`--no-strategic`); STRATEGIC is UNAVAILABLE on the bridge (n 0) | MEASURED, register `R8-ORACLE REGISTERED RESULT`; `X2_VERDICT.json` families | Unchanged | DD and REFe have no hierarchy |

**Where each sub-score deficit comes from** (my reading of the measured split; the mapping itself is HYPOTHESIS)
* **EP and TTC** are mostly **selection**.
  * Fan headroom by term: EP 12.0, TTC 8.6 (sample).
  * On the 5,000-token train bank: EP +16.87, TTC +5.92 (MEASURED, `l7ns4/design_inputs/BANK_DESCRIBE.json` via the L7-NS-4 card §2).
* **DAC** is **grounding plus selection's safety gate**.
  * Knocking out `bev_wp` drops DAC 93.03 → 71.44.
  * Tokens where A1's own pick is gated (NC×DAC < 1) carry 7.59 of the bank's 13.02 headroom.
* **NC** is agents plus grounding.

---

## 3. refcv10 levers, ranked

**Ranking rule (Rule Zero 5).** Rank by the largest measured or published effect still to be won. The data lever (+13.13) is already won and is the base: **refcv10 trains in-domain on navtrain, which is non-negotiable.** The levers below are what comes on top of it.

### L2 — Trained per-term PDM selection on the model's own fan (G3). ⭐ Largest expected remaining gain. **Adopt REFe.**

**Mechanism.**
* A scorer reads the candidate's decoder query and the scene and predicts **NC, DAC, TTC, C, EP**, with DDC as an auxiliary only.
* The labels are the NAVSIM v1.1 PDM sub-scores of each of the model's own candidates.
* The pick is aggregated by the NAVSIM formula NC·DAC·(5 TTC + 5 EP + 2 C)/12.

**Two forms, in this order**

| form | what it is | status |
|---|---|---|
| (a) **L7-NS-4** | a post-hoc head on frozen A1 | PI go 12-04; card drafted, not sealed; Stage A mask re-dump queued on the dev box |
| (b) **R10-SCR** | the same per-term scorer **inside refcv10's training**, labelled **online on its own fan** (lag 0, REFe P6's form), with the scorer context un-detached so the PDM loss reaches the decoder query and the BEV | new; Stage 2 arm |

**Expected effect**
* Ceiling: H 10.09 (sample, MEASURED).
* REFe precedents (MEASURED by REFe):
  * scorer-only fine-tune on PDM targets: +3.79 [+3.05, +4.54] (u400 vs the route-fixed deploy);
  * full retrain with online own-proposal labels: +2.38 [+1.70, +3.05] over P2 (a bundle).
* DDv2 (PUBLISHED, `2512.07745` Tab. 9): selector alone +1.0 on DD v1.
* Hydra-MDP (PUBLISHED, `2406.06978` p.4): per-sub-score targets beat one distilled PDM score by 2.8 PDMS.
* ⇒ **ESTIMATED +2 to +4.5 PDMS on refc**, the range of REFe's matched steps. Its transfer to a diffusion fan is HYPOTHESIS.
* The method-matched anchor: A1 83.28 + 4.53 (REFe's 84.46 → 88.99 scorer step) ≈ **87.8** (ESTIMATED).

**What DD / REFe do**
* DDv2: a coarse-to-fine selector over 800 candidates, BCE per sub-score + a margin-rank loss, the PDMS formula on predictions.
* REFe P6: 6 heads, the `navsim_v1` rule, labels from the PDM simulator on each sample's own proposals, online.

**Cost**

| item | cost | class |
|---|---|---|
| L7-NS-4 | ~10–14 A5000 GPU-h + ~30 CPU-h | ESTIMATED in its card §14 |
| R10-SCR: one 2-epoch warm-restart arm on Thor | ≈ 31.7 h (A1's MEASURED 9.146 s/step) + the online-label overhead | — |
| online-label overhead: full-fan scoring at 1.17 cpu-s/token × batch 16 ≈ 19 cpu-s per step, ≈ 2.4 s per step on 8 workers | ≈ +25 %, **≈ 40 Thor-h** for the arm | ESTIMATED from the MEASURED pod rate in `fanhead_pod/provenance/score_s0.out` (via the L7-NS-4 card) |
| navtrain metric cache for 99,824 tokens at 3.12 s/token | ≈ 87 CPU-h | ESTIMATED from the MEASURED rate in `l7ns2/smoke_data/SMOKE_MEASUREMENTS.json`; unless REFe's navtrain cache can be reused (UNVERIFIED) |

**Risks**
* **The safety-for-progress trade.**
  * REFe's rank losses: −0.90 and −2.55, TTC/NC/DAC adverse.
  * L7-NS-1 bought TTC with EP.
  * ⇒ Per-term pointwise heads, never a rank loss, plus a guard that fails the arm on ANY separated-worse sub-score.
* **The human-likeness trade.** PDMS-best picks are further from the human log on every computable family (E-NS-HEAD, MEASURED).
  * ⇒ Families are reported beside PDMS on every read, and every separated-worse row goes to the PI (`pi-report-every-failing-row`).
* **Thor CPU may not keep up with online labels.**
  * ⇒ Fall back to lagged labels (lag ≤ 625 steps), stated in the arm's argv.

**Cheapest discriminating experiment:** L7-NS-4 Stage A, then Stage B. Both are already approved.
* B-PASS says PDM-target selection transfers to refc.
* B-NULL says the frozen scene tensors do not carry the margin. R10-SCR, which un-detaches the context, is then the decisive test.

**Rules check**
* The labels use the PDM simulator: privileged at label time, admissible.
* At inference the scorer reads only A1's own tensors.
* It adds no goal input and no ego channel.
* `assert_no_situation_feed()` exists (`stack/tanitad/refs/refc.py:2517`, per the L7-NS-4 card).

### L3 — A supervised, scene-grounded BEV under the waypoint attention, with the grounded attentions trained open (G5). ⭐ Targets DAC.

**Mechanism.**
* Add a **BEV semantic head** on the BEV that `bev_wp` samples, the `map_hires_pool` branch. In the E3-PASS branch it is refcv9's banded M1N20 head instead (§4.2).
* Supervise it with NAVSIM rasters built at label time from the nuPlan map and the OpenScene annotations: drivable area or road, walkway, lane centreline, static objects, vehicles, pedestrians. These are TransFuser's BEV-semantic classes (DD1 Supp. A p.12, PUBLISHED; the NAVSIM devkit builder is UNVERIFIED on our installs).
* Put the loss under the existing map-share dose controller (`H-R9-E2-DOSECTL`, MEASURED to hold its target).
* Train the agent cross-attention on OpenScene boxes, as A1 already does.

**Expected effect**
* **Not priced (HYPOTHESIS).** The bounds that exist:
  * the channel already carries 23.37 PDMS with an UNLABELLED BEV (MEASURED);
  * DD's grounding is worth +32.0 over an ungrounded decoder on a LiDAR BEV (PUBLISHED, ranking only);
  * the DAC deficit is 3.2 to DD v1 and 4.9 to P6 (MEASURED / PUBLISHED).
* **Prediction to pre-register:** DAC rises and the X3 knockout cost rises. A BEV that carries more scene content should make the branch MORE load-bearing (HYPOTHESIS).

**What DD / REFe do**
* DD: TransFuser's BEV (camera + LiDAR) trained with BEV semantic segmentation and 3D boxes, then sampled at the candidate's waypoints.
* REFe: **no BEV at inference**. P7's drivable-area auxiliary head did not help: −0.12 [−0.51, +0.28] vs P6 (MEASURED).
* ⚠ That REFe null is a warning: an auxiliary head alone is not a lever. The difference here is that refc's decoder **samples** this BEV at its waypoints, a measured load-bearing path. REFe's head fed nothing at inference.

**Cost**
* One 2-epoch warm-restart arm on Thor: ≈ 34 h (A1 MEASURED basis, plus about 2 h bind).
* Label build: CPU. It needs the maps that the metric cache already uses (UNVERIFIED location).

**Risks**
* refcv9's E2 lesson: an undosed map loss pulled the shared trunk and cost lateral (MEASURED, `H-R9-E2-ABL` / `-WISE`). Hence the dose controller and a target share sealed in advance.
* The "built, tested, unreachable" class: the head must show a non-zero gradient into the BEV encoder AND the `bev_wp` gates in G-LIVE, with a deleted-loss mutation that goes RED.
* No LiDAR at inference: the BEV stays camera-lifted (vision-only rule).

**Cheapest discriminating experiment:** R10-BEV against A1X-C, the same warm-restart schedule with exactly one lever (§4).
* A zero-training precursor already ruled out gate scaling (E-GATE-K).

### L1 — Training length at DD/REFe sample scale (G1, continued)

**Mechanism.** More in-domain epochs.
* **A1X-C**, a warm-restart continuation of A1 to step 24,956 (4 epochs), is PI-approved (12-03, "Warm-restart continue"), sealed (`PREREG_NT_DECIDE_AMENDMENT2.md`, `…AMENDMENT3.md`) and queued on Thor behind E3.

**Expected effect**
* Per doubling of steps on the sample: +4.86 → +3.06 → +1.08 (MEASURED from the selection means).
* A further doubling to 24,956 at the same decay: **≈ +0.4 to +0.7 PDMS (sample)** (ESTIMATED).
  * It is a matched-step ratio, not an exponent.
  * It extrapolates exactly 2× beyond the fitted range, the limit the programme allows.
  * The warm restart changes the trajectory, so this is a guide only.
* A full refcv10 run at ≥ 8 epochs or from-scratch scale: HYPOTHESIS.
* ⇒ **Length alone will probably not reach 84.5.** It still matters because every other lever is read on top of it.

**Cost**
* A1X-C: ≈ 31.7 h + ~2 h bind on Thor (INHERITED, `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-03-a1x-build/RUNBOOK.md`).
* A full run on Thor (ESTIMATED from 9.146 s/step at batch 16): **8 epochs ≈ 127 h; 25 epochs ≈ 396 h**.

**Risks**
* Thor `/` had 23 GB free (MEASURED in the runbook). A1X-C needs ~8 GB.
* A long run needs a disk sweep or external storage.

**Cheapest discriminating experiment:** A1X-C itself. Its sealed plateau rule says whether length is still paying.

### L4 — A planning-loss path into the trunk (G4)

**Mechanism**
* (a) Measure the trajectory and scorer share of the trunk update on A1.
* (b) If it is still ≪ 1 %, apply the K2DC dose controller (built and MEASURED to hold a target) to the **planning** losses, with a target share sealed in advance.
* (c) R10-SCR's un-detached scorer is a second path (REFe P2/P6's route).

**Expected effect:** unpriced. It is a mechanism for L2 and L3, not a PDMS number.

**What DD / REFe do:** DD trains jointly in-domain. REFe trains LoRA through the scorer.

**Cost:** (a) is 0 GPU: read A1's grad-share records from Thor, read-only (UNVERIFIED that they exist).

**Risks:** a forced planning share can starve perception; refcv9 measured the opposite failure.

**Cheapest discriminating experiment:** the read in (a).

### L5 — Cameras: 4 views at REFe resolution (G1b)

**Mechanism.** Replace the one 416x1024 L0/F0/R0 stitch with per-camera tokens for F0, L0, R0 and B0, with per-camera geometry (REFe's PETR rig).

**Expected effect:** unpriced.
* LTF's 3 front cameras reach 83.8 (INHERITED); A1 reaches 83.28. REFe's 4 cameras are bundled with its backbone and scorer.

**Cost.** Trunk compute ≈ ×4.6 by pixel count (4 × 512 × 960 against 416 × 1024, ESTIMATED), and a data rebuild.
* A1's bank holds the stitch only (`DESIGN_AND_COSTING.md` §3).
* Whether the raw camera blobs survive on Thor is UNVERIFIED. A pod-side public OpenScene download has a precedent (REFe Level 3, PI go 12-03).

**Risks:** the largest compute and latency multiplier of any lever (100 ms on Thor is later, results first).

**Cheapest discriminating experiment: E-FOV** (0 training, pre-registered as optional in `PREREG_NT_DECIDE.md` §2).
* Run REFe P6 with B0 blanked and L0/R0 masked outside ±60°. It gives an upper bound on how much REFe *uses* the views refc lacks.

### L6 — RL post-training of the diffusion decoder (DDv2 stage I) + a coarse-to-fine selector (stage II)

**Mechanism.**
* refc's decoder is DD v1's mechanism (R8-DD-CONFORM-1).
* DDv2's head-only intra-anchor GRPO (G = 4, truncated advantage, multiplicative noise, PDM reward) ports directly.

**Expected effect:** +2.1 PDMS on DD (PUBLISHED, derived from DD2 Tab. 9). **Corrected 2026-12-13 (RETR-2026-12-13-L6FACTS):** with the same selector on both sides the split is TTC +2.6, NC +1.1, DAC +0.9, EP +0.7. The first text said "almost all EP (+5.3) and DAC (+1.7)", which is DiffusionDrive against the full V2, selector included.

**Cost:** 10 epochs head-only, plus about 80 PDM-scored chains per scene, which is CPU-heavy (ESTIMATED large; to be costed when L2 lands).

**Risks:** REFe's RL-S1 arms were all killed by the TTC guard (MEASURED, `D-REFE-RLS1-R0`).

**Cheapest discriminating experiment:** after Stage 3 only, as a 1-epoch pilot with the guard.

### L7 — A backbone swap (conditional)

**Mechanism:** a frozen DINOv3 + LoRA trunk (REFe), in place of ResNet-101 at 0.5× lr.

**Expected effect:** unpriced, and X2's D_M 0.918 says keep the trunk.

**Constraint.** P6's frozen ViT-L alone is 306 M parameters. The total of 322 M exceeds the programme's sub-300M line (registry §14.3). A ViT-B variant is a HYPOTHESIS; the DINOv3 model list in `2508.10104` was not re-read here.

**Trigger:** only if refcv10 with L2 and L3 stalls below 88.1 **and** the G4 read shows the trunk is the limit.

### L8 — The hierarchy, wired so that a gain is measurable (G6). ⭐ The thesis lever.

**Why the current wiring cannot show a gain.**
* refc's tactical outputs reach the planner as priors, grafts and selection weights (`REFC_LINE_RECIPE.md` §2).
* R8-ORACLE showed that even PERFECT tactical decisions buy nothing on that wiring (MEASURED, T0, PhysicalAI).
* A layer whose perfect output is worth zero cannot show a gain at any quality.

**What refcv10 changes** (each needs an architecture go and a launch-gate G-DVB entry)
1. **The tactical layer predicts a goal point and a maneuver** at the 4–6 s tactical band (PI horizon bands: tactical ≤ 6 s). Generation and selection consume them:
   * generation: the anchor subset is conditioned on the maneuver, as GoalFlow does (PUBLISHED, `2503.05689`, banked);
   * selection: the scorer reads the goal agreement.
   * The goal is **predicted from vision + the nav command + measured ego motion**, never from a situation classifier, and never from the ego's own future at inference. The CLAUDE.md goal-input rule is checked by `assert_no_situation_feed()` plus an added leak test: *could this goal have been computed from the classifier's output?*
   * The size such a goal path can carry, "goal point +4.7 PDMS against +0.2 for a categorical command", is **INHERITED** from CLAUDE.md. Its primary is not identified, so it decides nothing.
2. **The strategic layer is re-enabled** (unpaused since 11-16). It encodes the nav command and route context, emits a lane-level intent at the strategic band, and feeds the tactical layer only.
   * NAVSIM's 4 s horizon scores little of it, so the STRATEGIC family must be computed on the bridge: port REFe's S_DEC (turn-active command adherence) and S_GOAL (route-progress ratio) instruments (register `H-REFE-LEVEL2-1`, Amendment 4 family set).
   * A turn-cell deficit of −6.6 (MEASURED) is where route intent should show.
3. **A pre-registered hierarchy ablation (HIER-1)** in the main run: H-ON vs H-OFF, at two training seeds and both inference seeds (§4).

**Expected effect:** 0 is the measured prior. HIER-1 exists so that any gain is measured, not asserted.

**Cheapest discriminating experiments, at zero training on A1, before any build**
* **X-TACK** (knockout): cut A1's tactical-to-planner paths at inference.
  * No cost ⇒ A1's hierarchy is decorative on NAVSIM, which is a MEASURED zero.
* **X-TACO** (oracle headroom): inject ground-truth tactical lat/lon decisions, labels from the human log used as a T0 diagnostic.
  * Less than 1 PDMS ⇒ the wiring cannot carry tactical information, and item 1 is mandatory before any hierarchy arm.
* Both run on the sample on the pod.
* Feasibility needs a port of R8-ORACLE's injection path to the R8_LEGAL bridge (UNVERIFIED build).

### L9 — Init rule (G2)

* refcv10 arms initialise from **in-domain** checkpoints (A1 / A1X-C).
* Never from refcv8 EMA-48,852 or E3 (both warm-started from the drifted checkpoint), unless a matched arm tests it (§4.2, the E3-PASS branch).

### Where REFe's recipe should simply be adopted, and where it should not

| adopt as is | do not adopt (or only as a measured arm) |
|---|---|
| navtrain in-domain training at REFe's sample scale (25 epochs over scenes) | the frozen DINOv3 ViT-L backbone: the sub-300M line; D_M says keep the trunk (L7 is conditional) |
| a PDM-target scorer with **per-term** heads on the model's **own** proposals, labelled **online, lag 0**, the scorer seeing the trunk, the `navsim_v1` aggregator at selection (P6) | the privileged DriveRL teacher bank: REFe's student already beats its teacher (91.20 > 89.81, MEASURED); refc's diffusion fan generates its own proposals, DD's way |
| the nav command as input (`--nav-mode command`) | P5-C tracker-aware labels (GUARD-FAIL, transparent −2.31) |
| the harness: pinned NAVSIM v1.1 scorer, all 12,146 tokens, paired log-cluster bootstrap, B_POD backend with its K0-POD identity control | through-trunk rank losses (SCORER-FT T −0.90, P −2.55, both safety-adverse) |
| bf16 + TF32 + compile training regime; cosine, no warm-up (P6) | post-hoc heads on frozen features as the main route (NULL on REFe; ≤ ~1 on A1) |

---

## 4. Staged plan

**Format.** stage → bar (proposed; the MM seals per stage before data) → both outcomes committed → next stage.

**Every read in every stage**
* Four families, NAVSIM-bridge set as in X2:
  * LONGITUDINAL: speed MAE, along-track, accel;
  * LATERAL: cross-track, heading, yaw rate, curvature;
  * TACTICAL: lat/lon decision correct, plus selection quality;
  * STRATEGIC.
* Distance keeping and STRATEGIC are UNAVAILABLE on today's bridge (n 0). **Both are Stage-0 work items, not excuses.**
* Paired log-cluster bootstrap, B 2000, at both inference seeds (refc's sampler: F_inf).
* A training-seed replicate before any lever is called proven (H-ESTIM-SEED-1).
* A launch-gate PASS token for every training run, with G-DVB entries for each new flag.
* G-LIVE proves a non-zero gradient on every new parameter group, with an exact-zero control and a deleted-line mutation.
* The post-run zero-gradient gate.

### 4.1 Stages

| stage | what | machine | when (ESTIMATED) | bar | outcome A → next | outcome B → next |
|---|---|---|---|---|---|---|
| **S0a** | E3 final read (already built, `e3/e3read/HANDOFF_E3READ.md`) | Thor, ~8.6 h | tonight / 12-05 | E3's sealed §5.2 bars | PASS → §4.2 branch P | FAIL → §4.2 branch F |
| **S0b** | **X-TACK + X-TACO** on A1 (0 training; sample, both inference seeds) | A5000 pod (B_POD); ~1 GPU-h + ~3 CPU-h (ESTIMATED from 4,218 rolls in a 17.5-min hold, `fanhead_chain.out`); build ~1 day | 12-05/06 | X-TACO: HEADROOM if mean Δ ≥ 1.0 with log-CI-lo > 0 at both seeds. X-TACK: LOAD-BEARING if cost CI-lo > 0 at both seeds | HEADROOM → the existing wiring can carry tactical information; L8 item 1 is still built, as an arm | NO-HEADROOM (< 0.5 or CI includes 0) → L8 item 1 is mandatory before any hierarchy arm. X-TACK null = **A1's hierarchy is decorative on NAVSIM** (registered as a MEASURED zero) |
| **S0c** | **E-FOV** on REFe P6 (0 training) | A5000 pod ~2 GPU-h + CPU scoring | 12-05/06 | camera upper bound U = P6 − P6(masked) | U ≥ 3.0 → L5 is promoted into the Stage-3 design (data ask §5) | U < 1.0 → cameras deprioritised; refcv10 keeps the stitch. In between → A2 (the ~170° stitch, `DESIGN_AND_COSTING.md`) is the cheap camera arm |
| **S0d** | A1 grad-share read (L4a) | Thor files, read-only, 0 GPU | 12-05 | trajectory + scorer share of the trunk update | < 1 % → the planning-share dose controller goes into Stage 3 | ≥ 5 % → not needed. In between → report and decide at the S3 seal |
| **S0e** | refc s/step smoke on the A5000 and one HF GPU (prices S3) | A5000 pod / HF, < 1 GPU-h each | 12-05/06 | measured s/step | prices the §5 compute ask | — |
| **S0f** | Instruments (CPU): (i) a lead-agent track from the NAVSIM annotations ⇒ distance keeping; (ii) STRATEGIC on the refc bridge (port REFe's S_DEC / S_GOAL); (iii) the BEV-semantic label builder; (iv) flags + G-DVB entries for `--w-bev-sem`, the online scorer, the goal-point path, and `--hier-off` | dev box | 12-05 → 12-08 | tests + deliberate-regression arms (`TanitAD_ValidateAIDesign`) | instruments land | — |
| **S1a** | **A1X-C** (approved, sealed) | Thor ~34 h | after S0a | sealed: DATA ≥ 84.5 / BOTH / SENSORS / UNDERTRAINED / NO-SAMPLE-GAIN / BAND | plateau holds → length is saturated at this recipe; S3 trains ~4-epoch scale and the gains must come from L2/L3 | plateau fails again → length still pays; the S3 compute ask becomes binding (≥ 8 epochs) |
| **S1b** | **L7-NS-4** A then B (approved; seal pending) | dev box + A5000 pod, ~10–14 GPU-h | 12-05 → 12-09 | sealed SHIP bar: navtest mean Δ ≥ 1.0, CI-lo > 0 per cell, guard | SHIP → PDM selection transfers to refc. A1's read-out improves now; R10-SCR is built as the joint online form (P6 beat u400 by +2.95, MEASURED) | B-NULL → the frozen tensors do not carry the margin; R10-SCR's un-detached context is the decisive test. B-CV-ONLY → a transfer defect, which online labels on all 99,824 tokens should remove (HYPOTHESIS) |
| **S2** | **R10-SCR** and **R10-BEV**, each = A1X-C's argv + exactly ONE lever, the same seed and the same warm restart from A1's step-12,478 `ckpt.pt` ⇒ **A1X-C is the matched control.** Optional **R10-HOFF** (A1X-C + tactical-to-planner paths cut) only if X-TACK reads LOAD-BEARING | Thor, ~34–40 h each, serial | ~12-08 → 12-13 | **LEVER-PASS:** navtest paired Δ vs A1X-C CI-lo > 0 at log AND drive level at both inference seeds; mean Δ ≥ max(1.0, 2 × F_inf); guard: none of NC, DAC, TTC, EP separated worse. (Proposed; sealed by the MM before each launch) | PASS → the lever enters S3. The CLAIM waits for a seed-1 replicate, which S3's two-seed design supplies | NULL → not admitted; next arm named. R10-BEV NULL → refcv9's map head (if E3 PASS) or the built, never-run WP-B agent-token index (`E-REFCV6-B`). R10-SCR NULL → a LoRA scoring trunk (L7-NS-4 Stage C; REFe Level 3's verdict as a prior). ADVERSE (guard) → Hydra-W re-weighting for SCR; a lower dose target for BEV |
| **S3** | **refcv10 main run**: in-domain; admitted levers + L8 wiring + length per S1a (+ L4/L5 per S0). Arms **R10-H** (hierarchy ON) s0/s1 and **R10-F** (hierarchy OFF, identical otherwise, parameter count matched by constant inputs) s0/s1 | faster compute (PI ask) or Thor at reduced scale | ≥ 12-14 | **R10-DD:** R10-H navtest ≥ **88.1** (two-seed mean) AND paired vs A1X-C CI-lo > 0. **R10-SOTA:** ≥ **91.2**, reported. **HIER-1:** R10-H − R10-F paired CI-lo > 0 at BOTH training seeds, mean ≥ 2 × max(F_train, F_inf), TACTICAL and STRATEGIC families not separated worse | R10-DD PASS → refcv10 is the programme's first hierarchical model at DD level. HIER-1 PASS → the first MEASURED hierarchy gain (paper claim) | R10-DD FAIL → name the sub-score that misses, read the fan ceiling of R10-H, pick the next lever by attribution (L6 RL if EP/TTC; L5 cameras if the E-FOV bound was large; L7 backbone if G4 says the trunk). HIER-1 NULL → the flat model matches; report to the PI as a thesis-level finding; next arm: strategic on navhard / EPDMS rule terms. HIER-1 ADVERSE → the hierarchy costs PDMS; next arm: tactical as a selection-only prior |
| **S4** | L6 RL post-train + coarse-to-fine selector; Thor latency (100 ms, after results) | TBD | after S3 | DDv2-style: Δ CI-lo > 0, TTC/NC guard | — | — |

**Cost and evidence notes**
* The Stage-3 cost on Thor alone (ESTIMATED, 9.146 s/step at batch 16): 4 runs × 8 epochs ≈ **508 Thor-h ≈ 21 days**.
  * A Thor-only fallback trains R10-F as a 2-epoch fine-tune from the R10-H base. It is weaker: it measures *"can the model do without the hierarchy after the fact"*, not *"would a flat model trained alike match it"*. It is disclosed as such.
* **What gets us to 88.1, and what to 91.2** (ESTIMATED budget, not a forecast):

| step | value | class |
|---|---|---|
| A1 | 83.28 | MEASURED |
| + length | ≈ 0.4–0.7 | ESTIMATED, sample |
| + L2 | ≈ 2–4.5 | ESTIMATED |
| ⇒ about | 86–88 | ESTIMATED |
| + L3 (DAC-bounded ≤ 3.2–4.9) and L6 (≈ 2) | — | ESTIMATED |
| ⇒ needed for 91.2 | ≈ +8 in total | — |

* **No measured path to 91.2 exists yet.** The sub-score arithmetic says it is reachable only if selection (EP/TTC) AND grounding (DAC) both land.

### 4.2 Tonight's E3 verdict: both branches, written in advance

**Branch P — E3 PASSES its bold bars** (MAP-1, MAP-2, BOX-1, FAM-1, W5, plus W1/W2, MAP-4, MAP-5).
1. refcv9's perception is validated on PhysicalAI. **R10-BEV is built on refcv9's banded M1N20 map head + W-MAP-2 channels + box tokens**, retrained with NAVSIM labels, instead of refcv8's `map_hires` branch. This is a design input, not a new arm.
2. **One zero-shot navtest read of E3-final** (R8_LEGAL, both seeds) plus an X3-style `bev_wp` knockout on it.
   * Pre-registered reading: *refcv9's map makes the grounded attention worth more* iff the knock cost(E3) − knock cost(refcv8, 14.02) has paired CI-lo > 0.
   * Cost ~4–8 A5000-h (ESTIMATED from X2/X3). Needs a PI go: "any NavSim read needs a separate PI go".
3. **Optional arm A1-E3:** the A1 recipe from E3-final as the init (~32 Thor-h). Run it only if E3's zero-shot read exceeds refcv8's 57.84 by ≥ 5.0 with CI-lo > 0. Otherwise PhysicalAI perception does not transfer zero-shot, and E3 as an init carries G2's drift risk for nothing.

**Branch F — E3 FAILS any bold bar.**
1. The pre-registered PhysicalAI levers (FAM-1 FL1/FL2, F1 map, BOX-1 DN, W5 progress stage; register `H-R9-*-LEVER-1`) each need Thor time and a PI go, and **compete with S1a/S2 for Thor**.
   * Recommendation: S1a then S2 first, because NAVSIM driving at DD level is the PI's question.
2. R10-BEV uses **A1's own `map_hires_pool` BEV with NAVSIM supervision**. refcv10's BEV is designed against NAVSIM labels and does not wait for SAM3-label perception.
3. No E3 navtest read.
   * Exception: if only planner-side bars fail (FAM-1 / W5 / W1 / W2) while MAP-2 and BOX-1 pass, take Branch P items 1–2. The map itself was validated.

**Either branch.**
* The A1X-C chain waits for E3 *training* done, not for the E3 *read*. Both want Thor's GPU lock, so **the MM orders them**: E3 read (~8.6 h) then A1X-C is the default. This is decision point D1 in §5.
* Branch R (the E3 read REFUSES or is INCOMPLETE, e.g. the W5 floor clock): fix and re-read. No refcv10 dependence; S1 proceeds.

---

## 5. The PI asks (spend, new compute, downloads, architecture)

| # | ask | cost | needed by |
|---|---|---|---|
| D1 | **Thor order after E3**: E3 read (~8.6 h) → A1X-C (~34 h, already approved) → S2 arms | 0 $ | tonight |
| A1 | **Architecture go for refcv10**: (i) BEV semantic head on NAVSIM labels (L3); (ii) the joint online per-term PDM scorer inside the model (L2b); (iii) the tactical goal-point / maneuver path into generation and selection, and the strategic layer re-enabled (L8); (iv) the `--hier-off` ablation path | build ~1 week dev box (ESTIMATED); 0 $ | S2 launch |
| C1 | **S2 lever arms on Thor**: R10-SCR + R10-BEV | ≈ 34–40 Thor-h each, ≈ **70–80 Thor-h** total (ESTIMATED from A1's MEASURED 31.7 h); + R10-HOFF ≈ 34 h only if X-TACK is LOAD-BEARING | ~12-08 |
| C2 | **Faster compute for the S3 main run** (4 runs: H-ON/H-OFF × 2 seeds) | Thor alone: ≈ 127 h per 8-epoch run, ≈ 508 h for four (ESTIMATED). A rented GPU pod or HF compute instead: **unpriced until S0e measures s/step**. ⚠ The PI ruled "no additional pods" on 11-22, so this asks for a reversal or for HF spend | ~12-14 |
| C3 | Training-seed replicates (H-ESTIM-SEED-1) for any lever claimed outside S3's two-seed design | ≈ 32–40 Thor-h each | per claim |
| R1 | **Read go's** (each NAVSIM read needs a go): X-TACK/X-TACO (sample, ~1 A5000-h), E-FOV on REFe (~2 A5000-h), E3 zero-shot navtest (Branch P, ~4–8 A5000-h), one navtest read per S2 arm (~1.7 A5000-h each, ESTIMATED in the L7-NS-4 card) | shared A5000 pod; REFe Level 3 is training there (seed 0 at ~124.9 s/step, register `H-REFE-LEVEL3-1`; the L7-NS-4 card §14 counts ~69–76 GPU-h queued). Short jobs go first under `/workspace/SHARING.md`; 0 $ beyond the pod | S0–S2 |
| DL1 | **4-camera navtrain frames** (only if E-FOV U ≥ 3.0): rebuild with F0/L0/R0/B0 at REFe resolution. A1's bank holds only the stitch; whether the raw blobs survive on Thor is UNVERIFIED; else a pod-side public OpenScene download (precedent: REFe Level 3, 12-03) | download ~hundreds of GB (the A1 build extracted 304.5 GB, INHERITED); disk: Thor `/` ~23 GB free, E: ~3 GB free ⇒ external storage needed | S3 |
| DL2 | NAVSIM map rasters for BEV labels: from the nuPlan maps the metric cache already uses (UNVERIFIED location on Thor/pod). No new download expected | CPU only | S2 |
| S1 | (later) S4 RL post-train: CPU-heavy PDM rollouts | to be costed after S3 | S4 |

**Not asked (already approved):** A1X-C (12-03 "Warm-restart continue") and L7-NS-4 (12-04 "Go"; no new pod, no displacement of Thor, no navtest read before a sealed card).

---

## 6. Binding rules this plan respects (and where each binds)

* **Inference is vision-only.**
  * refcv10 inputs at inference: cameras, the NAVSIM driving command (nav is an input at train AND inference), and measured ego motion as A1 already consumes it (PI ruling: yaw rate, not steer).
  * No LiDAR, so DD's LiDAR BEV cannot be copied and the BEV stays camera-lifted. No map and no privileged channel at inference.
  * PDM labels, map rasters and future poses are **labels only**.
* **Goal input.** The L8 goal point is predicted from vision + nav + ego motion and is information-disjoint from any situation classifier. It is guarded by `assert_no_situation_feed()` and a leak test.
* **Four families on every read**, per family, each with the paired bootstrap. STRATEGIC is computed (unpaused 11-16), never reported as a pass while UNAVAILABLE.
* **Tier stamps**, and the three variances named:
  * the log bootstrap answers *another draw of logs*;
  * F_inf comes from refc's sampler at both inference seeds;
  * F_train needs a replicate.
* **Launch-gate PASS token** for every training run. Each new flag gets a G-DVB entry. The "built, tested, unreachable" class (`tac_goal_tok_head` received exactly zero gradient for 40,284 steps) is the specific risk of the L8 goal-point head, so its reachability proof is mandatory.
* **Rule Zero.** Every outcome row in §4 names its next arm.
* **Latency.** 100 ms on Thor later, results first. L5 and the scorer are the latency risks, and they are measured after results.

## 7. UNVERIFIED and not answered here

* A1's grad-share records on Thor (S0d).
* The NAVSIM map location for the BEV rasters (DL2).
* Raw navtrain camera blobs on Thor (DL1).
* refc's s/step off Thor (S0e).
* Whether REFe's navtrain metric cache can be reused.
* The X-TACO injection path on the NAVSIM bridge.
* The DINOv3 model list.
* The "goal point +4.7" source.
* The LTF 83.8 primary (not re-read).

Two caveats travel with the A1 numbers:
* **One A1 training seed** (H-ESTIM-SEED-1). The sample is a reused evaluation set, with a winner's curse in A1's favour.
* NAVSIM PDMS is non-reactive open loop.

## 8. Deliverable manifest

| artifact | where | only copy? |
|---|---|---|
| this plan | `E:/Projects/TanitAD-artifacts/mm/refcv10/REFCV10_PLAN.md` | yes, until the MM lands it |
| sources list | `E:/Projects/TanitAD-artifacts/mm/refcv10/SOURCES.md` | yes, until the MM lands it |
| scratch exports of the register and registry (read-only copies of mirror files) | the session scratchpad (`r10_goals.md`, `r10_reg.md`) | no; re-creatable by `git show`; left in place (the scratchpad is never deleted by agents) |

Nothing was committed, pushed, staged, trained or deleted.
