# PREREG_VAGT_TRK (DRAFT): a vision-only agent checker (NC + TTC) on C1's TRACKED proposals, then one HC40-chosen ranking (H-VAGT-TRK-1)

**Status: DRAFT for the Master Mind. NOT frozen, NOT registered.** No VAGT head, dump, calibration or head-based navtest number exists. The MM freezes this card by sha256 (`PREREG_VAGT_TRK.sha256`) after settling `OPEN_DECISIONS.md`. Until then, every bar below is a proposal.
- Path shorthand: `ART/` = `E:/Projects/TanitAD-artifacts/`.
- Units: PDMS and sub-score deltas are x100 (C1 = 92.5548). Goal: navtest PDMS >= 94.55, so the gap is +1.995.
- Template: `ART/vdactrk/PREREG_VDAC_TRK.md` + `AMENDMENT_1.md` + `AMENDMENT_2.md` (same frozen-C1 aux-head framework). Where this card is silent, VDAC-TRK's text and AMENDMENT_1's interpretations apply.

## 0. What is known before this card (disclosure)
Every item is MEASURED, tier T1 (open loop, NAVSIM non-reactive PDMS by table lookup on C1's banked harness-exact table, 12,146 tokens / 136 logs). The estimator is the paired log-cluster bootstrap, 10,000 draws, seed 20260927. Each item is descriptive, with oracle agents, and none of them comes from a head.

**Gate F (`ART/agentlab/gate_f.py` AMENDMENT 1, result `ART/agentlab/GATE_F.json`): OUTCOME 2, decided by d0, ranking pdac*p_ep.** Checker nc_ttc (a proposal survives iff NC > 0 and TTC > 0; all vetoed => C1's pick). Source: `ART/ttcveto/TTC_FEASIBILITY.json`, `TTC_RESULTS_AUTO.md`. Controls 1-5 PASS.

| cell (t0-annotated agents, phantom-free) | agg32 | pdac*p_ep |
|---|---|---|
| d0: true future | +2.262 [+1.808, +2.739], 518 switched (502 better / 6 worse) | +3.341 [+2.820, +3.899], 9,521 switched (5,079 / 174) |
| a0: constant velocity | +0.740 [+0.509, +0.989], 1,106 switched (348 / 216) | +0.319 [-0.046, +0.698], 9,455 switched (4,658 / 719) |
| c: cache oracle (ceiling) | +2.466 [+1.966, +2.989] | +3.650 [+3.082, +4.251] |

What follows from it, and what the card is built around:
1. **The forecast is the lever.** a0 -> d0 moves agg32 from +0.740 to +2.262, on the same t0 agent set.
2. **pdac*p_ep is a re-ranking, not only a veto.** It switches 78 % of tokens (9,455 / 12,146) even under the oracle, so its safety rests on the checker's recall over ALL 64 proposals.
   - At a0 quality it loses to agg32, and its TTC goes separated worse: -1.268 [-2.042, -0.536].
3. **Flag quality on C1's pick** (`TTC_RESULTS_AUTO.md`, "Flag quality"):
   - TTC recall: d0 0.917 (520 / 567, 0 false flags); a0 0.540 (306 / 567, 894 false flags).
   - NC recall: d0 0.908 (128 / 141); a0 0.383 (54 / 141, 342 false flags).
   - ⇒ The **irreducible floor** is about 8 % of the TTC failures. It comes from agents that appear after t0 or are not annotated at t0. No t0 camera can fix it.
4. **⚠ DAC moves the wrong way, even under the oracle (G-guard risk, see OPEN_DECISIONS D2).**

   | cell | dDAC |
   |---|---|
   | c, agg32 | -0.074 [-0.145, -0.016], **separated worse** |
   | d0, agg32 | -0.049 [-0.113, **0.000**] (the CI-hi is exactly 0.0) |
   | a0, agg32 | -0.206 [-0.300, -0.121], separated worse |
   | a0, pdac*p_ep | -0.321 [-0.530, -0.107], separated worse |
   | d0, pdac*p_ep | -0.156 [-0.371, +0.065] |

   The checker has no DAC term, so a switch can land on a DAC-failing proposal.
5. **Comfort (C) was not tabulated for the nc_ttc cells. It is UNMEASURED.** For context, the NC&DAC&TTC oracle with the p_ep ranking has C -0.288 [-0.429, -0.156], separated worse (`ART/selector_lab/PART_B2_TTC.json`).
6. **Sensitivity to i.i.d. TTC-bit errors** (`PART_B2_TTC.json` `ttc_realistic`; NC&DAC oracle; ranking p_ep, NOT pdac*p_ep; 5 seeds):

   | e_miss | agg32 | p_ep |
   |---|---|---|
   | 0.10 | +3.53 | +3.94 |
   | 0.25 | +3.11 | +2.73 |
   | 0.50 | +2.74 | +1.68 |

   - Read: the progress ranking wins only at a low miss rate. Misses cost far more than false alarms (`ART/selector_lab/SELECTOR_LAB.md` PART B).
   - ⚠ The errors there are i.i.d. Real perception errors are correlated.
7. **⚠ The built checker reads the HD MAP (OPEN_DECISIONS D1).** `ART/vagt/build/vagt_checker.py` copies NAVSIM's loops, which read map-derived inputs:
   - NC (`:207`) and TTC (`:262`) use `sc._ego_areas` [MULTIPLE_LANES | NON_DRIVABLE_AREA];
   - TTC (`:268`) uses `sc._drivable_area_map.is_in_layer(..., INTERSECTION)`.

   Under the PI ruling of 2026-11-28 ("Vision-predicted map": no HD map at inference, not even as an upper bound) that is an inference-time map input.
   - The cases that depend on it are a minority, but they are real. NC: 14 / 141 ship-NC0 picks are ACTIVE_LATERAL with multi-lane/off-road (`ART/ncveto/NC_RESULTS_AUTO.md`). TTC: 50 / 567 ship-TTC0 picks come through the lane/intersection branch (`TTC_RESULTS_AUTO.md`).
8. **Checker adapter** (`ART/vagt/CHECKER_CONTROL.json`, 6 tokens x 64):
   - the cache observation reproduces 384 / 384 NC and TTC;
   - GT labels vs variant d: NC 376 / 384, TTC 344 / 384. The MM addendum in `BUILD_REPORT.md` explains this by cache phantoms (16 / 16, `vagt/build/diag_t0set.py`);
   - the adapter vs the phantom-free **d0** has **not been run** (CTRL-GT0 below);
   - the +3 m regression arm drops (TTC 320 / 384).
9. **Labels:**
   - DB store: 252 logs, 23,628 tokens. C-PKL PASS. C-OBS FAIL as written. C-OBS-v2 PASS. Root cause: one token where OpenScene drops a frame. 45 / 12,146 navtest tokens (0.37 %) are time-shifted in the scorer (`ART/agentlab/LABELS_REPORT.md`, `LABELS_ADDENDUM_COBS2.md`).
   - HC40 pickle store: 27 no-DB logs, 18,731 tokens (a superset), `seq_uniform`. C-HC40 PASS (`ART/agentlab/hc40/HC40_LABELS_REPORT.md`).
   - Train overlap: 22,582 tokens on 239 non-HC40 logs, all in POOL50. HC40 has 13 / 40 logs in the DB store, 1,046 tokens (`ART/vagt/OVERLAP_COUNT.json`, `BUILD_REPORT.md` §1).

## 1. Question and hypothesis
**Question:** C1's own cameras feed a head that predicts agents (box, velocity, 8-step future). NAVSIM's own NC and TTC loops run on those agents, against the TRACKED execution of each of C1's 64 proposals, as a hard veto, and one HC40-chosen ranking picks among the survivors. Does this raise C1's navtest PDMS past the selection-lever bar, with no separated-worse sub-score?

**H-VAGT-TRK-1:** yes. TTC is C1's most frequent pick failure (567 / 12,146 = 4.67 %; NC 1.16 %, DAC 1.78 %; `TTC_RESULTS_AUTO.md`), and 91.7 % of the oracle's gain is visible to perfect t0 perception with a true future (d0 share 0.917). C1 itself outputs no agents (`refe/model.py`; INHERITED from `DESIGN_DRAFT_VAGT.md`).

## 2. Admissibility (binding rules, checked)
**Head inputs (vision only):**
- The input is `visual_ctx = scene_proj(backbone(img) + pos3d(img, calib))`, read from the FROZEN C1 trunk (`vdt_train.py:436-446`, quoted from the tip export `ART/vagt/tip/.../refe/vdt_train.py`).
- Images and the rig calibration only. The head reads **no ego state, goal, command, route, map, or situation-classifier output**.
- The planner is never changed: C1's weights, logits and proposals stay bit-identical (CTRL-PLAN).

**Checker inputs at inference:**
- the head's agents (existence > tau);
- C1's 64 proposals, tracked by NAVSIM's PDMSimulator, which reads only the plan and the t0 ego status (INHERITED from `PREREG_TRKSCORE.md` via the VDAC-TRK card §2);
- C1's own logits, for the ranking (agg32, p_dac, p_ep = sigmoid of C1's columns; `ttcveto/ttc_analyse.py:47-118`).

**No HD map at inference.** The primary checker mode is **MF-T** ("map-free, conservative"):
- every `multi` term and the INTERSECTION test are set to True;
- so NC counts every ACTIVE_LATERAL hit as at-fault, and TTC counts every non-behind intersecting agent.

Why this form:
- It is monotone. MF-T's veto set is a superset of the map version's on every proposal (`vagt_checker.py:212`, `:268`, quoted above), so it adds false alarms and no misses.
- False alarms are the cheap error.
- CTRL-MONO checks this monotonicity. Gate F2 measures what it costs.

The map stays admissible for **labels and instrument controls** (CTRL-GT0 runs the map logic as a harness identity, never as an arm). ⚠ Needs PI confirmation: OPEN_DECISIONS D1.

**Red-light polygons** are skipped by both loops (`vagt_checker.py:205`, `:260`). The inference mode therefore runs `keep_base_red_lights=False`. CTRL-RL proves that this changes nothing.

**Situation classifier:** never read. **Goal path:** none.

**Labels:** nuPlan DB and OpenScene pickles (ego, other agents, future poses) are fine on the label side, per the PI rule of 2026-08-03.

## 3. Arms
**Heads** (profile `refe_vagt_f8`; gate F outcome 2 means the 8-step future is built and CV alone is not):

| head | recipe | role |
|---|---|---|
| **HA-s0** | §4 recipe, `--vagt-seed 0` | primary |
| HA-s1 | same, `--vagt-seed 1` | replicate (the head's training variance; H-ESTIM-SEED-1) |
| HA-SHUF | seed 0, `--vagt-label-derange 1`: each training token's label set is replaced by another token's (a fixed-seed derangement, no fixed points); same updates as s0 (OPEN_DECISIONS D3) | deliberate regression |

**Selection arms** (CPU; each changes only which of C1's proposals is picked):

| arm | agents | where read | role |
|---|---|---|---|
| **VA** | HA-s0 at tau*_0, MF-T, the ranking R* from §7 | HC40 + navtest | **primary** |
| VA-r | HA-s1 at its own tau*_1, MF-T, R* | HC40 + navtest | replicate |
| VA-SHUF | HA-SHUF at tau*_0, MF-T, R* | HC40 + navtest | must NOT meet P1 (bar X) |
| VA-GT0 | GT t0-annotated agents, scorer-aligned true future (`sc_fut`), head BEV range, MF-T, R* | HC40 + navtest | the realisable ceiling for this design (reported, capture ratio) |
| VA-SHIFT3 | HA-s0's agents moved +3.0 m along ego y at every step, tau*_0, R* | HC40 only | deliberate regression (C-SHIFT) |
| VA-CV | HA-s0's boxes + its velocity, CV forecast (`cv_vel`), tau*_0, R* | HC40 only | attribution: forecast head vs CV |
| A0-HC40 | GT t0 boxes, CV forecast (a0 on HC40), MF-T, R* | HC40 only | attribution: perfect perception, CV |
| VA-MAP | as VA, but with the scorer's map logic | HC40 only, reported | the cost of MF-T on the head (label-side map; never an arm on navtest) |

**Pick rule (every arm):**
- survivors = proposals with checker NC > 0 and TTC > 0;
- pick = argmax of R* over the survivors;
- all vetoed => C1's pick.

This is exactly `ttc_analyse.py`'s `pick_from`.

## 4. Recipe and data
- **Trunk:** C1, frozen, `--vagt-ckpt-sha256 f09949e2...a4` (`vagt_gate.py:42`, = the VDAC-TRK pin). Backbone vitl16, 4 cameras.
- **Head** (`ART/vagt/build/agent_head.py`, 2,396,965 params at f8, MEASURED in `vagt_gate.py:49`):
  - 64 queries, query self-attention, 2 x REFe `CrossBlock(256, 8)` over `visual_ctx`;
  - outputs: existence, class {vehicle, pedestrian, bicycle, static}, box (x, y, sin, cos, l, w), velocity, 8 x (dx, dy, dyaw) at 0.5 s;
  - BEV range x in [-32, 72), y in [-32, 32) (`vagt_labels.py:21`).
- **Loss:** Hungarian matching through the reused `agent_slots.match_slots`, BCE existence, CE class, L1 box / velocity / future, masked by validity.

| lever | value | provenance |
|---|---|---|
| batch / accum / epochs | 8 / 1 / 2 | **copied from VDAC-TRK** (`vdt_gate.py:66`) |
| lr / warmup | 2e-4 / 50 | **copied from VDAC-TRK** |
| optimiser | AdamW (0.9, 0.999), wd 0.01 | **copied from VDAC-TRK** (`vdt_gate.py:80`, `vagt_gate.py:71`) |
| max updates | 5,000 | VAGT-specific: 22,582 keys / 8 = 2,822 steps per epoch, so 10,000 is unreachable in 2 epochs (`BUILD_REPORT.md` §4) |
| ctx_dim / width / heads / depth / queries | 256 / 256 / 8 / 2 / 64 | depth and width copied from the VDAC-TRK head pattern; queries VAGT-specific |
| fut_steps / fut_source | 8 / `obs` (GT-observed true time, `fut/fmask`) | gate F outcome 2; `obs` per `LABELS_ADDENDUM_COBS2.md` ("the right target for training a forecaster") |
| w_exist / w_cls / w_box / w_yaw / w_vel / w_fut | 1.0 / 1.0 / 0.2 / 1.0 / 0.1 / 0.1 | **VAGT-specific PROPOSALS, untuned, no evidence** (`vagt_gate.py:59-61`, `:79`) |

**Data:**
- **Train:** the label-store tokens of the **239 non-HC40 DB logs** (22,582 tokens, all inside `POOL50_logs.txt`, sha256 `228af37c...`). The trainer asserts three exclusions: HC40 (`HC40.txt`, sha256 `d37db6af...`), navtest (the 564-log frame index holds no navtest log, `LABELS_REPORT.md`), and every log outside the include list.
- **Calibration:** HC40 only (§6).
- **Navtest** is never used for fitting, tau, ranking or any threshold. It is read once, in §9.
- **Frames:** POOL50 stream (VDAC-TRK AMENDMENT_2); HC40 frames per B6 coverage (`ART/vdactrk/build/b6/B6_REPORT.md`: 3,482 tokens, 0 missing jpg; INHERITED).
- **Reported with every result:** the head saw 239 of the 524 POOL50 logs, because only those have agent labels.

## 5. Gates and controls (each can FAIL; any FAIL = INVALID: fix and re-run that step, no bar moves)
- **Launch gate:** each of HA-s0 / s1 / SHUF needs a `launch_gate.py` PASS token on its own registered arm (§13). No token, no training.
- **ZG (post-train):** run `vdt_zerograd.py`-style on each head checkpoint.
  - Every head parameter, the future head included, must carry Adam state with non-zero `exp_avg`.
  - The optimiser must hold no trunk parameter.
  - Regression arm: a checkpoint with the future head's state removed must FAIL.
- **CTRL-PLAN:** C1's logits and proposals in the VAGT dump equal the banked seam (`stage2_p5c_c1.proposals.npz`, `trk_c1.npz` `s_plan`, `k_ship`) bit-for-bit, on navtest and on HC40 (`hc40_dump.npz`).
- **CTRL-DET:** a second dump pass of the first 100 sorted navtest tokens. Predicted agents must agree within 1e-5, and the checker bits must be identical. ⇒ Inference variance is zero by construction (deterministic head and checker; no sampling).
- **CTRL-ID:**
  - an empty agent set with agg32 gives C1's pick on 12,146 / 12,146 and the mean 92.5548 (± 5e-5);
  - an all-veto set gives C1's pick under BOTH rankings, Delta exactly 0.0.
- **CTRL-GT0 (checker-adapter identity, phantom-free):**
  - Setup: the adapter in mode `gt_sc` WITH the scorer's map logic (a harness identity, label-side), on t0-annotated GT agents. The labels are built on the scorer's own frame sequence (the C-OBS-v2 route), clip off, no BEV range.
  - Check: NC and TTC bits must equal ttcveto **d0** on **100 %** of the proposals of the first 300 sorted navtest tokens (19,200 proposals).
  - Regression arm: +3 m on every agent must break it.
- **CTRL-RL:** `keep_base_red_lights` False vs True gives identical NC / TTC bits on the CTRL-GT0 sample.
- **CTRL-MONO:** two checks, on HC40, on every proposal.
  - (i) With GT0 agents, the MF-T veto set is a superset of the map-logic veto set.
  - (ii) For HA-s0, the veto set at tau_i is a superset of the set at tau_j whenever tau_i < tau_j.
- **C-SHUF:** HA-SHUF's HC40 vehicle recall at 2 m (BEV centre distance, |x| < 40 m, at tau*_0) must be < 0.5 x HA-s0's. Otherwise the derangement did not remove the information.
- **C-SHIFT:** VA-SHIFT3's HC40 gain under R* must be < 0.5 x VA's HC40 gain under R*.
- **CTRL-T (harness confirmation):** VA's picks become seam rows built from C1's planned-proposal dump, and are scored by the pinned harness. The harness CSV must equal the table at VA's picks to 1e-6 on every token. Until then every VA number is PROVISIONAL (VDAC AMENDMENT_1 item 3: absent = PENDING, never PASS).

## 6. Calibration on HC40 (navtest is never read for it)
**Token set `HC40_VAGT_TOKENS.txt`, selected by the MM** (agents were denied the frame index `F:/vdactrk_meta/frame_index_564.json`):
- the tokens of the 40 `HC40.txt` logs present in ALL four of:
  - the frame index (3,482 per B6 coverage, INHERITED);
  - `hc40_dump.npz` (C1's 64 proposals, B6);
  - the harness-exact per-proposal HC40 labels (`sh_label.py` via `hc40_mc_run.py` into `F:/vdactrk_trk_hc40/`; `tr_nc..tr_pdms [n,64]`);
  - an agent label (the DB store for the 13 DB logs; the pickle store for the 27, matched by token name).
- No content filter. The list, its sha256 and n are written before any VAGT head trains.
- `seq_uniform` restricts ONLY the forecast-ADE subset below.
- The HC40 bootstrap is the paired log-cluster bootstrap over the HC40 logs present, 10,000 draws, seed 20260927.

**Definitions** (HC40, MF-T, per proposal, truth = `tr_*` from the harness labels; "fails" = tr_nc == 0 or tr_ttc == 0):
- `vis` = the true-failing proposals that VA-GT0 *with the map logic* also flags. These are the camera-visible failures; the floor is excluded by construction.
- `e_miss_vis(tau)` = P(the head's checker passes the proposal | vis).
- `e_fa(tau)` = P(the head's checker vetoes the proposal | truly passing), over all proposals. `e_fa_floor` = `e_fa` of VA-GT0 under MF-T, which is the cost of the conservative logic alone.

**The tau rule** (per head; grid T = {0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90}; existence = sigmoid(logit)). By CTRL-MONO (ii), e_miss_vis falls and e_fa rises as tau falls.
1. **Target: `e_miss_vis <= 0.25`** (misses are the costly error). tau* = the **largest** tau in T that meets it, which is the fewest false alarms at the target.
2. If no tau meets it: tau* = the **smallest** tau in T with `e_fa <= 0.20 + e_fa_floor` (the most recall within the false-alarm budget). This branch is recorded as `TARGET_MISSED`, and §7 (g1) then forces agg32.
3. If no tau satisfies (2): **CAL-NULL**.
4. If at tau*_0 neither ranking has an HC40 PDMS gain > 1e-9 (VDAC A1 item 5): **CAL-NULL**.
5. tau*_1 is chosen for HA-s1 by the same rule. If only HA-s1 fails, VA-r is not read and R fails (VDAC A1 item 1).

**Why 0.25:** in the i.i.d. grid, 0.25 is the largest miss rate at which agg32 still keeps more than 3/4 of its oracle (+3.11 of +4.04). It is also where the progress ranking has already fallen below agg32 (+2.73), so the target is the regime in which the ranking question is still open.

**Forecast-quality measurement (HC40; reported, not deciding, except through §7 and the next-arm rule):**
- **Realised veto quality on C1's HC40 picks:** recall on picks with tr_nc == 0 or tr_ttc == 0, split by NC and TTC, and false flags on passing picks, for VA, VA-r, VA-GT0 (map and MF-T), A0-HC40 and VA-CV.
- **The same over all proposals:** e_miss (total and vis) and e_fa at every tau (the curve).
- **Perception:** recall and precision at 2 m by class, by bearing (front |b| < 45 deg / side / rear; the draft's camera-coverage question) and by range (0-5 / 5-10 / 10-20 / 20-40 m). Also the surplus-agent drop count (more than 64 in range).
- **Forecast:** ADE and FDE of the 8-step future on matched true positives with valid `fmask`, on `seq_uniform` tokens only. Compared against CV from the head's own velocity and CV from GT velocity.
- **C1's HC40 ship PDMS:** reported, because it tells whether HC40 is C1-in-sample (OPEN_DECISIONS D9).
- **The HC40 gain curve** over T under both rankings, and the paired R_P - R_A difference with its CI.

## 7. The ranking guard (decided on HC40 with HA-s0 at tau*_0, BEFORE any navtest PDMS is computed for a head)
R_A = agg32. R_P = pdac*p_ep, gate F's ranking. Both use C1's own logits.

**R\* = R_P if and only if ALL three hold. Otherwise R\* = R_A.**
- **(g1) The target was reachable:** tau*_0 came from step 1 of the tau rule (`e_miss_vis(tau*_0) <= 0.25`, not `TARGET_MISSED`). This is the forecast-quality threshold: at e_miss >= 0.25 the i.i.d. grid already ranks agg32 above the progress ranking.
- **(g2) Realised gain:** HC40 mean dPDMS vs C1's pick under R_P >= the same under R_A (point estimates; the paired difference is reported with its CI).
- **(g3) R_P adds no separated-worse row:** no HC40 sub-score of the pick (NC, DAC, TTC, EP, C) is separated worse than C1 under R_P (CI-hi < 0) unless the same sub-score is also separated worse under R_A. That failure is what a weak forecast looks like (a0 under pdac*p_ep: TTC -1.268, NC -0.239, DAC -0.321).

R\* is written, with every HC40 number, to `CALIB.json`. The MM records its sha256 in the register **before** the navtest checker bits are joined to `tr`.
- **One ranking reaches navtest, and it is read once.** The other ranking is never computed on navtest for a head.
- R\* applies to every arm (VA-r, VA-SHUF, VA-GT0). HA-s1's own (g1)-(g3) are reported, not deciding.

**Why this rule:**
- Gate F chose pdac*p_ep from an oracle forecast, by its larger point (`gate_f.py` docstring: "a small optimistic selection").
- At constant-velocity quality the same ranking loses to agg32 (+0.319 vs +0.740) and breaks TTC.
- The head's quality will sit between a0 and d0, so the choice must come from the head's own HC40 evidence.
- (g1) and (g3) stop a noisy 40-log point estimate (g2) from choosing the riskier ranking by itself.

## 8. Gate F2: is the map-free checker still worth building? (CPU, no head; run BEFORE any GPU go is used)
`ttc_dump.py`'s d0 is re-run on navtest with the MF-T logic and the head's BEV range (descriptive, like gate F), with checker nc_ttc and both rankings.
- **The bar is gate F's, unchanged:** build iff some ranking has CI-lo > 0 and point >= +0.8.
- Also run on HC40, for VA-GT0's MF-T and map versions (§6).
- **F2 fails => outcome F2-STOP:**
  - no head is trained, and the map-free logic is the named blocker;
  - next arms: a vision-predicted multi-lane / intersection signal under its own card (the VDAC-TRK field can only supply NON_DRIVABLE; it cannot supply MULTIPLE_LANES), or a PI ruling on the at-fault logic (D1).
- Reported: switched (better / worse), and the false-flag rise vs d0.

## 9. The navtest read (12,146 tokens, 136 logs, T1 open loop, PDMS x100 by table lookup on `tr`; then CTRL-T)
**Estimator:** the paired log-cluster bootstrap vs C1's pick (`eval/p5c/p5c_read.py` Boot), 10,000 draws, seed 20260927, 95 % percentile.

**Which variance the CI answers:**
- **another draw of logs**: yes, by the bootstrap;
- **another training run** of the head: VA-r answers it, with the paired VA - VA-r difference reported with its CI (H-ESTIM-SEED-1);
- **another inference run**: zero by construction (CTRL-DET);
- C1's own training variance is not resampled (C1 is a fixed planner).

| id | metric (vs C1) | bar |
|---|---|---|
| **P1** | VA PDMS | CI-lo > 0 |
| **P2** | VA PDMS | point >= **0.2316**, the selection-lever bar = 2 x max(F, F_REFe 0.1158) (INHERITED from the VDAC-TRK card §6; the MM confirms) |
| **M** | share of picks with tr.nc == 0 or tr.ttc == 0, VA | CI-hi < 0 (the mechanism) |
| **G** | NC, DAC, TTC, EP, C of the pick, VA | none separated worse (CI-hi < 0 => fails) |
| **R** | VA-r PDMS | meets P1 (CI-lo > 0), and G holds for VA-r on every sub-score other than DAC. Stronger than VDAC-TRK's "point > 0" (D6) |
| **X** | VA-SHUF PDMS | must NOT meet P1 (else INVALID) |

**Reported, not deciding:**
- VA-GT0 and VA's capture ratio VA / VA-GT0;
- switched tokens split into recoveries (C1's pick failed NC or TTC) and false moves;
- the 45 time-shifted tokens as a subset (no exclusion);
- every separated-worse row of every arm (`pi-report-every-failing-row`);
- the goal status: 92.5548 + VA vs 94.55;
- whether VA reaches gate F's +0.80 scale.

## 10. The four families (binding)
- LONGITUDINAL, LATERAL, TACTICAL and **STRATEGIC (in full; unpaused since the PI ruling of 2026-11-16, so never PAUSED)** run on VA's and VA-r's seams through the `run_fam_chain_ds.sh`-style role mapping, SMOKE=50 first.
- Each family has its own CI on the same windows, never pooled. All are required before ADOPT.
- Where a family cannot be computed, it is reported per family with the reason and the n.
- The family guard binds on VA; VA-r's families are reported (VDAC A1 item 2).

## 11. Outcomes (committed, in precedence order; each non-ADOPT outcome names its next arm, per Rule Zero)
**The next-arm rule** (from HC40, committed now; "gain" = HC40 dPDMS under R\*):
- **PERCEPTION-LIMITED:** VA < A0-HC40. The head does not even match perfect perception with a CV forecast.
  - Next: more labelled logs (the pickle route for all 524 POOL50 logs, about x2.2 the label tokens; needs a new PI go to re-stream the 7.05 GB trainval metadata). Then a LoRA trunk copy (the HB analogue).
- **FORECAST-LIMITED:** A0-HC40 <= VA < 0.5 x VA-GT0.
  - Next: temporal input to the head (t0 and t0 - 0.5 s through the same frozen trunk) under its own card. Forecasting is the measured dominant term: a0 -> d0 is +1.52 of d0's +2.26.
- **TRANSFER-LIMITED:** VA >= 0.5 x VA-GT0 on HC40, but navtest fails.
  - Next: calibration on logs outside C1's training set, if any exist (D9). Otherwise the LoRA copy.

**The outcomes:**
1. **INVALID:** any gate or control in §5 fails, or X meets P1. Fix the instrument and re-run. No bar moves.
2. **F2-STOP:** §8. No head is trained. Next: as in §8.
3. **CAL-NULL:** §6 steps 3-4 (HA-s0). Next: the next-arm rule read on HC40.
4. **ADVERSE:** VA's CI-hi < 0, or G fails on NC, TTC, EP or C (with or without DAC).
   - No tau or ranking is re-chosen on navtest.
   - Next: the next-arm rule. If R\* was R_P, also the agg32 arm under a new card, as a new read.
5. **TRADE-DAC:** P1, P2 and M hold, and G fails ONLY on DAC.
   - This is the mechanism disclosed in §0 item 4. It is **reported as written as not ADOPT**, with every separated-worse row, for a PI ruling.
   - Next: the joint read VT ∘ VA (the VDAC-TRK drivable veto, then the agent veto, then a ranking decided on HC40 the same way) under its own amendment (D7).
6. **NULL:** P1 fails, M fails, no harm. Next: the next-arm rule.
7. **MECHANISM-SMALL:** M holds, P1 or P2 fails, G holds. Next: the next-arm rule, with VA-r reported.
8. **SINGLE-SEED:** P1, P2, M and G hold; R fails. The result is *separated, single head seed, not yet a lever claim*. Next: HA-s2, read by these bars unchanged.
9. **ADOPT-CANDIDATE:** P1, P2, M, G and R hold, X fails P1, and CTRL-T or the families are PENDING (VDAC A1 item 3).
10. **ADOPT:** the same, plus CTRL-T PASS and all four families present, with none separated worse on a binding family component.
    - VA enters C1's selection. Deploying is the PI's call.
    - Next: goal status vs 94.55, then VT ∘ VA (D7).
- **Unnamed:** P1 holding while M fails, or anything else unmatched (VDAC A1 item 4). Reported as such.

⛔ Every outcome is reported as written. A FAILED arm leaves its next arm above. No bar, grid, tau, ranking or log set moves after a number is seen.

## 12. K ledger
- **Navtest table reads for heads:** VA, VA-r, VA-SHUF, VA-GT0, so **K + 4**.
- **Descriptive oracle cells** for gate F2: d0-MF x {agg32, pdac*p_ep}, so +2. These are ceilings like gate F's; the MM decides whether they count toward K.
- The non-chosen ranking adds none: it is never read on navtest.

## 13. Launch gate: what must change before `refe_vagt_f8` is mintable
Today `vagt_gate.py` registers `refe_vagt_f0` / `refe_vagt_f8` with `mintable: False` and `CARD = "NONE ..."` (`vagt_gate.py:62`, `:83`). The registration diff `vagt/build/patches/launch_gate_vagt.diff` is unlanded (`BUILD_REPORT.md` §2).

**What must change:**
1. Freeze this card. Set `CARD` to its path and sha256, and set `mintable: True` for `refe_vagt_f8` only. `refe_vagt_f0` stays unmintable, because gate F outcome 2 says CV alone is not built.
2. Register **three arm specs**:

   | spec | `--vagt-seed` | `--vagt-label-derange` | `--vagt-max-updates` |
   |---|---|---|---|
   | `refe_vagt_f8_s0` | 0 | 0 | 5000 |
   | `refe_vagt_f8_s1` | 1 | 0 | 5000 |
   | `refe_vagt_f8_shuf` | 0 | 1 | 5000 (D3) |

   Today `REGISTERED` pins seed "0" only (`vagt_gate.py:59`).
3. **New flag `--vagt-label-derange {0,1}`:** it does not exist (`grep derang` = 0 hits in `vagt_train.py`, `vagt_gate.py`, `vagt_labels.py`).
   - G-DVB entry `built`: the built dataset reports `derange` and the fixed-point count (0).
   - It is required in argv, with no disabling default (CLAUDE.md "check the DEFAULT").
   - Regression arm: the flag is set but the dataset is not deranged, and the gate must FAIL.
4. **G-DVB vocabulary per flag** (`vagt_gate.py:65-69`; a dest without an entry is REFUSED):

   | judged as | flags |
   |---|---|
   | built | ckpt_sha256, exclude_sha256, include_sha256, frame_index_sha256, seed, max_updates, batch, accum, epochs, lr, warmup, ctx_dim, width, heads, depth, queries, fut_steps, fut_source, w_exist, w_cls, w_box, w_yaw, w_vel, w_fut, **+ label_derange** |
   | data | ckpt, labels, exclude_logs, include_logs, frame_index, calib |
   | output | out |
   | free | frames, backbone, workers |
   | control | smoke_steps, smoke_batch, smoke_pool, smoke_synth_frames, build_only |

   - ⚠ **Proposed change: `--vagt-backbone` from `free` to `built`.** It must equal the checkpoint's meta.
   - `--vagt-frames` stays `free`, disclosed: frame bytes are not hashed, as in VDAC-TRK.
   - `POOL_KEYS = 22582` (`vagt_gate.py:47`) moves if the store is rebuilt. Any re-label means a new token.
5. **G-LIVE on the REAL C1 trunk and real frames.** Today it was run only on a tiny random trunk with synthetic frames (`BUILD_REPORT.md` §3-4). It must show:
   - a non-zero gradient on every head parameter (f8: 55 / 55 tensors in the smoke), with the future term computed over > 0 items (the existing refusal at `vagt_gate.py:299`);
   - **EXACTLY 0.0** gradient on every C1 trunk parameter;
   - a weight-0 control in which every head gradient is exactly 0.0;
   - a positive control: attached ctx gives the armed trunk a non-zero gradient;
   - the existing deliberate-regression arms, which must still make the gate FAIL.

   The real smoke needs `F:/safehead_cache/...` (C1) and the frame tree, which are forbidden paths for build agents. The MM or an authorised agent runs it (`vagt/build/run_smoke.sh` template).
6. **G-EVAL:** the new `vagt_dump.py` builds the identical head (a state-sha256 round trip). **G-CKPT:** a round trip. **G-SUITE:** the real pinned suite on a clean tree, 0 regressions, after landing. Re-run all ~69 `launch_gate` tests, because a pin edit moves the profile fingerprints. **G-CLOCK:** N/A, as declared ("labels read from a manifest-bound store"); the MM accepts or rejects that reason.
7. Tokens are minted by the gate only, never by hand. Each binds the commit, the argv sha256 and the data-manifest sha256s (agent store `ART/agentlab/MANIFEST.json`, HC40 store manifest, `HC40.txt`, POOL50, frame index).

## 14. Build items (before any training; each with tests and a deliberate-regression check)
- **B1:** land `vagt/build/*`, the tests and the registration diff; then the §13 edits. Landing is integration and belongs to the MM.
- **B2. `vagt_dump.py`:** one C1 pass per token, emitting logits, proposals, and HA-s0 / s1 / SHUF agents (existence, class, box, velocity, future). It runs on HC40 and navtest, and CTRL-PLAN / CTRL-DET bind it.
- **B3. `vagt_check_run.py`:** the NAVSIM-venv runner. It takes the tracked proposals, the agents, the mode {MF-T, MF-F, map} and a tau, and emits NC / TTC bits per proposal. It is sharded and resumable, and it implements CTRL-GT0 / RL / MONO.
- **B4. `vagt_read.py`:** sub-commands `calibrate` (§6), `guard` (§7, writes `CALIB.json`), `read` (§9, K + 4, outcome logic), `confirm` (CTRL-T and families).
  - Tests: synthetic empty-agent and all-veto sets (CTRL-ID), a monotonicity violation, the tie and boundary cases of the tau rule and of (g1)-(g3), and a fabricated R_P win with a new separated-worse row (must give R_A).
- **B5. Gate F2 runner** (a `ttc_dump.py` MF-T variant).

## 15. Compute and blockers (needs the PI's go; no pods, PI 2026-11-22)
All ESTIMATED.
- **GPU (dev-box RTX 4060), queued behind ENS (priority) and VDAC-TRK s0 / shuf / s1 and their dump, under the shared GPU lock:**
  - three heads at 5,000 updates each: about 15-20 h, scaled from the VDAC-TRK card §10 (a 10k head is about 10-13 h on this box);
  - the VDAC chain handoff estimates 1-3 h per 10k head (`ART/vdactrk/chain/HANDOFF_CHAIN.md`). The two estimates disagree by about 5x, so B1's first real smoke measures s/step;
  - plus the navtest dump (about 4.3 h) and the HC40 dump (about 1-1.5 h), both scaled from VDAC-TRK;
  - D10 offers a shared-trunk option.
- **CPU:**
  - F2: about 3-4 h on 3 shards (ttcveto measured about 3.2 s/token for 7 variants, `ART/ttcveto/HANDOFF.md`);
  - the HC40 sweep (2 heads x 10 tau + 7 arms): about 4 h on 3 shards;
  - navtest (4 arms): about 2-3 h.
- **Blockers, each with what unblocks it:**
  - PI GPU go → the PI;
  - POOL50 frames → the stream finishes about 00:00Z 11-30 (INHERITED, `DESIGN_DRAFT_VAGT.md`);
  - B6: G-FWD and the HC40 C1 forward, both PENDING on the commit gate (`B6/HANDOFF.md`);
  - the HC40 metric cache and `sh_label` (`hc40_mc_run.py`, not run);
  - the HC40 token subset (§6) → the MM;
  - D1 map ruling → the PI;
  - builds B1-B5;
  - the real-C1 G-LIVE → the MM or an authorised agent.

## 16. Registration (MM, at freeze)
`Project Steering/GOALS_AND_CLAIMS.md` row H-VAGT-TRK-1 (CARD FROZEN), citing gate F (outcome 2), D-TTC-CEILING-1 and this card's sha256, in the same commit.
