# PREREG_A1_FAN_HEADROOM -- E-NS-HEAD: does A1's own 149-candidate fan hold plans that NAVSIM scores better than A1's own pick?

Master Mind, 2026-12-03 ~16:10Z. **Sealed before any fan of A1 has been dumped or scored** (no fan-dump code exists yet; the
seam files carry the emitted plan only: `token, fingerprint, source, poses (n,8,3), knots (n,8,2), sampling, arm`).
Sealed by the sha256 in `PREREG_A1_FAN_HEADROOM.sha256.txt`, landed in the same commit.

## 1. Why (Rule Zero: the X2 verdict's next lever)
X2 (MEASURED, `results/x2_pod/verdict/X2_VERDICT.json`): A1 navtest PDMS 83.28, UNDERTRAINED; split D 0.697, **D_M 0.918 ->
committed reading "keep the refc trunk, port the PDM scorer first"**. The scoping note (`NAVSIM_PORT_NOTE_2026-12-03.md`, this
folder) establishes that the registered carrier of that port is H-L7-1's NAVSIM arm (`PREREG_L7_SCORER.md` N-OWN / N-L7S, bar N1
>= +1.0 PDMS), never trained; the PhysicalAI pilots that failed used ADE-imitation targets, not PDM targets. Before any scorer is
trained, the cheapest discriminating question is whether there is anything in A1's fan for a scorer to find. A selector cannot
exceed the best plan in its candidate set.

## 2. Arm, data, backend (fixed)
* Checkpoint: A1 `ckpt_ema_12478.pt`, md5 `e3190a46b908fcbbf296f1918240f5d6` (the X2 chosen snapshot). No training of any kind.
* Tokens: the registered NT-DECIDE selection sample, 2,089 navtrain tokens over 38 logs held out of A1's training pool
  (`navtrain_sample_inputs.json.gz`). **navtest is not touched.** Winner's curse disclosed: A1 was CHOSEN on this sample, so its
  own pick is optimistically placed here, which can only SHRINK the headroom H (conservative for HEADROOM).
* Inference seeds 0 and 1 (the X2 roll's `R8_LEGAL` / `R8_LEGAL_s1`).
* Backend B_POD: pod GPU roll through the banked bridge (unedited) with a loader/forward wrapper that DUMPS the fan (the
  `gate_knockout.py` pattern); pod CPU scoring in the NAVSIM v1.1 venv.
* Candidate scoring: each candidate's 8 knots -> `taniteval.bench.navsim.bridge.knots_to_navsim` (what the bridge submits) ->
  REFe's `navsim_pdm_targets.score_plans(parts, plans8)` unchanged, with `parts` = the fields of NAVSIM's own MetricCache for the
  token from the pod's selection cache `metric_cache_navtrain_sample` (trajectory, ego_state, observation, centerline,
  route_lane_ids, drivable_area_map). PDMS per candidate = NAVSIM v1.1 aggregation of score_plans' sub-scores.

## 3. The statistic
Per token t and seed s, over the 149 candidates c: `own = PDMS(c = sel_idx)`, `oracle = max_c PDMS(c)`.
**H = mean_t (oracle - own) x 100, two-seed mean.** Interval: log-cluster bootstrap over the 38 logs, B 2000, seed 0, per seed.
Inference floor F_H = |H_s0 - H_s1|, reported.

## 4. Outcomes (committed now)
| outcome | rule | what it means / next lever |
|---|---|---|
| **HEADROOM** | H >= 8.0 | a better plan is usually in the fan -> step 2: L7-NS pilot (PDM targets on a navtrain-train A1 fan bank, log-disjoint val, 2 training seeds, bar N1 >= +1.0 on this sample); the capture roll is a PI-compute item if the pod is gone |
| **PARTIAL** | 3.0 <= H < 8.0 | step 2 at pilot size anyway, its heads ranked by the sub-score holding most of the headroom |
| **NO-HEADROOM** | H < 3.0 | a learned selector cannot plausibly reach N1 on A1; the D_M reading is not a usable lever on THIS fan -> the residual lives in the generator (train length = the pending 4-epoch go; fan design) |

Rationale for 3.0 (INHERITED, not deciding): REFe's scorer-only step gained +3.79 navtest PDMS; a learned selector realises a
fraction of the oracle gap, so below 3 the expected gain sits at or under N1 = +1.0. The thresholds are fixed here and are not
revisited after the data.

## 5. Controls -- all must PASS before any outcome is drawn
* **K1 identity:** for every token and seed, the dumped candidate at `sel_idx`, through `knots_to_navsim`, equals the seam's
  emitted `poses` (max abs diff <= 1e-5) on 2,089 / 2,089; the dumped `knots[sel_idx]` equals the seam `knots` exactly.
* **K1-MUT (deliberate regression):** the same check with `own := candidate (sel_idx + 1) mod 149` must FAIL.
* **K2 N_SEL (the scorer path reproduces the harness):** score_plans PDMS of the own candidate vs the harness per-token PDMS for
  A1 EMA-12,478 on this sample (`results/selection_pod/scores/r8sel_ema12478_R8_LEGAL{,_s1}/*.csv`, the X2 selection scores,
  seed for seed): >= 98 % of tokens within 1e-3, mean |diff|
  <= 0.5 x100. A fail stops the read: the headroom would be measured with a different ruler than the baseline.
* **K3 fan shape:** 149 finite candidates per token; no NaN sub-score.
* **K4 bound:** oracle >= own for every token (a violation is an index misalignment).
* **K5 seed coverage:** both seeds, 2,089 tokens each, the token set equal to the sample inputs.

## 6. Beside, never deciding
Per-sub-score gap (NC, DAC, EP, TTC, C) of the oracle candidate vs own; fraction of tokens with own == oracle; mean PDMS of a
uniformly random candidate; the model's own `sel_score` (if dumped) vs true PDMS, within-token Spearman. **Four families:**
paired oracle-pick seam vs own seam via `paired_families_navsim.py` (LONGITUDINAL, LATERAL, TACTICAL as the tool computes them;
distance keeping and STRATEGIC reported UNAVAILABLE with the reason, as in X2). Tier: T1-family NAVSIM v1.1 PDMS, non-reactive
open loop -- and an ORACLE selection is not a deployable result: H is a ceiling, never a capability claim.

## 7. Admissibility
No ego state, nav or situation-classifier output enters anything new at inference: this is a scoring of plans A1 already
produced. PDM sub-scores, maps and GT agents are label-side only (PI 2026-08-03). No navtest token or log is read.
