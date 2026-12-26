# PREREG_VAGT_TRK: a vision-only agent checker (NC + TTC) on C1's TRACKED proposals, then one HC40-chosen ranking (H-VAGT-TRK-1)

**Status: final text, for the Master Mind (MM) to freeze by sha256 (`PREREG_VAGT_TRK.sha256`).** Freezing, registration and landing are the MM's. No VAGT head, head dump, calibration or head-based navtest number exists at the time of writing. The MM's binding decisions D1-D13 (`ART/vagt/card/MM_DECISIONS.md`) are folded in (§17).

**Validity condition (gate F2, §8).** This card applies ONLY if `ART/ttcveto/mft/gate_f2.py` writes `"outcome": "OUTCOME 2 STANDS (map-free)"` to `ART/ttcveto/mft/GATE_F2.json`. Any other F2 outcome (`STOP AT THE MAP TERM`, `VOID`) means no head is trained under this card (§8, §11 outcome 2). F2's result is not part of this card: when this text was written, `GATE_F2.json` did not exist.

**The checker at inference is MF-T** ("map-free, conservative"): every map-derived NC / TTC term is the constant True. No HD map is read at inference (PI ruling 2026-11-28, D1).

**PI go (verbatim, 2026-11-29):** *"Go for the GPU run once F2 clears"* (scope and conditions in §15).

Conventions:
- Path shorthand: `ART/` = `E:/Projects/TanitAD-artifacts/`.
- Units: PDMS and sub-score deltas are x100 (C1 = 92.5548). Goal: navtest PDMS >= 94.55, so the gap is +1.995.
- Evidence tags: `[M·T1]` = MEASURED, tier T1 (open loop, NAVSIM non-reactive PDMS by table lookup); `[M]` = MEASURED, not a driving metric (a count, hash, parameter count or test result; tier n/a); `[I]` / `[I·T1]` = INHERITED (another artifact, not re-derived for this card); `[E]` = ESTIMATED; `[H]` = HYPOTHESIS. A tag on a table header or a bullet covers every number in it. Bars, grids and recipe values are committed constants, not evidence, and carry no tag.
- Template: `ART/vdactrk/PREREG_VDAC_TRK.md` + `AMENDMENT_1.md` + `AMENDMENT_2.md` (the same frozen-C1 aux-head framework). Where this card is silent, VDAC-TRK's text and AMENDMENT_1's interpretations apply.

## 0. What is known before this card (disclosure)
Items 1-6 are MEASURED, tier T1, on C1's banked harness-exact table (12,146 navtest tokens / 136 logs). The estimator is the paired log-cluster bootstrap, 10,000 draws, seed 20260927. Each is descriptive, with oracle agents; none comes from a head.

**Gate F (`ART/agentlab/gate_f.py` AMENDMENT 1, result `ART/agentlab/GATE_F.json`): OUTCOME 2, decided by d0, ranking pdac*p_ep.** Checker nc_ttc (a proposal survives iff NC > 0 and TTC > 0; all vetoed => C1's pick), with the scorer's map logic. Source: `ART/ttcveto/TTC_FEASIBILITY.json`, `TTC_RESULTS_AUTO.md`. Controls 1-5 PASS.

| cell (t0-annotated agents, phantom-free) `[M·T1]` | agg32 | pdac*p_ep |
|---|---|---|
| d0: true future | +2.262 [+1.808, +2.739], 518 switched (502 better / 6 worse) | +3.341 [+2.820, +3.899], 9,521 switched (5,079 / 174) |
| a0: constant velocity | +0.740 [+0.509, +0.989], 1,106 switched (348 / 216) | +0.319 [-0.046, +0.698], 9,455 switched (4,658 / 719) |
| c: cache oracle (ceiling) | +2.466 [+1.966, +2.989] | +3.650 [+3.082, +4.251] |

What follows from it, and what the card is built around:
1. **The forecast is the lever.** a0 -> d0 moves agg32 from +0.740 to +2.262 `[M·T1]`, on the same t0 agent set.
2. **pdac*p_ep is a re-ranking, not only a veto.** It switches about 78 % of tokens under the oracle forecast (d0: 9,521 / 12,146) and under constant velocity (a0: 9,455 / 12,146) `[M·T1]`, so its safety rests on the checker's recall over ALL 64 proposals.
   - At a0 quality it loses to agg32, and its TTC goes separated worse: -1.268 [-2.042, -0.536] `[M·T1]`.
3. **Flag quality on C1's pick** (`TTC_RESULTS_AUTO.md`, "Flag quality") `[M·T1]`:
   - TTC recall: d0 0.917 (520 / 567, 0 false flags); a0 0.540 (306 / 567, 894 false flags).
   - NC recall: d0 0.908 (128 / 141); a0 0.383 (54 / 141, 342 false flags).
   - ⇒ The **irreducible floor** is about 8 % of the TTC failures. It comes from agents that appear after t0 or are not annotated at t0. No t0 camera can fix it.
4. **⚠ DAC moves the wrong way, even under the oracle.** The checker has no DAC term, so a switch can land on a DAC-failing proposal. This is why G stays strict and TRADE-DAC exists (D2; §9, §11).

   | cell `[M·T1]` | dDAC |
   |---|---|
   | c, agg32 | -0.074 [-0.145, -0.016], **separated worse** |
   | d0, agg32 | -0.049 [-0.113, **0.000**] (the CI-hi is exactly 0.0) |
   | a0, agg32 | -0.206 [-0.300, -0.121], separated worse |
   | a0, pdac*p_ep | -0.321 [-0.530, -0.107], separated worse |
   | d0, pdac*p_ep | -0.156 [-0.371, +0.065] |

5. **Comfort (C) was not tabulated for the nc_ttc cells. It is UNMEASURED.** For context, the NC&DAC&TTC oracle with the p_ep ranking has C -0.288 [-0.429, -0.156] `[M·T1]`, separated worse (`ART/selector_lab/PART_B2_TTC.json`).
6. **Sensitivity to i.i.d. TTC-bit errors** (`PART_B2_TTC.json` `ttc_realistic`; NC&DAC oracle; ranking p_ep, NOT pdac*p_ep; 5 seeds) `[M·T1]`:

   | e_miss | agg32 | p_ep |
   |---|---|---|
   | 0.10 | +3.53 | +3.94 |
   | 0.25 | +3.11 | +2.73 |
   | 0.50 | +2.74 | +1.68 |

   - Read: the progress ranking wins only at a low miss rate. Misses cost far more than false alarms (`ART/selector_lab/SELECTOR_LAB.md` PART B).
   - ⚠ The errors there are i.i.d. Real perception errors are correlated.
7. **The map term (D1).** NAVSIM's NC and TTC loops read map-derived inputs. In the copies inside `ART/vagt/build/vagt_checker.py` `[M]`:
   - NC (`:207`) and TTC (`:262`) use `sc._ego_areas` [MULTIPLE_LANES | NON_DRIVABLE_AREA];
   - TTC (`:268`) uses `sc._drivable_area_map.is_in_layer(..., INTERSECTION)`.

   Under the PI ruling of 2026-11-28 ("Vision-predicted map": no HD map at inference, not even as an upper bound) those are inference-time map inputs. Every number in gate F assumes them.
   - The cases that depend on it are a minority, but they are real `[M·T1]`. NC: 14 / 141 ship-NC0 picks are ACTIVE_LATERAL with multi-lane/off-road (`ART/ncveto/NC_RESULTS_AUTO.md`). TTC: 50 / 567 ship-TTC0 picks come through the lane/intersection branch (`TTC_RESULTS_AUTO.md`).
   - The map-free form MF-T exists in the gate-F2 dump (`ART/ttcveto/mft/ttc_dump_mft.py:125`, `:173`: `multi = True if mapfree`; at `:179` the INTERSECTION query is then short-circuited, so it is never evaluated) `[M]`. **`vagt_checker.py` has no MF-T mode yet** (`grep mapfree` = 0 hits) `[M]`; B3 adds it (§14).
8. **Checker adapter** (`ART/vagt/CHECKER_CONTROL.json`, 6 tokens x 64) `[M]`:
   - the cache observation reproduces 384 / 384 NC and TTC;
   - GT labels vs variant d: NC 376 / 384, TTC 344 / 384. The MM addendum in `BUILD_REPORT.md` explains this by cache phantoms (16 / 16, `vagt/build/diag_t0set.py`);
   - the adapter vs the phantom-free **d0** has **not been run** (CTRL-GT0 below);
   - the +3 m regression arm drops (TTC 320 / 384).
9. **Labels** `[M]`:
   - DB store: 252 logs, 23,628 tokens (`ART/agentlab/MANIFEST.json`, 252 / 252 logs carry a per-log sha256). C-PKL PASS. C-OBS FAIL as written. C-OBS-v2 PASS. Root cause: one token where OpenScene drops a frame. 45 / 12,146 navtest tokens (0.37 %) are time-shifted in the scorer (`ART/agentlab/LABELS_REPORT.md`, `LABELS_ADDENDUM_COBS2.md`).
   - HC40 pickle store: 27 no-DB logs, 18,731 tokens (a superset), `seq_uniform`. C-HC40 PASS (`ART/agentlab/hc40/HC40_LABELS_REPORT.md`; `ART/agentlab/hc40/MANIFEST.json`, 27 / 27 logs with a per-log sha256).
   - Train overlap: 22,582 tokens on 239 non-HC40 logs, all in POOL50. HC40 has 13 / 40 logs in the DB store, 1,046 tokens (`ART/vagt/OVERLAP_COUNT.json`, `BUILD_REPORT.md` §1).
10. **HC40 is consistent with being IN-SAMPLE for C1 (D9; MEASURED by the MM 2026-11-29 ~21:05Z, recorded in `MM_DECISIONS.md` "D9 answered"; T1 tracked; `F:/vdactrk_trk_hc40/lab/*.lab.npz` x `F:/vdactrk_hc40_c1/hc40_dump.npz` k_ship; not re-derived for this card)** `[I·T1]`:

    | C1 | HC40 (3,482 tokens, 40 logs) | navtest |
    |---|---|---|
    | ship PDMS | **95.917** | 92.555 |
    | best-of-64 | 99.599 | 99.353 |
    | ship NC failure rate | 0.26 % (about 9 picks) | 1.16 % |
    | ship DAC failure rate | 0.43 % (about 15 picks) | 1.78 % |
    | ship TTC failure rate | 2.56 % (about 89 picks) | 4.67 % |

    HC40 is navtrain, and C1 trained on navtrain (`Project Steering/MODEL_REGISTRY.md` §14) `[I]`. Consequences: §6, §7, §11 and §18.
11. **The HC40 calibration token list is fixed before any head trains (D4):** `ART/vagt/card/HC40_VAGT_TOKENS.txt`, **3,482 tokens, 40 logs (13 DB-labelled, 27 pickle-labelled), sha256 `c952d509cd2d1644c85dcbc8ceebb46bacd8eeb588cd2ee749c85229a0b97d50`** `[M]` (re-hashed from the file bytes for this card; 3,482 lines; equals `HC40_VAGT_TOKENS.json`). Selection: §6.

## 1. Question and hypothesis
**Question:** C1's own cameras feed a head that predicts agents (box, velocity, 8-step future). NAVSIM's own NC and TTC loops, in their map-free form MF-T, run on those agents against the TRACKED execution of each of C1's 64 proposals, as a hard veto, and one HC40-chosen ranking picks among the survivors. Does this raise C1's navtest PDMS past the selection-lever bar, with no separated-worse sub-score?

**H-VAGT-TRK-1:** yes `[H]`. TTC is C1's most frequent pick failure (567 / 12,146 = 4.67 %; NC 1.16 %, DAC 1.78 %; `TTC_RESULTS_AUTO.md`) `[M·T1]`, and 91.7 % of the cache oracle's gain is reachable with perfect t0 perception and a true future (d0 share of ceiling 0.917: agg32 +2.262 of +2.466, §0) `[M·T1]`. C1 itself outputs no agents (`refe/model.py`; `[I]` from `DESIGN_DRAFT_VAGT.md`).

## 2. Admissibility (binding rules, checked)
**Head inputs (vision only):**
- The input is `visual_ctx = scene_proj(backbone(img) + pos3d(img, calib))`, read from the FROZEN C1 trunk (`vdt_train.py:436-446`, quoted from the tip export `ART/vagt/tip/.../refe/vdt_train.py`) `[I]`.
- Images and the rig calibration only. The head reads **no ego state, goal, command, route, map, or situation-classifier output**.
- The planner is never changed: C1's weights, logits and proposals stay bit-identical (CTRL-PLAN).

**Checker inputs at inference:**
- the head's agents (existence > tau);
- C1's 64 proposals, tracked by NAVSIM's PDMSimulator, which reads only the plan and the t0 ego status (`[I]` from `PREREG_TRKSCORE.md` via the VDAC-TRK card §2);
- C1's own logits, for the ranking (agg32, p_dac, p_ep = sigmoid of C1's columns; `ttcveto/ttc_analyse.py:47-118`).

**No HD map at inference (D1). The checker is MF-T** in every arm that is read:
- every `multi` term (MULTIPLE_LANES | NON_DRIVABLE_AREA) and the INTERSECTION test are the constant True;
- so NC counts every ACTIVE_LATERAL hit as at-fault, and TTC counts every intersecting agent that is not behind the ego.

Why this form:
- It is monotone. MF-T's veto set is a superset of the map version's on every proposal (`vagt_checker.py:212`, `:268`, quoted above), so it adds false alarms and no misses.
- False alarms are the cheap error.
- CTRL-MONO checks the monotonicity, CTRL-NOMAP checks that no map object is read, and gate F2 prices the cost on the oracle (§8).

**Where the map is still admissible: the label side and instrument identities only** (labels may use anything, PI rule 2026-08-03). These are:
- the definition of the camera-visible failure set `vis` (§6);
- CTRL-GT0 (a harness identity against d0);
- CTRL-MONO (i).

⛔ No arm is read with the map in the checker, not even as a bound on HC40: the PI declined "Both: HD map as a bound" on 2026-11-28. The draft's VA-MAP arm is removed for this reason.

**Red-light polygons** are skipped by both loops (`vagt_checker.py:205`, `:260`) `[M]`. The inference mode therefore runs the checker parameter `keep_base_red_lights=False`. CTRL-RL proves that this changes nothing.

**Situation classifier:** never read. **Goal path:** none.

**Labels:** nuPlan DB and OpenScene pickles (ego, other agents, future poses) are fine on the label side, per the PI rule of 2026-08-03.

## 3. Arms
**Heads** (gate F outcome 2 means the 8-step future is built and CV alone is not). Each head is its own training run with its own launch-gate token. There is no merged s0 + SHUF trunk pass (D10).

| head | launch-gate profile | (`--vagt-fut-steps`, `--vagt-seed`, `--vagt-label-derange`) | role |
|---|---|---|---|
| **HA-s0** | `refe_vagt_f8` | (8, 0, 0) | primary |
| HA-s1 | `refe_vagt_f8_s1` | (8, 1, 0) | replicate (the head's training variance; H-ESTIM-SEED-1) |
| HA-SHUF | `refe_vagt_f8_shuf` | (8, 0, 1) | deliberate regression: the s0 recipe, 5,000 updates, with each training token's label set replaced by another token's (D3) |

- `--vagt-label-derange` is REQUIRED (no default): 0 = off (s0, s1); k >= 1 = the seed of a fixed Sattolo derangement (one n-cycle, so no fixed points; a bijection, so the label distribution is kept; the same map every epoch). HA-SHUF uses 1 (`vagt_train.py:77`, `:172`; `BUILD_REPORT.md` 2026-11-29 addendum).
- `refe_vagt_f0` (fut-steps 0) stays registered and is never minted: gate F outcome 2 says CV alone is not built.

**Selection arms** (CPU; each changes only which of C1's proposals is picked; every checker below is MF-T):

| arm | agents | where read | role |
|---|---|---|---|
| **VA** | HA-s0 at tau*_0, the ranking R* from §7 | HC40 + navtest | **primary** |
| VA-r | HA-s1 at its own tau*_1, R* | HC40 + navtest | replicate |
| VA-SHUF | HA-SHUF at tau*_0, R* | HC40 + navtest | must NOT meet P1 (bar X) |
| VA-GT0 | GT t0-annotated agents, scorer-aligned true future (`sc_fut`), the head's BEV range, R*. On navtest built by the pickle route on the scorer's frame sequence (D13) | HC40 + navtest | the realisable ceiling for this design (reported; capture ratio) |
| VA-SHIFT3 | HA-s0's agents moved +3.0 m along ego y at every step, tau*_0, R* | HC40 only | deliberate regression (C-SHIFT) |
| VA-CV | HA-s0's boxes + its velocity, CV forecast (`cv_vel`), tau*_0, R* | HC40 only | attribution: forecast head vs CV |
| A0-HC40 | GT t0 boxes, CV forecast (a0 on HC40), R* | HC40 only | attribution: perfect perception, CV |

**Pick rule (every arm):**
- survivors = proposals with checker NC > 0 and TTC > 0;
- pick = argmax of R* over the survivors;
- all vetoed => C1's pick.

This is exactly `ttc_analyse.py`'s `pick_from`.

## 4. Recipe and data
- **Trunk:** C1, frozen, `--vagt-ckpt-sha256 f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4` (`vagt_gate.py:45`, = the VDAC-TRK pin) `[M]`. Backbone `vitl16` (`--vagt-backbone`, judged `built`, D12), 4 cameras.
- **Head** (`ART/vagt/build/agent_head.py`; 2,396,965 params at f8 `[M]`, `vagt_gate.py:52`):
  - 64 queries, query self-attention, 2 x REFe `CrossBlock(256, 8)` over `visual_ctx`;
  - outputs: existence, class {vehicle, pedestrian, bicycle, static}, box (x, y, sin, cos, l, w), velocity, 8 x (dx, dy, dyaw) at 0.5 s;
  - BEV range x in [-32, 72), y in [-32, 32) m (`vagt_labels.py:21`).
- **Loss:** Hungarian matching through the reused `agent_slots.match_slots`, BCE existence, CE class, L1 box / velocity / future, masked by validity.

| lever (flag) | value | provenance |
|---|---|---|
| batch / accum / epochs (`--vagt-batch`, `--vagt-accum`, `--vagt-epochs`) | 8 / 1 / 2 | **copied from VDAC-TRK** (`vdt_gate.py:66`, `[I]`) |
| lr / warmup (`--vagt-lr`, `--vagt-warmup`) | 2e-4 / 50 | **copied from VDAC-TRK** |
| optimiser | AdamW (0.9, 0.999), wd 0.01 | **copied from VDAC-TRK** (`vdt_gate.py:80` `[I]`; `vagt_gate.py:75` `REGISTERED_BUILT`) |
| max updates (`--vagt-max-updates`) | 5,000 for all three heads | VAGT-specific: 22,582 keys / 8 = 2,822 steps per epoch `[M]`, so 10,000 is unreachable in 2 epochs (`BUILD_REPORT.md` §4) |
| ctx_dim / width / heads / depth / queries (`--vagt-ctx-dim`, `--vagt-width`, `--vagt-heads`, `--vagt-depth`, `--vagt-queries`) | 256 / 256 / 8 / 2 / 64 | depth and width copied from the VDAC-TRK head pattern; queries VAGT-specific |
| fut_steps / fut_source (`--vagt-fut-steps`, `--vagt-fut-source`) | 8 / `obs` (GT-observed true time, `fut/fmask`) | gate F outcome 2; `obs` per `LABELS_ADDENDUM_COBS2.md` ("the right target for training a forecaster") |
| w_exist / w_cls / w_box / w_yaw / w_vel / w_fut (`--vagt-w-*`) | 1.0 / 1.0 / 0.2 / 1.0 / 0.1 / 0.1 | **VAGT-specific, untuned, no evidence** (`vagt_gate.py:62-65`, `:83`) |
| workers (`--vagt-workers`) | 3 | free (throughput only) |

All values are pinned in `vagt_gate.py` `REGISTERED` (`:62-65`); the per-arm triple in `ARMS` (`:61`) `[M]`.

**Data:**
- **Train (D11): the label-store tokens of the 239 non-HC40 DB logs** (22,582 tokens `[M]`, all inside `POOL50_logs.txt`, sha256 `228af37cf052f4387e11e741138c5c09cb8eb9d2fb91f0c2184008a26da9caa1`, `vagt_gate.py:47`). The trainer asserts three exclusions: HC40 (`HC40.txt`, sha256 `d37db6af79d65e180b3bb33fc94eb24b1ec7dde16e7eaca5e019ccf02bcc71b9`, `vagt_gate.py:46`), navtest (the 564-log frame index holds no navtest log, `LABELS_REPORT.md`), and every log outside the include list.
- **Label stores, pinned by per-log sha256 (D12)** `[M]`: `ART/agentlab/MANIFEST.json` (252 logs; file sha256 `1e5ca404abbe54b42bc7da93b231766aae1184116addaceba0d31df73e89fddc`) and `ART/agentlab/hc40/MANIFEST.json` (27 logs; file sha256 `37a09dd8b55fdbfaedca738e8e75717bc14ad698ee7b7062a290993e5efbf74b`). A rebuilt store is a new data manifest and needs a new token (`POOL_KEYS = 22582`, `vagt_gate.py:50`).
- **Calibration:** HC40 only, on the fixed token list (§6).
- **Navtest** is never used for fitting, tau, ranking or any threshold. It is read once, in §9.
- **Frames:** the POOL50 stream (VDAC-TRK AMENDMENT_2); HC40 frames per B6 coverage (`ART/vdactrk/build/b6/B6_REPORT.md`: 3,482 tokens, 0 missing jpg `[I]`). Frame index sha256 `eddf32845a6136abb7628e3d65ca6fb673933f13be11c797074ddf9c9b73d674` (`vagt_gate.py:49`).
- **Reported with every result:** the head saw 239 of the 524 POOL50 logs, because only those have agent labels (§18).

## 5. Gates and controls (each can FAIL; any FAIL = INVALID: fix and re-run that step, no bar moves)
- **Launch gate:** each of HA-s0 / s1 / SHUF needs a `launch_gate.py` PASS token on its own registered profile (§13). No token, no training. Tokens are minted by the gate only, never by hand.
- **ZG (post-train):** run `vdt_zerograd.py`-style on each head checkpoint.
  - Every head parameter, the future head included, must carry Adam state with non-zero `exp_avg`.
  - The optimiser must hold no trunk parameter.
  - Regression arm: a checkpoint with the future head's state removed must FAIL.
- **CTRL-PLAN:** C1's logits and proposals in the VAGT dump equal the banked seam (`stage2_p5c_c1.proposals.npz`, `trk_c1.npz` `s_plan`, `k_ship`) bit-for-bit, on navtest and on HC40 (`hc40_dump.npz`).
- **CTRL-DET:** a second dump pass of the first 100 sorted navtest tokens. Predicted agents must agree within 1e-5, and the checker bits must be identical. ⇒ Inference variance is zero by construction (deterministic head and checker; no sampling).
- **CTRL-ID:**
  - an empty agent set with agg32 gives C1's pick on 12,146 / 12,146 and the mean 92.5548 (± 5e-5);
  - an all-veto set gives C1's pick under BOTH rankings, Delta exactly 0.0.
- **CTRL-GT0 (checker-adapter identity, phantom-free; label side):**
  - Setup: the adapter in mode `gt_sc` WITH the scorer's map logic (a harness identity, never an arm), on t0-annotated GT agents. The labels are built from the navtest pickles on the scorer's own frame sequence (the C-OBS-v2 route; D13), clip off, no BEV range. The DB route is not used: the DB-to-log correspondence for navtest is UNVERIFIED.
  - Check: NC and TTC bits must equal ttcveto **d0** on **100 %** of the proposals of the first 300 sorted navtest tokens (19,200 proposals).
  - Regression arm: +3 m on every agent must break it.
- **CTRL-RL:** `keep_base_red_lights` False vs True gives identical NC / TTC bits on the CTRL-GT0 sample.
- **CTRL-MONO:** two checks, on HC40, on every proposal.
  - (i) With GT0 agents, the MF-T veto set is a superset of the map-logic veto set (label side).
  - (ii) For HA-s0, the veto set at tau_i is a superset of the set at tau_j whenever tau_i < tau_j.
- **CTRL-NOMAP (D1):** the MF-T checker runs with the scenario's map object (`_drivable_area_map`, and the map-derived `_ego_areas`) replaced by a stub that raises on any access, on the first 100 sorted HC40 tokens, and its bits equal the unstubbed MF-T run. Regression arm: the map-logic mode under the same stub must raise.
- **C-SHUF:** HA-SHUF's HC40 vehicle recall at 2 m (BEV centre distance, |x| < 40 m, at tau*_0) must be < 0.5 x HA-s0's. Otherwise the derangement did not remove the information.
- **C-SHIFT:** VA-SHIFT3's HC40 gain under R* must be < 0.5 x VA's HC40 gain under R*.
- **CTRL-T (harness confirmation):** VA's picks become seam rows built from C1's planned-proposal dump, and are scored by the pinned harness. The harness CSV must equal the table at VA's picks to 1e-6 on every token. Until then every VA number is PROVISIONAL (VDAC AMENDMENT_1 item 3: absent = PENDING, never PASS).

## 6. Calibration on HC40 (navtest is never read for it)
**Token set (D4, fixed): `ART/vagt/card/HC40_VAGT_TOKENS.txt`, 3,482 tokens, 40 logs (13 DB-labelled, 27 pickle-labelled), sha256 `c952d509cd2d1644c85dcbc8ceebb46bacd8eeb588cd2ee749c85229a0b97d50`** `[M]` (one `<log> <token>` per line, sorted; coverage counts in `HC40_VAGT_TOKENS.json`).
- Built by `ART/vagt/card/make_hc40_tokens.py` (MM, 2026-11-29), read-only on every input, after the HC40 tracked scoring wrote `F:/vdactrk_trk_hc40/DONE_all` (marker 22:08 local, list 22:13 local) `[M]`.
- Selection: the tokens of C1's B6 HC40 forward dump (`F:/vdactrk_hc40_c1/hc40_dump.npz`, 3,482 tokens = the set C1 was forwarded on, so the frames were present) that ALSO carry:
  - an agent label (the DB store `ART/agentlab/label_store/` for 13 logs; the pickle store `ART/agentlab/hc40/label_store/` for 27, matched by token name);
  - a harness-exact tracked-score row (`F:/vdactrk_trk_hc40/lab/<log>.lab.npz`; `tr_nc..tr_pdms [n,64]`).
- Dropped: 0 for no agent label, 0 for no tracked row `[M]`.
- No content filter. `seq_uniform` restricts ONLY the forecast-ADE subset below.
- The HC40 bootstrap is the paired log-cluster bootstrap over the 40 HC40 logs, 10,000 draws, seed 20260927.

**⚠ In-sample calibration (D9).** HC40 is consistent with being in C1's training set (§0 item 10). So tau, the ranking guard (§7) and the next-arm rule (§11) are calibrated on an easier, likely in-sample population: C1's HC40 ship PDMS is 95.917 against 92.555 on navtest `[I·T1]`. The miss target below is computed over ALL proposals' camera-visible failures, not only C1's pick, because the pick has only about 9 NC- and 89 TTC-failing cases on HC40 `[I·T1]`.

**Definitions** (HC40, per proposal, truth = `tr_*` from the harness labels; "fails" = tr_nc == 0 or tr_ttc == 0):
- `vis` = the true-failing proposals that the GT0 agents flag *under the scorer's map logic* (a label-side definition, never an arm). These are the camera-visible failures; the irreducible floor is excluded by construction.
- `e_miss_vis(tau)` = P(the head's MF-T checker passes the proposal | vis).
- `e_fa(tau)` = P(the head's MF-T checker vetoes the proposal | truly passing), over all proposals. `e_fa_floor` = `e_fa` of VA-GT0 under MF-T, which is the cost of the conservative logic alone.

**The tau rule (D5)** (per head; grid T = {0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90}; existence = sigmoid(logit); **one tau for all classes**, no per-class tau). By CTRL-MONO (ii), e_miss_vis falls and e_fa rises as tau falls.
1. **Target: `e_miss_vis <= 0.25`** (misses are the costly error). tau* = the **largest** tau in T that meets it, which is the fewest false alarms at the target.
2. If no tau meets it: tau* = the **smallest** tau in T with `e_fa <= 0.20 + e_fa_floor` (the most recall within the false-alarm budget). This branch is recorded as `TARGET_MISSED`, and §7 (g1) then forces agg32.
3. If no tau satisfies (2): **CAL-NULL**.
4. If at tau*_0 neither ranking has an HC40 PDMS gain > 1e-9 (VDAC A1 item 5): **CAL-NULL**.
5. tau*_1 is chosen for HA-s1 by the same rule. If only HA-s1 fails, VA-r is not read and R fails (VDAC A1 item 1).

**Why these constants:**
- 0.25: in the i.i.d. grid (§0 item 6), 0.25 is the largest miss rate at which agg32 still keeps more than 3/4 of its oracle (+3.11 of +4.04 `[M·T1]`). It is also where the progress ranking has already fallen below agg32 (+2.73), so the target is the regime in which the ranking question is still open.
- 0.20: VDAC-TRK's "false alarms nearly free" point (`PREREG_VDAC_TRK.md` §0) `[I]`.
- One tau for all classes: a per-class tau would add selection on HC40 (D5).

**Forecast-quality measurement (HC40; reported, not deciding, except through §7 and the next-arm rule):**
- **Realised veto quality on C1's HC40 picks:** recall on picks with tr_nc == 0 or tr_ttc == 0, split by NC and TTC, and false flags on passing picks, for VA, VA-r, VA-GT0, A0-HC40 and VA-CV (all MF-T).
- **The same over all proposals:** e_miss (total and vis) and e_fa at every tau (the curve).
- **Perception:** recall and precision at 2 m by class, by bearing (front |b| < 45 deg / side / rear) and by range (0-5 / 5-10 / 10-20 / 20-40 m). Also the surplus-agent drop count (more than 64 in range).
- **Forecast:** ADE and FDE of the 8-step future on matched true positives with valid `fmask`, on `seq_uniform` tokens only. Compared against CV from the head's own velocity and CV from GT velocity.
- **C1's HC40 ship PDMS** (95.917, D9), repeated beside every HC40 gain so that the in-sample population is visible.
- **The HC40 gain curve** over T under both rankings, and the paired R_P - R_A difference with its CI.

## 7. The ranking guard (decided on HC40 with HA-s0 at tau*_0, BEFORE any navtest PDMS is computed for a head)
R_A = agg32. R_P = pdac*p_ep, gate F's ranking. Both use C1's own logits.

**R\* = R_P if and only if ALL three hold. Otherwise R\* = R_A.**
- **(g1) The target was reachable:** tau*_0 came from step 1 of the tau rule (`e_miss_vis(tau*_0) <= 0.25`, not `TARGET_MISSED`). This is the forecast-quality threshold: at e_miss >= 0.25 the i.i.d. grid already ranks agg32 above the progress ranking.
- **(g2) Realised gain:** HC40 mean dPDMS vs C1's pick under R_P >= the same under R_A (point estimates; the paired difference is reported with its CI).
- **(g3) R_P adds no separated-worse row:** no HC40 sub-score of the pick (NC, DAC, TTC, EP, C) is separated worse than C1 under R_P (CI-hi < 0) unless the same sub-score is also separated worse under R_A. That failure is what a weak forecast looks like (a0 under pdac*p_ep: TTC -1.268, NC -0.239, DAC -0.321 `[M·T1]`).

R\* is written, with every HC40 number, to `CALIB.json`. The MM records its sha256 in the register **before** the navtest checker bits are joined to `tr`.
- **One ranking reaches navtest, and it is read once.** The other ranking is never computed on navtest for a head.
- R\* applies to every arm (VA-r, VA-SHUF, VA-GT0). HA-s1's own (g1)-(g3) are reported, not deciding.
- The ranking that gate F2 names (`GATE_F2.json` `ranking`) is reported beside R\*. It does not set R\*.
- ⚠ (g2) and (g3) rest on about 89 TTC-failing C1 picks on a likely in-sample HC40 (D9) `[I·T1]`, so the guard's HC40 gain is noisy and optimistic. (g1) and (g3) exist so that this point estimate cannot choose the riskier ranking by itself.

**Why this rule:**
- Gate F chose pdac*p_ep from an oracle forecast, by its larger point (`gate_f.py` docstring: "a small optimistic selection").
- At constant-velocity quality the same ranking loses to agg32 (+0.319 vs +0.740 `[M·T1]`) and breaks TTC.
- The head's quality will sit between a0 and d0, so the choice must come from the head's own HC40 evidence.

## 8. Gate F2: the card's validity condition (CPU, no head; decided before any GPU is used)
**The rule is the one committed in `ART/ttcveto/mft/make_mft.py`'s docstring and implemented in `ART/ttcveto/mft/gate_f2.py`, both written by the MM before any F2 dump part existed.** This card restates it and does not change it:
- `ttc_dump_mft.py` re-runs navtest with four variants: `c` and `d0` (real map; controls against the table and the landed dump's d0), and `d0m` / `a0m` (MF-T on the d0 / a0 agent sets).
- **The deciding cells are `nc_ttc|{agg32, pdac*p_ep}|d0m`, with gate F's bar unchanged: CI-lo > 0 and point >= +0.8.**
- `OUTCOME 2 STANDS (map-free)` iff some ranking qualifies on d0m. The named ranking is the qualifying one with the larger point (as gate F). a0m and the real-map d0 are reported beside, not deciding.
- `VOID` unless the merge (control 6) and controls 1-5 all PASS.
- Otherwise `STOP AT THE MAP TERM`.

**What each F2 outcome means for this card:**
- **OUTCOME 2 STANDS (map-free):** the card applies, and the PI's GPU go becomes usable (§15).
- **VOID:** F2's instrument is fixed and F2 is re-run. Nothing under this card runs until F2 reads a non-VOID outcome.
- **STOP AT THE MAP TERM => outcome F2-STOP (§11):**
  - no head is trained under this card, and the map-free logic is the named blocker;
  - the next arm is the one committed in `make_mft.py`: the vision-predicted drivable area from VDAC-TRK for NON_DRIVABLE_AREA, with MULTIPLE_LANES / INTERSECTION still True. A vision-predicted multi-lane / intersection signal would need its own card.

**Disclosed scope of F2 as built** `[M]`: `d0m` uses the d0 agent set unchanged (`ttc_dump_mft.py:239`, `obsv["d0m"] = obsv["d0"]`). It applies **no head BEV range**, and it runs on navtest only. So F2 is a looser ceiling than VA-GT0, which applies the head's BEV range. The HC40 GT0 cells (VA-GT0, A0-HC40) come from B3 (§14), not from F2.

Reported from F2: switched (better / worse), dNC / dDAC / dTTC / dEP per cell, and the false-flag rise vs d0.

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
| **P2** | VA PDMS | point >= **0.2316**, the selection-lever bar = 2 x max(F, F_REFe 0.1158) (`[I]` from the VDAC-TRK card §6; D8) |
| **M** | share of picks with tr.nc == 0 or tr.ttc == 0, VA | CI-hi < 0 (the mechanism) |
| **G** | NC, DAC, TTC, EP, C of the pick, VA | none separated worse (CI-hi < 0 => fails). Strict on all five, DAC included, with **no DAC margin and no DAC term** (D2) |
| **R** | VA-r PDMS | meets P1 (CI-lo > 0), and G holds for VA-r on every sub-score other than DAC (D6, the stronger form) |
| **X** | VA-SHUF PDMS | must NOT meet P1 (else INVALID) |

**Reported, not deciding:**
- VA-GT0 and VA's capture ratio VA / VA-GT0;
- switched tokens split into recoveries (C1's pick failed NC or TTC) and false moves;
- the 45 time-shifted tokens as a subset (no exclusion);
- every separated-worse row of every arm (`pi-report-every-failing-row`);
- the goal status: 92.5548 + VA vs 94.55;
- whether VA reaches gate F's +0.80 scale (D8: reported, not deciding).

## 10. The four families (binding)
- LONGITUDINAL, LATERAL, TACTICAL and **STRATEGIC (in full; unpaused since the PI ruling of 2026-11-16, so never PAUSED)** run on VA's and VA-r's seams through the `run_fam_chain_ds.sh`-style role mapping, SMOKE=50 first.
- Each family has its own CI on the same windows, never pooled. All are required before ADOPT.
- Where a family cannot be computed, it is reported per family with the reason and the n.
- The family guard binds on VA; VA-r's families are reported (VDAC A1 item 2).

## 11. Outcomes (committed, in precedence order; each non-ADOPT outcome names its next arm, per Rule Zero)
**The next-arm rule** (from HC40, committed now; "gain" = HC40 dPDMS under R\*; ⚠ HC40 is likely in-sample for C1 (D9), so this rule reads an optimistic population):
- **PERCEPTION-LIMITED:** VA < A0-HC40. The head does not even match perfect perception with a CV forecast.
  - Next (D11): label all 524 POOL50 logs through the pickle route (about x2.2 the label tokens). That needs the 7.05 GB trainval metadata re-streamed, which is a separate PI go: the GPU go does not cover a download. Then a LoRA trunk copy (the HB analogue).
- **FORECAST-LIMITED:** A0-HC40 <= VA < 0.5 x VA-GT0.
  - Next: temporal input to the head (t0 and t0 - 0.5 s through the same frozen trunk) under its own card. Forecasting is the measured dominant term: a0 -> d0 is +1.52 of d0's +2.26 `[M·T1]`.
- **TRANSFER-LIMITED:** VA >= 0.5 x VA-GT0 on HC40, but navtest fails.
  - Next: calibration on logs outside C1's training set, if any exist (D9 found HC40 is not such a set). Otherwise the LoRA copy.

**The outcomes:**
1. **INVALID:** any gate or control in §5 fails, or X meets P1. Fix the instrument and re-run. No bar moves.
2. **F2-STOP:** gate F2 reads `STOP AT THE MAP TERM` (§8). No head is trained. Next: as in §8. (An F2 `VOID` is not an outcome of this card: F2 is fixed and re-run first.)
3. **CAL-NULL:** §6 steps 3-4 (HA-s0). Next: the next-arm rule read on HC40.
4. **ADVERSE:** VA's CI-hi < 0, or G fails on NC, TTC, EP or C (with or without DAC).
   - No tau or ranking is re-chosen on navtest.
   - Next: the next-arm rule. If R\* was R_P, also the agg32 arm under a new card, as a new read.
5. **TRADE-DAC (D2):** P1, P2 and M hold, and G fails ONLY on DAC.
   - This is the mechanism disclosed in §0 item 4. It is **reported as written as NOT ADOPT**, with every separated-worse row, for a PI ruling.
   - Next: the joint read VT ∘ VA (the VDAC-TRK drivable veto, then the agent veto, then a ranking decided on HC40 the same way), under its own dated amendment (D7, §17).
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
- **Gate F2's new navtest cells:** d0m and a0m x {agg32, pdac*p_ep}, so **+4**. They are descriptive ceilings like gate F's, and they are counted (the stricter reading). The re-run `c` and `d0` cells are identity controls against existing reads and add none.
- **Total: K + 8.**
- The non-chosen ranking adds none: it is never read on navtest for a head.

## 13. Launch gate: what is built, and what must change before the three profiles are mintable
**Built (`ART/vagt/build/`, `BUILD_REPORT.md` incl. the 2026-11-29 addendum)** `[M]`:
- profiles in `vagt_gate.py` `ARMS` (`:61`): `refe_vagt_f0` (0, 0, 0), `refe_vagt_f8` (8, 0, 0) = HA-s0, `refe_vagt_f8_s1` (8, 1, 0), `refe_vagt_f8_shuf` (8, 0, 1). Every one is `mintable: False` with `CARD = "NONE ..."` (`:66`, `:87`). `profile_name_for_argv` (`:93-103`) routes by the triple and refuses an unregistered one;
- `--vagt-label-derange` with a G-DVB `built` entry (`:73`; the check recomputes the permutation and requires 0 fixed points, `:239-248`), a G-LIVE dataset proof, and the regression arm `vagt_dvb_derange_identity`;
- the gate sweep: 13 / 13 sections rc 0, 69 passed / 0 failed; `test_agent_head.py` 14 passed; `test_vagt_checker_geo.py` 8 passed (`vagt/logs/GATE_SWEEP_STATE.txt`). It ran on a tiny random trunk with synthetic frames, so it proves the gate logic, not learnability;
- the registration diff `vagt/build/patches/launch_gate_vagt.diff` (4 hunks, runner `"vagt"`; its comment names all four profiles). It is unlanded and was not re-applied to a fresh export after the addendum.

**Trainer flags** (every argv must name every registered flag: `refusals`, "a flag whose default disables it must be named"). Status as in `vagt_train.py` `build_parser` (`:46-85`) and `vagt_gate.py` `DVB` (`:69-74`):

| flag | argparse | G-DVB | pinned value |
|---|---|---|---|
| `--vagt-ckpt` | required | data | — |
| `--vagt-ckpt-sha256` | required | built | `f09949e2...a34a4` |
| `--vagt-labels` | required | data | — |
| `--vagt-exclude-logs` | required | data | — |
| `--vagt-exclude-sha256` | required | built | `d37db6af...cc71b9` |
| `--vagt-include-logs` | required | data | — |
| `--vagt-include-sha256` | required | built | `228af37c...9caa1` |
| `--vagt-frames` | required | free | — |
| `--vagt-frame-index` | required | data | — |
| `--vagt-frame-index-sha256` | required | built | `eddf3284...d674` |
| `--vagt-calib` | default `""` | data | — |
| `--vagt-out` | required | output | — |
| `--vagt-seed` | required | built | per profile |
| `--vagt-max-updates` | required | built | 5000 |
| `--vagt-batch` | required | built | 8 |
| `--vagt-accum` | required | built | 1 |
| `--vagt-epochs` | required | built | 2 |
| `--vagt-lr` | required | built | 0.0002 |
| `--vagt-warmup` | required | built | 50 |
| `--vagt-ctx-dim` | required | built | 256 |
| `--vagt-width` | required | built | 256 |
| `--vagt-heads` | required | built | 8 |
| `--vagt-depth` | required | built | 2 |
| `--vagt-queries` | required | built | 64 |
| `--vagt-fut-steps` | required | built | 8 |
| `--vagt-fut-source` | required | built | obs |
| `--vagt-w-exist` | required | built | 1.0 |
| `--vagt-w-cls` | required | built | 1.0 |
| `--vagt-w-box` | required | built | 0.2 |
| `--vagt-w-yaw` | required | built | 1.0 |
| `--vagt-w-vel` | required | built | 0.1 |
| `--vagt-w-fut` | required | built | 0.1 |
| `--vagt-label-derange` | required | built | per profile (0 / 0 / 1) |
| `--vagt-backbone` | default `vitl16` | **free today; `built` required by D12** | vitl16 |
| `--vagt-workers` | default `0` | free | 3 |
| `--vagt-smoke-steps`, `--vagt-smoke-batch`, `--vagt-smoke-pool`, `--vagt-smoke-synth-frames`, `--vagt-build-only` | defaults (gate only) | control | forbidden in a training argv |

**What must change before minting (B1; each with tests and a regression arm):**
1. **Freeze this card.** Set `CARD` (`vagt_gate.py:66`) to its path and sha256, and set `mintable: True` for `refe_vagt_f8`, `refe_vagt_f8_s1` and `refe_vagt_f8_shuf` only. `refe_vagt_f0` stays unmintable.
2. **`--vagt-backbone` becomes `built` (D12).** Today `DVB` judges it `free` (`vagt_gate.py:73`), and the G-DVB `built` facts it compares carry no backbone (`:230-235`). Owed:
   - `built.json` records the checkpoint meta's backbone;
   - G-DVB compares the argv value with it;
   - a regression arm (argv backbone != checkpoint meta) must make the gate FAIL.
3. `--vagt-frames` stays `free`, disclosed: frame bytes are not hashed, as in VDAC-TRK (D12).
4. **G-CLOCK: N/A, accepted (D12).** The label store is pinned by per-log sha256 (`ART/agentlab/MANIFEST.json`, `ART/agentlab/hc40/MANIFEST.json`; file sha256s in §4). The profile's reason text is `vagt_gate.py:87` `clock_na`.
5. **G-LIVE on the REAL C1 trunk and real frames.** Today it was run only on a tiny random trunk with synthetic frames (`BUILD_REPORT.md` §3-4). It must show:
   - a non-zero gradient on every head parameter (f8: 55 / 55 tensors in the smoke `[M]`), with the future term computed over > 0 items (the existing refusal at `vagt_gate.py:323-324`);
   - **EXACTLY 0.0** gradient on every C1 trunk parameter;
   - a weight-0 control in which every head gradient is exactly 0.0;
   - a positive control: attached ctx gives the armed trunk a non-zero gradient (probe scope `proj` on ViT-L, `vagt_train.py:246`);
   - the existing deliberate-regression arms, which must still make the gate FAIL.

   The real smoke needs `F:/safehead_cache/...` (C1) and the frame tree, which are forbidden paths for build agents. The MM or an authorised agent runs it (`vagt/build/run_smoke.sh` template). **It measures s/step, which sizes the run (D10, §15).**
6. **G-EVAL:** the new `vagt_dump.py` builds the identical head (a state-sha256 round trip). **G-CKPT:** a round trip. **G-SUITE:** the real pinned suite on a clean tree, 0 regressions, after landing. Re-run all ~69 `launch_gate` tests, because a pin edit moves the profile fingerprints.
7. **Tokens** are minted by the gate only, never hand-written or hand-edited. Each binds the commit, the argv sha256 and the data-manifest sha256s of the data flags (`vagt_gate.py:53` `DATA_FLAGS`) as `launch_gate.py` computes them.

**Launch order (binding, MM wording owed at the freeze):**
1. Land the VAGT `launch_gate` patch only AFTER the VDAC-TRK arms have launched: a closure change voids bound records.
2. Then make the edits above, re-run the gate tests, and mint the three tokens through the gate.
3. Then train, one head per token (§15).

## 14. Build items (before any training; each with tests and a deliberate-regression check)
- **B1:** land `vagt/build/*`, the tests and the registration diff (after the VDAC-TRK launches, §13); then the §13 edits. Landing is integration and belongs to the MM.
- **B2. `vagt_dump.py`:** one C1 pass per token, emitting logits, proposals, and HA-s0 / s1 / SHUF agents (existence, class, box, velocity, future). It runs on HC40 (the §6 token list) and navtest, and CTRL-PLAN / CTRL-DET bind it.
- **B3. `vagt_check_run.py` + an MF-T mode in `vagt_checker.py`:** the NAVSIM-venv runner. It takes the tracked proposals, the agents, the mode {MF-T for every arm; `map` for the label-side `vis` definition, CTRL-GT0 and CTRL-MONO (i) only} and a tau, and emits NC / TTC bits per proposal. It is sharded and resumable, and it implements CTRL-GT0 / RL / MONO / NOMAP. The MF-T mode must match `ttc_dump_mft.py`'s `mapfree` logic (`:125`, `:173`). It also builds the navtest GT0 agents by the pickle route (D13).
- **B4. `vagt_read.py`:** sub-commands `calibrate` (§6), `guard` (§7, writes `CALIB.json`), `read` (§9, outcome logic), `confirm` (CTRL-T and families).
  - Tests: synthetic empty-agent and all-veto sets (CTRL-ID), a monotonicity violation, the tie and boundary cases of the tau rule and of (g1)-(g3), and a fabricated R_P win with a new separated-worse row (must give R_A).
- **B5. Gate F2 runner: built by the MM** (`ART/ttcveto/mft/`: `make_mft.py`, `ttc_dump_mft.py`, `merge_f2.py`, `ttc_analyse_f2.py`, `gate_f2.py`). Its result is not part of this card.

## 15. Compute and blockers
**PI go (verbatim, 2026-11-29): *"Go for the GPU run once F2 clears"*.**
- **Condition:** usable only when `gate_f2.py` reads `OUTCOME 2 STANDS (map-free)`.
- **Covers:** the GPU spend for the three head trainings HA-s0, HA-s1 and HA-SHUF on the dev-box GPU (RTX 4060), plus their HC40 and navtest dumps, queued behind ENS (priority) and VDAC-TRK (s0 / shuf / s1 and their dump), under the shared dev-box GPU lock.
- **Does not cover:** any download (incl. the 7.05 GB trainval metadata re-stream of D11) or any pod. Each needs its own go.

**Shape (D10):** three separate head trainings, one head per token. No merged s0 + SHUF trunk pass: that would change the gate's one-head-per-token assumption. **The first real B1 smoke (§13 item 5) measures s/step, and the run is sized from that, not from either estimate below.**

Estimates `[E]` (they disagree by about 5x):
- three heads at 5,000 updates each: about 15-20 h, scaled from the VDAC-TRK card §10 (a 10k head is about 10-13 h on this box);
- the VDAC chain handoff estimates 1-3 h per 10k head (`ART/vdactrk/chain/HANDOFF_CHAIN.md`);
- plus the navtest dump (about 4.3 h) and the HC40 dump (about 1-1.5 h), both scaled from VDAC-TRK.
- **CPU:** the HC40 sweep (2 heads x 10 tau + 6 arms): about 4 h on 3 shards; navtest (4 arms): about 2-3 h. (F2: about 3-4 h on 3 shards, ttcveto measured about 3.2 s/token for 7 variants, `ART/ttcveto/HANDOFF.md` `[I]`.)

**Blockers, each with what unblocks it:**
- gate F2 → its run and `gate_f2.py` (MM);
- POOL50 frames → the stream finishes about 00:00Z 11-30 (`[I]`, `DESIGN_DRAFT_VAGT.md`);
- B6: G-FWD and the HC40 C1 forward, PENDING on the commit gate (`B6/HANDOFF.md`) `[I]`;
- the VDAC-TRK arms' launch → then the VAGT patch lands (§13 launch order);
- builds B1-B4 (§13, §14);
- the real-C1 G-LIVE → the MM or an authorised agent.

## 16. Registration (MM, at freeze)
`Project Steering/GOALS_AND_CLAIMS.md` row H-VAGT-TRK-1 (CARD FROZEN), citing gate F (outcome 2), gate F2 (the validity condition, §8), D-TTC-CEILING-1, this card's sha256 and the HC40 token list's sha256 (`c952d509...7d50`), in the same commit.

## 17. Decisions folded in
The MM's decisions of 2026-11-29 (`ART/vagt/card/MM_DECISIONS.md`, D1-D13 and "Card wording owed at the freeze") are binding on this card. Where the draft disagreed, the decision won. The line-by-line changes are in `ART/vagt/card/FINAL_DIFF_NOTES.md`.

| item | decision, as folded in | where |
|---|---|---|
| D1 | MF-T is the checker; every map-derived NC / TTC term is True at inference; F2 decides on the MF-T cells | header, §2, §5 CTRL-NOMAP, §8 |
| D2 | G strict on NC, DAC, TTC, EP, C; outcome TRADE-DAC (not ADOPT, every separated-worse row to the PI, next arm VT ∘ VA); no DAC margin, no DAC term | §9 G, §11 outcome 5 |
| D3 | HA-SHUF = 5,000 updates, the s0 recipe, `--vagt-label-derange 1` | §3, §4 |
| D4 | HC40 token list by the §6 join after `DONE_all`; list and sha256 in the card | §0 item 11, §6 |
| D5 | target `e_miss_vis <= 0.25`; cap `0.20 + e_fa_floor`; grid 0.05-0.90 (10 points); one tau for all classes | §6 |
| D6 | R = VA-r meets P1 and G (except DAC) | §9 R |
| D7 | the joint VT ∘ VA read is not in this card; a dated amendment after VDAC-TRK's verdict and VA's outcome | §11 outcome 5 |
| D8 | P2 = 0.2316 (INHERITED from VDAC-TRK §6); gate F's +0.80 reported, not deciding | §9 |
| D9 | HC40 likely in-sample for C1 (ship 95.917 vs 92.555); tau, the guard and the next-arm rule are calibrated in-sample (optimistic) | §0 item 10, §6, §7, §11, §18 |
| D10 | three separate head trainings, no merged pass; the first real smoke measures s/step and sizes the run | §3, §13 item 5, §15 |
| D11 | train on the 239 DB-labelled logs; the pickle-route labels for all 524 POOL50 logs are the PERCEPTION-LIMITED next arm, behind a separate PI go | §4, §11, §15 |
| D12 | `--vagt-backbone` judged `built`; `--vagt-frames` `free`; G-CLOCK N/A (label stores pinned by per-log sha256) | §4, §13 items 2-4 |
| D13 | navtest GT agents by the pickle route on the scorer's frame sequence (C-OBS-v2); not the DB route | §3 VA-GT0, §5 CTRL-GT0, §14 B3 |
| owed wording | `--vagt-label-derange` REQUIRED, 0 = off, k >= 1 = seed (HA-SHUF 1); profiles `refe_vagt_f8` / `_f8_s1` / `_f8_shuf`; launch order (patch after VDAC-TRK launches, then gate-minted tokens) | §3, §13 |

## 18. Disclosed limitations
1. **In-sample HC40 (D9).** HC40 is navtrain and C1 trained on navtrain. C1's HC40 ship PDMS is 95.917 against 92.555 on navtest, and its best-of-64 is 99.599 against 99.353 `[I·T1]`. Tau, the ranking guard and the next-arm rule are therefore calibrated on an easier, likely in-sample population, and are optimistic. The same disclosure applies to VDAC-TRK's m*.
2. **Few failing picks on HC40.** About 9 NC-, 15 DAC- and 89 TTC-failing C1 picks `[I·T1]`. The miss target uses all proposals' camera-visible failures to get more positives, but the ranking guard's HC40 gain rests on about 89 TTC-failing picks and is noisy. VDAC-TRK's m* rests on 15 DAC-failing picks.
3. **Labels on 239 of 524 POOL50 logs (D11).** The head trains on 22,582 tokens `[M]` from the logs that have a local nuPlan DB. The pickle route could reach all 524 (about x2.2), behind a separate PI go for the 7.05 GB re-stream.
4. **A single navtest read.** One ranking reaches navtest, read once, with no re-tuning (§7, §9). A wrong guard decision on HC40 cannot be corrected on navtest under this card.
5. **The map-free checker costs recall nothing but adds false alarms.** Its price on the oracle is gate F2's d0m vs d0; F2 applies no head BEV range (§8), so its ceiling is looser than VA-GT0's.
6. **The irreducible floor:** about 8 % of C1's TTC failures are invisible to any t0 camera (§0 item 3) `[M·T1]`.
7. **DAC and comfort.** The checker has no DAC term, and even the oracle moves DAC the wrong way (§0 item 4). Comfort is UNMEASURED for the nc_ttc cells (§0 item 5).
8. **Unhashed frame bytes** (`--vagt-frames` free), as in VDAC-TRK. The derangement spans the whole pool, so HA-SHUF tokens may carry labels from another log's scene (intended; `BUILD_REPORT.md` addendum).
9. **No real-C1 / real-frame run exists yet.** Every gate result so far is from a tiny random trunk with synthetic frames (§13).
