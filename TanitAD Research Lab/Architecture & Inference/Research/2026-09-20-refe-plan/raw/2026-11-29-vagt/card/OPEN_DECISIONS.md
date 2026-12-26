# VAGT-TRK card: open decisions for the MM (settle before freezing `PREREG_VAGT_TRK_DRAFT.md`)
Ordered by how much each one can change the outcome. Each entry has the card's default, why it is the default, and what the other choice changes.
- `ART/` = `E:/Projects/TanitAD-artifacts/`.

## D1. The HD map inside NAVSIM's NC / TTC logic (PI ruling needed; blocks the GPU go)
- **Fact (MEASURED from source):** `ART/vagt/build/vagt_checker.py` copies NAVSIM's loops, which read map-derived inputs:
  - NC `:207` and TTC `:262` use `sc._ego_areas` [MULTIPLE_LANES | NON_DRIVABLE_AREA];
  - TTC `:268` uses `sc._drivable_area_map.is_in_layer(INTERSECTION)`.
  - gate F's cells (`ttcveto/ttc_dump.py:125`, `:173`) used the same map logic. So every number behind gate F assumes the map at the at-fault step.
- **The PI's 2026-11-28 ruling:** no HD map at inference, not even as an upper bound.
- **Card default: MF-T.** Every `multi` / INTERSECTION term is True.
  - It is monotone: it adds false alarms, never misses.
  - CTRL-MONO checks that. Gate F2 (a CPU-only d0 re-run) prices it before any GPU is used.
- **Ask the PI to:**
  - (a) confirm that MF-T is the admissible form; or
  - (b) rule the map admissible in the scorer's at-fault logic only, which would be a new ruling; or
  - (c) require a vision-predicted lane / intersection signal first.
- The DAC field from VDAC-TRK cannot replace MULTIPLE_LANES. It only supplies NON_DRIVABLE.

## D2. The G guard and DAC (decide before the freeze; the card's default is strict)
- **Fact (MEASURED, `ART/ttcveto/TTC_FEASIBILITY.json`):** even the perfect oracle moves DAC the wrong way.

  | cell | dDAC |
  |---|---|
  | nc_ttc, agg32, variant c | -0.074 [-0.145, -0.016], separated worse |
  | d0, agg32 | -0.049 [-0.113, 0.000] (the CI-hi is exactly 0.0) |
  | a0, agg32 | -0.206 [-0.300, -0.121], separated worse |

  The checker has no DAC term, so a realistic head will probably trip G on DAC by mechanism.
- **Card default:** keep G strict on NC, DAC, TTC, EP and C, as in VDAC-TRK. Add the outcome **TRADE-DAC**, which is not ADOPT: it lists every separated-worse row for a PI ruling, and its next arm is the joint read VT ∘ VA.
- **Alternatives:**
  - (a) a pre-registered DAC non-inferiority margin. Choosing a margin with the oracle values in view must be disclosed.
  - (b) add a DAC term to the replacement rule now (e.g. survivors need C1 p_dac >= C1's pick's p_dac). That is a new lever and needs its own control.
- C (comfort) is UNMEASURED for the nc_ttc cells. The NC&DAC&TTC oracle with p_ep has C -0.288 [-0.429, -0.156] (`PART_B2_TTC.json`).

## D3. HA-SHUF length
- **Default:** 5,000 updates, the same recipe as s0 with only the labels deranged. It differs from s0 by one lever, so it is the strongest control.
- **Alternative:** 1,000 updates, VDAC-TRK's 0.2 ratio (2,000 / 10,000). It saves about 4-5 GPU-h (ESTIMATED). It is a weaker control, because a short run fails P1 more trivially.

## D4. The HC40 calibration token subset (MM action)
- **What:** build `HC40_VAGT_TOKENS.txt` + sha256 by the §6 join.
- **Inputs:** the frame index `F:/vdactrk_meta/frame_index_564.json` (agents were denied it), `hc40_dump.npz`, the `sh_label` output in `F:/vdactrk_trk_hc40/`, and the agent labels (the DB store for 13 logs, the pickle store for 27).
- **Expected:** about 3,482 tokens (B6 coverage, INHERITED). The 27 pickle-store logs are a superset (18,731 tokens), so select by token name.

## D5. The tau rule's constants
- **Default:**
  - target `e_miss_vis <= 0.25`, over the camera-visible failures;
  - false-alarm cap `0.20 + e_fa_floor`;
  - a 10-point grid, from 0.05 to 0.90;
  - one tau for all classes.
- **Why:**
  - 0.25 is where the i.i.d. grid still leaves agg32 more than 3/4 of its oracle while the progress ranking has fallen below it (`PART_B2_TTC.json`);
  - the 0.20 cap is VDAC-TRK's "false alarms nearly free" point (`PREREG_VDAC_TRK.md` §0).
- **Alternatives:** a per-class tau (more freedom, more selection on HC40), or a miss target on C1's pick instead of on all proposals.

## D6. The replicate bar R
- **Default:** VA-r must meet P1 (CI-lo > 0) and G (except DAC). That is stronger than VDAC-TRK's "point > 0".
- **Why:** the oracle (+2.26 to +3.34) is about 10x the P2 bar. A replicate whose CI spans 0 would be weak evidence, given the 9.5 % false "separated" rate (H-ESTIM-SEED-1).
- **Alternative:** align with VDAC-TRK, for programme consistency.

## D7. The joint DAC + agent read (VT ∘ VA)
- **Not in this card.**
- **Proposed form:** VDAC-TRK's VT mask, then the VA veto, then a ranking decided on HC40 by the §7 guard re-run with both checkers. Read once, K + 1 (+1 with a replicate).
- **When:** an amendment once VDAC-TRK has a verdict and VA has at least ADOPT-CANDIDATE, or TRADE-DAC.
- **Oracle scale** (`TTC_RESULTS_AUTO.md`): dac_nc_ttc d0 agg32 +3.824, p_ep +5.205.

## D8. The P2 bar and the gate-F scale
- **Default:** P2 = 0.2316, INHERITED from VDAC-TRK §6 (2 x max(F, F_REFe 0.1158)). Whether VA reaches +0.80 (gate F's bar) is reported, not deciding.
- **Confirm** that the selection-lever bar is the right ADOPT bar for a lever whose disclosed oracle is +2.26.

## D9. Is HC40 inside C1's training set?
- **UNVERIFIED.** HC40 consists of navtrain logs. If C1 trained on them, C1's HC40 picks are in-sample, and the failure population differs from navtest's.
- That would make tau, the ranking guard and the next-arm rule optimistic.
- **Cheap check:** C1's HC40 ship PDMS vs navtest's 92.5548 (reported in §6), and C1's training log list.
- The same caveat applies to VDAC-TRK.

## D10. Compute shape (PI go)
- **The go covers:** three head trainings, an HC40 dump and a navtest dump on the dev box, queued after ENS and VDAC-TRK.
- **Option:** train s0 and SHUF in one trunk pass, since they share a seed and a batch order and differ only in the labels. That would save about 1/3 of the trunk forward. It changes the gate's one-head-per-token assumption, so it needs a gate change and a determinism test.
- **Estimates disagree about 5x:** the VDAC card says about 10-13 h per 10k head; the VDAC chain says 1-3 h. B1's real smoke should measure s/step before the go is sized.

## D11. Label coverage
- **The head trains on 239 of the 524 POOL50 logs**, because only those have a local DB.
- **The pickle route** (C-HC40 PASS) could label all 524 (about x2.2). It needs the 7.05 GB trainval metadata re-streamed, which is a new PI go: the 11-29 go kept only the 40 HC40 pickles.
- **Default:** train on 239 now. The full label set is the PERCEPTION-LIMITED next arm.
- **Alternative:** re-label before the first training, as a pre-freeze amendment.

## D12. Launch-gate details
- `--vagt-backbone` is judged `free`. The card proposes `built`.
- `--vagt-frames` stays `free`: frame bytes are not hashed, as in VDAC-TRK.
- G-CLOCK is declared N/A. Accept or reject the reason.

## D13. Navtest GT agents for VA-GT0 and CTRL-GT0
- **Route:** build them from the navtest pickles on the scorer's frame sequence (the C-OBS-v2 route; the pickles are at `F:/Archive/.../navsim_logs/test/`, which `ttc_dump.py` already reads).
- **Not the DB route:** 136 of 138 navtest logs have a DB, and it is UNVERIFIED that the 136 used logs are those 136.
