# PREREG_XTAC — X-TACK / X-TACO on A1 EMA-12,478 (SEALED)

**STATUS: SEALED by the MM (4a3d05), 2026-12-10, before any X-TAC roll has run, with Amendment 1 and the MM answers below (the outcome rows of sec. 7 are unchanged from the draft). Drafted by the WP1 agent before any number existed. The MM seals it (writes `PREREG_XTAC.sha256.txt`); the pod chain refuses to start without the sealed sha and without `GO_XTAC.txt`, which the MM writes only after the PI's read go (SPEC_REFCV10_S3 sec. 8 Q5).**
Source of every rule below: `SPEC_REFCV10_S3.md` sec. 3 (rows quoted, nothing re-derived); code claims are file:line in the kit.

## 1. Question
*Does A1's tactical layer carry information the planner uses (X-TACK), and would a CORRECT tactical decision help (X-TACO)?* Answer decides: (a) whether L8-A / L8-B are mandatory (SPEC 3.6), (b) Q9: whether R10-H runs A1's F1-F5 feeds at `const`.

## 2. Setting (all fixed before data)
| item | value |
|---|---|
| checkpoint | A1 EMA-12,478 (md5 `0dcb5056cde01233cb43185d52cb0118`, the pod_fanhead pin); SPEC Q4 |
| tokens | the registered navtrain selection sample, 2,089 tokens / 30 logs, held out from A1's training (`stack/tanitad/configs/refcv8_nt/nt_heldout.json` `selection_sample_tokens`) |
| inference seeds | 0 and 1 (`R8_LEGAL`, `R8_LEGAL_s1`) |
| backend | B_POD (shared A5000), CUDA roll + CPU harness scorer; NAVSIM v1.1 PDMS, non-reactive open loop |
| path | the UNEDITED `run_bridge8` (`run_bridge8.py:176` load, `:237` scene_seed, `:239` run_model8), wrapped by `code/tac_probe.py` (same pattern as `gate_knockout.py`, `fan_dump.py`) |
| tier stamps | OWN, K-CUT, K-SHUF: T1-family. O-SHARP, O-HYP, O-GOAL2, O-ALL: **T0 oracle diagnostics (human-future conditioned): a ceiling, never a driving result** |

## 3. Arms (SPEC 3.2; `tac_probe.py` header and `ARMS`)
OWN (no edit; dumps the fed feeds), SELF (`set_r8_force(cons=NaN x4, min_alloc=alloc_min_each)`, ~10 % of tokens = every 10th log), K-CUT (F1-F5 := hier-const table = R10-F's step-0 feed), K-SHUF (every dumped feed := the donor token's from OWN at the same seed; pi = fixed derangement, seed 0, `log(pi(i)) != log(i)`), O-SHARP (force OWN's argmax class), O-HYP (force GT class; untagged tokens not forced, counted), O-GOAL2 (`g_tac[:, slot2s, :2] := GT 2 s pose`), O-ALL (O-HYP + O-GOAL2). Plus `K-CUT_D1` (K-CUT with every tactical-head parameter x2, on the SELF subset): control C4-D1.
Feeds (`tac_probe.FEED_NAMES`): scene hook `lat_prior lon_prior behaviour_term` (`refc_v3.py:2064-2068`), `r8.logp_lat3 logp_lon6 cons_lat8 cons_lon8` (`:2037-2041`), v3 hook `target_latent` (`:1866`) and `bank_speed_pred` (`:1894`, recorded, not a K-CUT feed), `cache["g_tac"]` (read at the 2 s slot, `:2678`).

## 4. Ground truth (`code/build_xtac_gt.py`)
* GT 2 s goal = `human_future_poses[3, :2]` (0.5 s spacing), fully available. **ASSUMPTION (INHERITED, not re-measured here):** A1's `g_tac` xy at the 2 s slot lives in the NavSim ego frame (x forward, y left), the frame E8 was trained in.
* GT class = the bridge TACTICAL family's tagger (`four_families.maneuver_kinematics` + `refc_tactical.factor_from_kinematics`, as `refav1_arm._components`) on the **4 s** human future, mapped kin3 -> LAT3 (1:1) and LON6 (BRAKE_STOP -> BRAKE_TO, STEADY -> CRUISE, ACCELERATE -> ACCELERATE). **Declared definition shift stamped `O-HYP4`** (A1 trained on 6 s `tag_paths` tags; FOLLOW / CREEP / HOLD are never forced). **Amendment 1 (MM, pre-data):** kin3 has no HOLD, so a STEADY tag on a STANDING ego (4 s human path from the origin < `STILL_M` = 1.0 m) leaves LON UNFORCED (lat still forced); counted as `n_lon_unforced_still` in `GT_RECORD.json` (`build_xtac_gt.py` `STILL_M`, `path_len`; test `test_a_standing_ego_tagged_steady_keeps_lat_but_its_lon_is_not_forced` with its RED arm).
* 6 s GT / constraints: **not available** (`human_future_poses` has 8 rows). O-ALL = class + goal only; `O-CONS` is not run. Stated in `GT_RECORD.json` (`six_s_available: false`).

## 5. Controls and their KNOWN values (a failed control is reported, never dropped)
| id | control | known value / rule | where checked |
|---|---|---|---|
| C1 | OWN reproduces A1's banked sample rows (same backend, device class) | per-token PDMS max abs diff <= 1e-5, else the run is stamped **NOT-ANCHORED** (not a stop) | `xtac_read.py` (`--harness-s0/-s1`) |
| C2 | SELF == OWN bit-exactly (seam poses) on SELF's tokens | 0 unequal; else every constraint-bearing arm (SELF, O-SHARP, O-HYP, O-ALL) is **VOID** | `artifact_controls`, pod smoke `x3_identity_check --tol 0` + its mutation arm (must exit 3) |
| C3 | the force is consumed after every forward | `model._r8_force is None`, per token, in-roll abort otherwise | `Probe.after_model` |
| C4 | readbacks: post-force argmax == GT on 100 % of forced tokens; `g_tac[:, slot2s, :2] == GT` exactly (O-GOAL2 / O-ALL); K-CUT: every replaced tensor differs from OWN on >= 1 token; K-SHUF fed == donor row bit for bit; **D-1 under K-CUT: plan bit-identical** | exact | in-roll + `artifact_controls` |
| C5 | K-SHUF derangement valid | no fixed point, no same-log pair | `build_xtac_gt.py`, `tac_probe.GT` (re-checked at every load) |
| C6 | decision functions fed OWN as every arm read Delta = 0 | **NO-HEADROOM and DECORATIVE** (also through the real estimator) | `c6_control`, `analyse` |
| C7 | scorer count guards PASS (`counts.json`), self-pair 0.0 CI [0, 0] | PASS / exact | `x2_read.read_arm`, `analyse` |
Each control has a deliberate-regression arm in `tests/` that must go RED (pairing, unreachable edit, unconsumed force, tampered seam, un-replaced K-CUT tensor, fixed point, mutated decision functions, skipped K-CUT feed under D-1).

## 6. Estimator
Paired log-cluster bootstrap, **B 2000, seed 0, cluster = `log_name` (30 logs)**, sensitivity `nuplan_drive` reported beside; `navsim_bars8.pair_record` -> `navsim_ci.paired_log_cluster_bootstrap`; every arm paired to OWN at the same inference seed on identical tokens. **It answers "another draw of LOGS" only.** Inference variance = `F_inf` = max(|lo|, |hi|) of OWN s0 - OWN s1 (R8-ORACLE sec. 4). **Training variance is not answered** (one checkpoint); a lever claim would need a replicate arm (`H-ESTIM-SEED-1`).

## 7. Committed outcomes (both written before data; per inference seed; PDMS x100)
**X-TACO** on O-ALL - OWN:
| reading | rule |
|---|---|
| HEADROOM | at BOTH seeds: delta >= **1.0**, log CI-lo > 0 and CI-lo > 2 * F_inf |
| NO-HEADROOM | at EITHER seed: delta < **0.5**, or the CI includes 0 |
| WEAK | otherwise; treated as NO-HEADROOM for the L8 mandate, logged |

**X-TACK** on cost = OWN - K-SHUF:
| reading | rule |
|---|---|
| LOAD-BEARING | CI-lo > 0 at both seeds |
| DECORATIVE | CI includes 0 at EITHER seed (a **measured zero**, registered) |
| ADVERSE | CI-hi < 0 at both seeds (shuffled feeds score BETTER) |
| INCONCLUSIVE | the two seeds exclude 0 on opposite sides (reported; no Q9 consequence drawn) |
Beside, never deciding: O-HYP, O-GOAL2, O-SHARP individually (the split by path), K-CUT cost (R10-F's step-0 handicap), sub-scores NC/DAC/TTC/EP/C, drive-level intervals, A1's trained beta / gamma / `goal_gate` / `navc_gate` / `tgt_film` scalars (zero GPU, read from the checkpoint; NOT built in this kit).

## 8. What each outcome means for L8 (SPEC 3.6, implemented in `xtac_read.l8_consequence`)
NO-HEADROOM + DECORATIVE -> L8-A and L8-B mandatory before any hierarchy arm; R10-F's cut costs ~0, HIER-1 rests on L8. | HEADROOM via O-GOAL2 (not O-HYP) -> L8-A priority, TGP quality is the lever. | HEADROOM via O-HYP -> keep A1's r8 wiring; L8-B and head accuracy (L8-C, R10-LIGHT) first. | any + LOAD-BEARING -> HIER-1 has a non-zero baseline, the convergence guard (SPEC 1.6) binds. | any + ADVERSE -> L8 must REPLACE the feeds; R10-H specified with F1-F5 at `const` (Q9, MM decision).
**Both outcomes are acted on:** a DECORATIVE / NO-HEADROOM result is not a stopping point (RULE ZERO): its consequence is the L8-A/-B build that is already scheduled; a LOAD-BEARING / HEADROOM result changes the build order as above.

## 9. Four metric families on every arm
ADE, LONGITUDINAL, LATERAL (incl. curvature, masked yaw rate), TACTICAL (trajectory-labelled lat + lon agreement) via `paired_families_navsim.py` per arm vs OWN, both seeds, never pooled. **STRATEGIC: UNAVAILABLE on A1** (the bridge runs `strategic_off`), stated with n; distance-keeping UNAVAILABLE (no lead track on the bridge): work items, not passes. A missing families file stamps the verdict `INCOMPLETE_FAMILIES`.

## 10. Cost (ESTIMATED; pace INHERITED from the plan, not measured here)
0.249 s/forward -> 4,178 forwards per full arm = ~17.3 min; 7 full arms + SELF (~10 %) + `K-CUT_D1` (~10 %) + smoke (5 x 20 tokens x 2 seeds) = **~2.2 A5000 GPU-h**; scoring 29,246 plans x 1.08 cpu-s = **~8.8 CPU-h** (~1.5 h wall at 6 workers); no Thor time. Needs the PI's read go.

## 11. Not built / not proven here
Nothing ran on a pod or a real A1 checkpoint. CPU tests prove the mechanics on a tiny REAL `RefCV3Model` and a 5-token run through the real `run_bridge8` with a stand-in checkpoint (`tests/`). Not proven: that A1 emits every feed (the pod smoke raises on the first token otherwise), bit-identity of SELF vs OWN on CUDA, the scorer path.

## MM answers (2026-12-10, at sealing; binding for the run)
1. **K-CUT table:** K-CUT decides nothing (sec. 7 beside), so the full run uses the OWN full-run sample marginal (`xtac_read.py mkconst`, stamped `own_dump_sample_marginal`). It is NOT R10-F's exact step-0 feed: R10-F's train-set table is built by WP3's `build_r10_hier_const.py` (landed 4606da47) in WP10. Report the K-CUT cost with that stamp.
2. **Rule scope: confirmed.** HEADROOM is a conjunction over the two seeds, NO-HEADROOM a disjunction, WEAK otherwise (logged, treated as NO-HEADROOM for the L8 mandate).
3. **O-HYP4 = the kin3 tagger on the 4 s future, with Amendment 1** (no CRUISE forced on a standing ego). `tag_paths` is not used: FOLLOW needs a lead track the bridge does not carry.
4. **6 s GT: not probed, O-CONS not run.** O-ALL is a class + goal ceiling, so it is a LOWER bound on the full oracle's headroom: a NO-HEADROOM here does not rule out headroom from the constraints. Stated as a limit of the read.
5. **D-1 list:** keep `D1_PREFIXES`; the MM diffs it against WP7's D-1 list when WP7 lands, and any difference is fixed as a pre-data amendment. **DONE as Amendment 3 (MM, 2026-12-11, pre-data; "Amendment 2" stays reserved for the C2 fallback of answer 7):** `D1_PREFIXES` is now WP7's list validated on the real `RefCV3Model` (`test_r10_l8_wiring.py` `TAC_PREFIXES`, pinned by `test_d1_prefixes_equal_wp7s_real_model_list`); the draft's extras `gp_head`, `gp_cond`, `nav_arg_proj`, `ego_inj`, `ego_to_tac`, `ego_to_str`, `max_speed_cond` are dropped because they condition the planner directly, so scaling them would move the plan for a reason other than the tactical feeds (a spurious C4-D1 failure); `core.strategic.` and `r10_tgp.` are added (inert on A1: the strategic layer is off on the bridge and A1 has no TGP; `prefixes_unmatched` records it). D-1 on the SELF subset is accepted.
6. **`bank_speed_pred`:** the pod smoke records A1's `anchor_withheld_bank`; if it is `pred`, `bank_speed_pred` joins K-CUT by a pre-data amendment before the full run.
7. **C2 on CUDA (pre-committed fallback):** the chain stops if the smoke's SELF differs from OWN at tol 0. The MM then rolls OWN twice on the smoke tokens. If OWN differs from OWN at tol 0 too (kernel nondeterminism), C2 and the D-1 check use tol **1e-4 m** (the EQ-A1XC reproduction tolerance MEASURED on this pod and bridge, 2026-12-10), logged as Amendment 2 before the full run. If OWN equals OWN bit for bit, SELF's difference is a real seam defect and the constraint arms are VOID, as written.
8. **`--donor` as a directory:** accepted.
9. **Families tool on the pod:** accepted, shipped beside the kit with the chain's rewrite of its `D` line (as `pod_fanhead` does).
10. **A1 md5:** accepted as INHERITED; the chain refuses on a mismatch, so a wrong pin cannot run.
Not changed by any answer: the sec. 7 outcome rows, thresholds and the estimator. The run still needs the PI's read go (`GO_XTAC.txt`).

## MM questions (as asked by WP1)
1. **K-CUT table.** WP3's builder (`build_r10_hier_const.py`) is unlanded; this kit reads its own schema `xtac-hier-const-v1` (`tac_probe.load_const_table`) and can build a FALLBACK from OWN's dump (`xtac_read.py mkconst`): SAMPLE marginals (in-sample, stamped `own_dump_sample_marginal`), not train-set marginals. Which table seals the prereg? Align schemas when WP3 lands.
2. **Rule scope.** SPEC 3.5 says "both inference seeds". I applied HEADROOM as a conjunction over seeds (delta >= 1.0 AND lo > 0 AND lo > 2 F_inf at each), NO-HEADROOM as a disjunction (either seed). Confirm.
3. **LON mapping.** kin3 -> LON6 loses HOLD / CREEP / FOLLOW. Alternative: A1's own `tag_paths` on the 4 s path (needs a 4 s horizon `slot_t_s`). Which is O-HYP4?
4. **6 s GT.** Unavailable from the exported inputs; O-ALL has no constraints, O-CONS (+0.3 GPU-h) is not run. Probe the pod's OpenScene logs for >= 12 future frames first?
5. **D-1 list.** `D1_PREFIXES` (tac_probe.py) is my reading of "every tactical-head parameter"; align it with WP7's D-1. On the pod the D-1 arm runs on the SELF subset (~10 %), not all tokens.
6. **`bank_speed_pred`** is dumped and replaced in K-SHUF but not in K-CUT (not in F1-F5; inert while `anchor_withheld_bank != "pred"` or the row is not withheld, `refc.py:2231-2240`). Confirm A1's mode at the pod smoke.
7. **SELF bit-identity on CUDA** may fail from kernel nondeterminism, not from the seam. If it does, C2 voids the constraint arms: do you want an OWN-vs-OWN replicate on SELF's tokens as the reference for the achievable floor?
8. **`--donor`** is a directory (both seeds), not one file, because one invocation rolls both inference seeds.
9. **Families tool.** `paired_families_navsim.py` hard-codes `D = "D:/Projects/TanitAD"` and must be shipped to the pod beside the kit (the chain rewrites that line, as pod_fanhead does).
10. **A1 EMA-12,478 md5** is taken from `pod_fanhead.sh` (INHERITED); the chain refuses on mismatch.
