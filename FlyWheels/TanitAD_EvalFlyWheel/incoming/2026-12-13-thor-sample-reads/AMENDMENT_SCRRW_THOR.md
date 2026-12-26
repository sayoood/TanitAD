# PREREG SCR-REWEIGHT -- AMENDMENT 1 (THOR backend, stage A). Changes ONLY the backend.

**Status: SEALED by the Master Mind on 2026-12-13 (`AMENDMENT_SCRRW_THOR.sha256.txt`), before any fan of this card exists. It opens nothing: stage A still needs the PI's go (`GO_SCRRW.txt`).** The card's own rule applies: amendments only before data, "the bars, the feature list, the model classes, the fold design and the outcome rules are not amendable after the first fan is dumped". No fan exists.
Sealed text it amends: `PREREG_SCR_REWEIGHT.md` sha256 `56f5d72f0224ed7bdf79b7cec93931544cf5f9ba8b2a67a6562014dce3349d42` (`PREREG_SCR_REWEIGHT.sha256.txt`; the runner's seal check stays on the unchanged card), git blob `fb15fb5130bbf888ed54264a113598691915387f`.
Scope: **stage A (dump + score on the navtrain sample) only.** Stage C (the navtest confirm) is NOT ported: no runner exists for it on Thor, and its comparator is a pod number (sec. 3).

## 0. Why
The shared pod ("B_POD") is gone for good (PI); same reasoning as `AMENDMENT_B_THOR.md` of the first Thor kit (cross-environment rolls are not bit-identical).

## 1. What changes, section by section (nothing else does)
| card section | sealed text | Thor text |
|---|---|---|
| sec. 2 fixed inputs | tree `tree_r10_r10scr_3ef9b2a93ecb_attr` on the pod; "pod runners refuse without" the seal | The SAME tree, **rebuilt on Thor** from git by `thor_prep.sh tp_tree` (unchanged helper) out of `trees/scrrw_3ef9b2a93ecb.tar.gz` (built by `dev/scr_attr_tree_pack.py` from the mirror at commit `3ef9b2a93ecbc6a1161a55871390ab32ad2e0f0e`, plus ONE patched file `stack/tanitad/refs/refcv10_scorer.py`, blob `426dfd7e...`, sha256 `404c3457...`). Verified two ways before any roll: every file against its git blob (2,380 files) and against the LANDED sha256 list `2026-12-10-r10scr-attr/thor/r10scr_attr_tree_sha256.tsv` (set equality + each sha256; verified on the dev box when packing: 2,380 / 2,380). Checkpoint md5 `d82a1bef...` (the card's pin; see sec. 4). |
| sec. 2 / sec. 10 `shared A5000 pod` | roll + score on the pod | Thor: CUDA roll (`roll_scr.sh`, Thor GPU lock), CPU scoring in the NAVSIM v1.1 venv (`/home/nvidia/venvs/navsim-cpu`), `fan_headroom.py` unchanged (sha256 prefix pin `b7916b4352ac44187f26`). |
| sec. 6 `K-dump (pod)` | SMOKE20 dump ON vs OFF bit-identical + `--mutate` exits 3 + in-roll I1-I5 | **Unchanged in meaning** (same-backend, ON vs OFF both on Thor). Holds. |
| sec. 6 `K2'` | `fan_headroom.py` sha256 prefix pinned = "the K2-validated path, 2.98e-08 on A1" | The pin is unchanged and holds (CPU code, same bytes). The **2.98e-08 is a pod measurement on A1's fan**; it is quoted as history, not re-measured; no stage-A bar uses it. Sec. 2 below states what is NOT re-checked. |
| runner refusal `attr_records_not_pass` | the pod's banked `r10_reach_attr.json` and `eq_a1xc/EQ_A1XC.json` read PASS | **Sec. 2.** The reach record is re-run on Thor (CPU, rebuilt tree); the EQ-A1XC record is dropped. |
| runner refusal `md5_not_in_list` | pod-side `r10_md5_r10scr.txt` | the md5 list of THIS disk, written by the runner right after it `md5sum`s the checkpoint against the pin (same refusal name; it fires if the list cannot be written/read back). |
| REFe files | `refe/` dir copied beside the kit (vendored `navsim_pdm/`) | Thor's own `/home/nvidia/r8ns/nt/r10_code/` (`navsim_pdm_targets.py`, `navsim_dac.py`), **blob-checked against the repo's** (`f778e56e...`, `1884fee7...`, both equal on Thor 2026-12-13); new refusal `refe_blob_changed`. The vendored `navsim_pdm/` is absent on Thor and not needed: the real `nuplan-devkit` in `/home/nvidia/navsim-thor/src/` carries `ml_planner/transform_utils.py` and `cache_metadata_entry.py`, so the two aliasing stubs in `navsim_pdm_targets.py` are skipped by their own `find_spec` guards. UNVERIFIED by execution: no python import was run on Thor (training). |
| go | `$NTD/GO_SCRRW.txt` | unchanged: `/home/nvidia/r8ns/nt/GO_SCRRW.txt`, the first thing the runner checks, never written by a script. |
| sec. 10 costs | 17.5 min GPU (A1's pod run), 414 s/seed scoring (pod) | Thor: sec. 5. |

Unchanged: the 7 features, M1/M2, the loss, the folds (30 log + 7 drive), every control C1-C7 (they are CPU, same-file), the outcome table (NULL_NO_HEADROOM / PASS / ADVERSE / NULL), the estimator (paired log-cluster bootstrap B 2000 seed 0), both inference seeds, the 2,089 tokens / 30 logs, `fit-eval` on the dev box. `F_inf = |G_s0 - G_s1|` is read from the Thor dumps.

## 2. Controls whose meaning changes (numeric values committed before data)
**(a) `attr_records_not_pass` -- the pod's EQ-A1XC PASS record.** It compared A1X-C's plan on the arm tree with A1X-C's plan on A1's tree on 20 NAVTEST smoke tokens (pod record, 1e-4 m bar) so that the arm could be PAIRED with A1X-C. **Stage A pairs nothing with A1X-C** (the fit and every gain are within one R10-SCR fan), and the record reads navtest tokens, which this read must never do. It is therefore not carried. What it no longer detects: that the patched arm tree moves A1X-C's own plans. That matters again only for a stage-C comparator and is a precondition of the future stage-C amendment (sec. 3), not of stage A.
**Replacement guards (same backend, all committed here):** (i) **reach re-run on Thor** (`r10_reach_attr.py` unchanged, CPU, on the rebuilt tree): verdict PASS in both `r10_reach.json` (`lever_unreachable`) and `r10_reach_attr.json` (`attr_records_not_pass`; rank key = `blended` on the BUILT model, tree = attribution tree); (ii) the card's own K-dump and in-roll I5; (iii) **C1 identity exactly on 2,089 / 2,089 per seed** and the 20-token `dump-check` before the long roll (card sec. 6, unchanged numbers); (iv) the tree verification of sec. 1.
**(b) No stage-A control needs a bit-identical match to a pod roll.** The card's controls C1-C7 compare quantities inside one dump; K-dump compares ON vs OFF on one backend; K2' is a code pin.
**(c) What stays UNVERIFIED on Thor:** whether the K2 reading (fan scoring vs the harness scorer, 2.98e-08) reproduces on Thor's CPU libraries (apt numpy 1.26.4 / pandas 2.1.4 / scipy 1.11.4 are the same versions the pod shim emulated, so a difference is not expected). The card calls K2' weaker than A1's K2 already (open question Q1, MM-accepted); this amendment does not strengthen it.

## 3. B_POD numbers the card compares against (complete list)
Stage A uses NONE as a bar. They are listed because the card quotes them:
| number | where | status on Thor |
|---|---|---|
| 84.11 / 84.08 (`blended`) and 81.89 / 81.86 (heads), navtest, R10-SCR EMA 21,837 | sec. 1 | context only. A Thor re-roll of this read would be a different read: not done here. |
| +0.006 (`veto` NULL), -4.21 (`ep_geom` ADVERSE) | sec. 1 | context only (pod reads of the SELFIX card). |
| 84.1148 / 84.0838 (the banked attribution read) | sec. 7 stage C comparator | **stage C only. Cannot hold on Thor** (cross-backend). Proposed for the future stage-C amendment, value committed now: the comparator becomes a Thor re-roll of the attribution read (same checkpoint, same tree, `blended`), read as a CONTROL against the banked 84.1148 / 84.0838 with the first Thor amendment's backend bar **0.446 PDMS points** (3 SE of a full re-draw at n = 12,146, derived on A1X-C's pod pair: `thor_backend_check.py bar_from_banked`), and every delta is Thor-minus-Thor. |
| "dump's own seams equal banked attr scores within 5e-4 per seed" | sec. 7 controls | stage C only. Same-backend replacement: the Thor dump's blended seams vs the Thor attribution re-roll's per-token scores, **within 5e-4 per seed** (the card's number, unchanged; partner changes from a pod roll to a Thor roll). It can no longer detect pod-vs-Thor drift (that is the 0.446 check). |
| `F_inf` 0.0709 (pod, A1X-C navtest) behind the +0.15 navtest bar | sec. 5 / sec. 7 | stage C only. The bar +0.15 stays as sealed (not moved after data); Thor's own `F_inf` is reported beside it. |
| 90.312 vs 89.567 (A1X-C EMA selection on the sample, registry sec. 21) | sec. 4 bias 3 | context. The backend of that read was NOT checked here (UNVERIFIED). |
| 2.98e-08 (K2, pod, A1 fan) | sec. 2, 6 | sec. 2(c). |
| ~17.5 min GPU, 414 s/seed and 1.17 cpu-s/token scoring (pod) | sec. 10 | sec. 5. |
| md5 `d82a1bef...` "MEASURED on the pod 2026-12-13" | sec. 2 | sec. 4. |
| rehearsal on A1's banked fan | sec. 12 | CPU-only, backend-free, unchanged. |

## 4. Checkpoint pin (finding)
`d82a1befde0d9ffe67092ed1aaefc850` for `nt-r10scr-s0/ckpt_ema_21837.pt` is a pod measurement of a copy of the Thor file. **No Thor-side text record carries it** (searched `/home/nvidia/r8ns/nt` outside the run dirs). The runner `md5sum`s this disk's file at launch and refuses on a mismatch; a 404 MB hash was outside the read-only limits used to prepare this kit. A1's `0dcb5056...` IS recorded on Thor (`a1x_stage_record.json`, `r10scr_stage_record.json`).

## 5. Cost on Thor
* GPU (dump + SMOKE, both seeds): **~15-25 min ESTIMATED**. Measured Thor rate for the sample, refcv8 family, same 2,089 tokens: **396.1 s per inference seed** (0.179 s per scene forward), `/home/nvidia/r8ns/navtrain_sel/ema40000/bridge/seam_R8_LEGAL.manifest.json` `seconds_this_launch` (`_s1`: 396.0 s) => ~13.2 min for both seeds, plus K0/launch overhead of the SMOKE rolls and the 172k-parameter heads' forward (the pod's identical-shape A1 dump took 17.5 min incl. smoke: card sec. 10). **No R10-SCR / dump-tap roll is banked on Thor**: the figure is an estimate from the family rate.
* CPU scoring (149 candidates x 2,089 tokens x 2 seeds): pod MEASURED 414 s wall per seed at 6 workers (`score_s0.out`); Thor has 14 cores (`nproc`), but no fan scoring has run on Thor: **~14 min ESTIMATED**.
* Dev box: unchanged (`fit-eval`, ~7 + ~25 min of one CPU).
* Wall: **~35-50 min** once the GPU is free; the runner refuses while a trainer lives and waits for the r10s3 chains.

## 6. Invalidation
Void for the read at hand: SMOKE ON/OFF not bit-identical or its `--mutate` arm not exiting 3; `dump-check` failing; I5 aborting a roll; the tree not verified; the rank key not `blended` (`ZZREFUSE_eval_rank_not_blended`); the scoring path edited; a Thor K0 failure (`cuda_controls_<md5>.json`).

## 7. Master Mind rulings at sealing (2026-12-13)
* **EQ-A1XC is dropped for stage A: accepted.** Stage A compares nothing with A1X-C, and the pod record read navtest tokens. It comes back as a precondition of any stage-C amendment.
* **The reach re-run on Thor replaces the pod records: accepted** (both verdicts must read PASS on the rebuilt, twice-verified tree).
* **Stage C stays closed.** The numbers proposed in sec. 3 for it are a proposal, not sealed here; a stage-C amendment is written only after a stage-A PASS.
