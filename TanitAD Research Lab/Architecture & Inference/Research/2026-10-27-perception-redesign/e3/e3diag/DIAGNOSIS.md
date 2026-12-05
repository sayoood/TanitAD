# E3 DIAGNOSIS: MAP-5 root cause, planner reach, next experiment, lever ranking (2026-12-05)

Agent: e3diag (root-cause diagnosis, CPU only, read-only on git and data). Code = the E3 read commit export
`C:/Users/Admin/e3read_work/code_10f780de90ba/` (all `file:line` below are in it unless a path says otherwise). Verdict inputs =
`C:/Users/Admin/e3read_work/pull/read/` (banked at 05101748 `.../e3/e3read/result/`). Evidence class on every number.

**Headline.**
1. **MAP-5 root cause (MEASURED from source):** the scorer adapter `stack/tanitad/eval/map_planes.py:96-106` (`planes_from_banded`)
   writes the head's RAW `sigmoid(sdw)` / `sigmoid(edge_h)` and the derived `code` on every cell, carrying `unobs` only as a
   side plane (`:98`, `:106`). No line between the head and the raster masks them. On unobs cells the only loss is a weak
   (1e-3) max-entropy pull toward p = 0.5 (`map_banded.py:466-469`, PON eq. 2); otherwise the head's output there is unconstrained
   extrapolation, and at the 0.5 flag cut (`r9_e1_eval.py:374`, FIXED_LEVEL 128) a third of the blind zone reads "sidewalk"
   (MEASURED: 49,428,782 of 149,926,541 unobs cells = 33.0 %). Under T1v (`--r9-hist-supervise-geom`, in K2DC02 / E3) part of the
   emitted-unobs zone is SUPERVISED from GT (`bev_warp_flag.py:88-90`, `:364-384`) with no past features at inference, so the head
   is trained to inpaint there on purpose. Which of the two dominates is a data question (part 1 histograms, section 5).
2. **Does it reach the planner? NO, by source and by mutation (synthetic):** the three planner-side readers of `map_banded`
   are the W-MAP-1 critic (`plan_wires_r9.py:55`, unobs corner = "no evidence"; it reads `drv` / `drv_sdf` only, never `sdw` or
   `edge_h`), W-MAP-2 `channels_1m` (`plan_wires_r9.py:87-93`, observed-weighted; the ONLY model reader of `sdw`, `:91`), and
   R9-PF, which reads no map at all (`refc_v3.py:2146-2150`: z_tac, ego scalars, prior arc, lon logits). Hallucinated sidewalk on
   unobs cells therefore CANNOT be the direct cause of W1 / LONGITUDINAL / TACTICAL-lon. See section 2 for the data checks.
3. **It is NOT "built, tested, unreachable" on the planner side.** It IS on the scorer side, and the counts were "measured,
   banked, and unread": the MAP-5 producer landed 2026-11-10 (23de1063), the first non-zero count was banked 2026-11-12 (0bbdc066,
   K2M1N20: 65,362,763 flags), and **36 banked EVAL JSONs** carry non-zero counts before E3 read them. `SEAL_READINESS_2026-11-08.md:17`
   marked MAP-5 READY with "none needed".
4. **Cheapest next experiment:** 0 GPU. (A) a model-level mutation that proves (2) from the real forward, (B) the adapter fix plus
   a beside re-read of the E3 HOLD rasters, (C) the W1 attribution (refcv9 vs refcv8 RAW vs refcv8 + H2cn on the same windows).
   Pre-registration: `PREREG_E3_MASKFIX_DRAFT.md`.
5. **Lever ranking (section 4):** the LONGITUDINAL / W1 / W5 / TACTICAL-lon cluster is one cluster; its largest measured lever is
   the progress stage (H2cn9, already pre-registered as `H-R9-W5-LEVER-1`). MAP-1's measured ceiling is in selection, not map
   precision (GT-map filter −0.131 on the same fan). BOX-1 / BOX-3 are de-duplication.

---

## 1. MAP-5: the trace, hop by hop

The bar (REFCV9_DESIGN §5.2 MAP-5; §2.1 "blind zone" row): own sidewalk / edge flags on `unobs` cells = 0, a structural identity.
§2.1 assigns the duty: "`unobs` ... is emitted WITH the map; losses ignored there plus a weak max-entropy term (PON eq. 2,
weight 1e-3); every consumer (critic, planner channels, scorers) reads `unobs` as 'no evidence', never as sidewalk."

| hop | file:line | what it does with `unobs` | masks flags? |
|---|---|---|---|
| lift validity | `map_head_hires.py:1006` | `lv = valid.any(dim=1)` [B, X4, Y4] | — |
| head emission | `map_head_hires.py:1007-1009` | `{"logits": raw zs, "unobs": unobs_masks(lv, geom)}` | NO, by design (emitted WITH the map) |
| unobs per band | `map_banded.py:204-224` | near nearest-exact, mid identity, far all-four | — |
| training loss | `map_banded.py:445` `sup = seen & ~unobs`; `:466-469` max-entropy on unobs | pushes P(sdw), P(edge_h), P(drv) **toward 0.5** on unobs cells | n/a |
| T1v (E3 argv) | `bev_warp_flag.py:88-90`, `:364-384` | the LOSS's unobs = `unobs_masks(lift_valid_now OR hist_valid)`; the EMITTED unobs is unchanged (`:37`) | supervision ON emitted-unobs cells past frames saw, with **no past features at inference** (`:89`: "NO past-frame encode / lift / feature warp / fuse") |
| perception out | `refc_v3.py:2288-2289` | `pout["map_banded"] = hi["map_banded"]` (same dict) | — |
| W-MAP-1 critic | `refc_v3.py:2743-2748` → `plan_wires_r9.py:36-64` | corner evidence = `inside & ~unobs` (`:31-33`, `:55`); reads `drv`, `drv_sdf` only (`:56-57`) | **YES** |
| W-MAP-2 channels | `refc_v3.py:2280` → `refcv6_perception_branch.py:660-664` → `plan_wires_r9.py:80-95` | `val * obs` / `avg_pool(obs)` (`:87`, `:92-93`); a fully blind 1 m cell reads 0 | **YES** |
| R9-PF speed | `refc_v3.py:2135-2155` (`:2146-2150`) | reads z_tac, v0 / a0 / yaw rate / v_max, prior arc, lon logits | no map read |
| **scorer adapter** | `stack/tanitad/eval/map_planes.py:96-106` | `prob[c] = sigmoid(...)` on every cell; `un` (`:98`) is computed and returned BESIDE; `sw`, `code` (`:99-105`) ignore it | **NO ← the defect** |
| u8 | `map_planes.py:122-128` | quantises `psw`, `pedge`, `code` as given | NO |
| dump writer | `stack/scripts/r9_e1_dump.py:189-196` (call `:558-570`) | writes `unobs` as its own plane | NO (writes what the adapter gives) |
| MAP-5 counter | `stack/scripts/r9_e1_eval.py:922-950` | counts `plane >= 128 & unobs` | correct; it is the producer that is wrong |
| MAPSEL own reader | `FlyWheels/.../2026-10-25-refcv9-mapsel/code/mapsel_lib.py:104`, `:129-133` | reads `psw` / `code` / `pedge` with no unobs | NO (but refcv9's MAPSEL roll writes ZERO own planes by design, `stack/ops/r9e2_read/mapsel_roll_r9_e2.py:15-22`, so this reader is moot on refcv9) |

**Answer to "head forward, or dump writer?"** Neither. The fix belongs in the scorer adapter `map_planes.planes_from_banded`
(the ONE adapter, its only caller is `r9_e1_dump.py:565-568`):
* masking in the head forward (`map_head_hires.py:1009`) would zero the input of the max-entropy term (`map_banded.py:466-469`)
  and of T1v's widened supervision, i.e. change training; and the two planner consumers already mask correctly;
* masking only in `write_raster` would leave the adapter's `MapPlanes` wrong for any future in-process scorer.

Proposed patch (NOT applied, NOT staged): `PATCH_map_planes_unobs_mask.diff` (psw, pedge -> 0 and code -> 0 = nocls on unobs;
pdrv untouched because MAP-4 PASSED on it and a change would be post hoc).

**Is it "built, tested, unreachable"?** Partly, and the shape matters:
* the mask EXISTS (`map_head_hires.py:1009`) and REACHES both planner consumers (masked) and the raster (as a side plane);
* it never reaches the adapter's flag planes. `tests/test_map_planes.py:95-102` asserts the `unobs` plane is CARRIED, never that
  flags are ZERO under it; `tests/test_r9_e3_map_producers.py:213-214` PLANTS violations to test the COUNTER. The identity was
  tested on the reader, never on the writer: "a test that the mechanism WORKS is not evidence that it RUNS".

**Earlier arms (MEASURED, banked JSONs, `git show 05101748:...`; table `evidence/map5_counts_all_arms.tsv`, 36 files):**

| arm (read) | split | sidewalk flags on unobs | edge | unobs cells | sidewalk share |
|---|---|---|---|---|---|
| E2 K2M1N20 (first count, 2026-11-12) | DEV 2,329 | 65,362,763 | 390,119 | 148,192,117 | 44.1 % |
| E2 K2DC tail (fit thresholds) | DEV | 66,786,938 | 1,048,908 | 148,192,117 | 45.1 % |
| E2 K2DC02 (read) | DEV | 66,435,671 | 156,604 | 148,192,117 | 44.8 % |
| E2 K2DC02 s1 (read) | DEV | 38,006,190 | 44,110 | 148,192,117 | 25.6 % |
| D1 (E3 early branch, slot "K2") | DEV | 53,056,505 | 1,082,607 | 148,192,117 | 35.8 % |
| **E3 refcv9 EMA-73,280** | **HOLD 2,357** | **49,428,782** | **1,097,989** | **149,926,541** | **33.0 %** |

Every banded arm since the first E2 read would have failed MAP-5 by tens of millions; the count is a property of the adapter,
not of E3's training. (The E3 thresholds: fixed 128, `EVAL_R9.json nearfield.d3_beside.pdrv_level_source`.)

**Does it contaminate MAP-2?** NO beyond 5 m (MEASURED, `EVAL_R9.json nearfield.ci`): the lift-valid and the unmasked corridor
precisions are IDENTICAL at 5-10 m (0.7065), 10-20 m (0.6979) and 20-40 m (0.6688), so the ±3 m corridor beyond 5 m has no
unobs cells. Only 0-5 m differs (0.6623 unmasked vs 0.6693 lift-valid). MAP-2's 5-20 m FAIL (0.71 / 0.70 vs 0.90) is not this defect.

**Data decomposition of the 49.4 M flags** (histograms, band x lateral cells, precision on GT-seen unobs cells, refcv8 on the
same cells): `evidence/E3DIAG_MAP5_W1.json` part1 — see section 5 (status of the gated run).

## 2. Does it reach the planner?

**NO** for every direct read (MEASURED from source, section 1 table; `grep` for `"sdw"` / `edge_h` outside the map modules finds
only `plan_wires_r9.py:91`, the observed-weighted channel). Mutation proof on the real functions with synthetic tensors:
`scripts/wire_mask_mutation.py` (perturb sdw / edge_h / drv / drv_sdf logits by ±40 on unobs cells only → the critic feature and
`channels_1m` must be bit-identical; the same perturbation on observed cells must change them; a deliberate-regression copy of
`channels_1m` without the observed weighting must FAIL; the read-commit adapter must FAIL and the patched one PASS). Result:
section 5.

What remains possible is an INDIRECT, training-time path: the map loss (max-entropy + T1v supervision on blind cells, at
`w_map_hires` 25 and the 0.02 share target) shapes the shared trunk / BEV that the planner reads. That is the same "trunk
co-adaptation" class E2 measured for LATERAL (`e2/e2raw/PREREG_E2WISE_2026-11-17_ADDENDUM4.md`: WIRE-OFF read). It is not "the
planner reads hallucinated sidewalk", and no zero-training intervention on unobs logits can test it (they reach no consumer).

**Why the hypothesis was worth checking (mechanism, HYPOTHESIS):** a sidewalk-penalising selector that read flags in the 0-5 m
corridor (57 % unobserved: `EVAL_R9.json nearfield.lift_valid.mean_observed_frac_0_5m` 0.430) would prefer SHORTER candidates,
i.e. slower plans: exactly a false-deceleration signature. The source rules it out for the in-model selector; the correlation
check (part 3 of the gated run) tests whether the data show any residue of it, against a refcv8 PLACEBO (refcv8's planner cannot
read refcv9's map, so any refcv8 correlation is scene confounding). A correlation is evidence, not proof.

**What the planner deficit IS, from the banked rows (MEASURED, `families_s0/s1.json`, R9 − R8 RAW `os`, S2, all eval139, T1,
paired episode-cluster bootstrap B 2000, one training run per arm):** LONGITUDINAL speed MAE +0.0417 / +0.0350 m/s, along-track
MAE +0.036 / +0.030 m, along final +0.086 / +0.074 m, accel MAE +0.057 / +0.049 m/s², within-0.5 m/s −0.036 / −0.029, lead
progress shortfall +0.0076 / +0.0083; TACTICAL lon-correct −0.037 / −0.033, man5 −0.036 / −0.031; LATERAL all rows not separated
except curvature +0.00021 (s0); distance keeping headway |err| +0.044 (s1 only). W5 (`E3_VERDICT.json`): vs the ego-only floor
LONGITUDINAL +0.090 / +0.086 WORSE while LATERAL −0.233 / −0.240 and TACTICAL +0.034 / +0.033 are BETTER. ⇒ the deficit is
the SPEED profile, set by R9-PF, which reads no map.

## 3. The cheapest discriminating experiment (Rule Zero)

Pre-registered in `PREREG_E3_MASKFIX_DRAFT.md` with both outcomes:
* **A, model-level mutation (0 GPU, CPU forward, ~8 HOLD windows):** perturb the banded logits on emitted-unobs cells inside the
  real E3 forward; every planner output (selected index, emitted plan, R9-PF `r9_s_target`, critic feature) must be bit-identical;
  the observed-cell control must change something. This upgrades section 2 from "by source" to "by mutation from the caller".
* **B, the adapter fix + beside re-read (0 GPU, CPU):** apply the patch's mask to the 2,357 E3 HOLD rasters; MAP-5 must read 0;
  report MAP-2 0-5 m and the S6c own-map MAPSEL arms (OWN-T1 masked vs unmasked) beside. The E3 verdict stays FAIL as written.
* **C, W1 attribution (0 GPU, CPU, banked dumps):** FD / MD for refcv9 vs refcv8 RAW vs refcv8 + H2cn on the registered
  compliant windows, judged on refcv9's GT. This sizes the lever for W1 before H2cn9 spends a Thor roll.

## 4. Other failing bars, ranked by the lever with the largest MEASURED effect

| rank | bar(s) | measured gap (E3, `E3_VERDICT.json`) | lever (§5.4 / preregs) | measured effect of that lever | class |
|---|---|---|---|---|---|
| 1 | W1, W5, FAM-1 LONGITUDINAL, TACTICAL lon / man5 | FD +0.124 / +0.128; W5 LON +0.090 / +0.086 vs floor; ade +0.058 / +0.055 | progress stage H2cn9 (`e3/w5lever/PREREG_W5_PROGRESS_STAGE_2026-11-30.md`, `H-R9-W5-LEVER-1`) | on refcv8: FD 0.151 → 0.068 (−0.083), MD +0.057; refcv8 W5 PASS only with it (raw ade +0.0233 worse than floor) | INHERITED (register rows cited there); the E3-window version is experiment C |
| 2 | MAP-1 | S6c-HOLD 0.1496 / 0.1527 vs bar 0.098; vs refcv8 −0.0095 [−0.0277, 0.0084] not separated | selection uses the map (critic weight / candidate filter by own `drv_sdf`, §5.4 row 1) | GT-map T1 filter on the SAME fan: 0.0184, −0.131 [−0.179, −0.088] (`s6c/score_R9_s0/MAPSEL_RESULT.json`): the fan holds compliant candidates; the selector does not pick them | MEASURED (oracle ceiling, not an achievable own-map number; the own-map arm was never run on refcv9: own planes skipped) |
| 3 | BOX-1, BOX-3 | AP@2 m 0.394 vs 0.45; 2.09 boxes per object vs 1.25 | in-loss BEV-NMS (B3') / more DN groups (§5.4 BOX-3; `e3/boxlever/PREREG_BOX1_LEVER_2026-11-30.md`) | BOX-1's bar is defined as the zero-training NMS floor (§5.2), i.e. de-dup is MEASURED to reach ≥ 0.45 post hoc | INHERITED (§5.2 text); not re-measured here |
| 4 | MAP-2 5-20 m, MAP-3 lane | 0.707 / 0.698 vs 0.90; lane tIoU 0.379 vs 0.399 (+0.114 separated better than refcv8) | the next Q1-branch map lever (F1, `e3/maplever/PREREG_F1_MAP_LEVER_2026-11-30.md`) | not measured on the full model | — |
| 5 | BOX-2 20-60 m | 0.281 vs 0.32; 0.115 vs 0.15 (all separated better than refcv8) | LiDAR depth (D4), PI decision | not measured | — |
| 6 | FAM-2 compliance | off-drivable −0.0095, edge −0.019, lane +0.0013, none separated | same as MAP-1 | as MAP-1 | — |
| — | MAP-5 | 49.4 M / 1.10 M | adapter fix (this package) | identity by construction; no driving effect expected (section 2) | MEASURED (source + synthetic mutation) |

Ranking rule: Rule Zero 5, the largest MEASURED effect first. Rank 1 covers four failing bars with one lever and is the only
lever with a measured effect of the needed size on a sibling model; its E3-window size is experiment C.

## 5. Status of the gated CPU runs (MM rule: python only at ≥ 10 GB free commit)

The dev box read 4.1-6.6 GB free commit throughout this session (other sessions' gate suites; `run/smoke/gate.log`), so the
three data runs were LAUNCHED behind a memory gate and had not started when this file was written. They need nothing else:

| run | command | output | status |
|---|---|---|---|
| smoke (40 rasters) | `bash scripts/run_gated.sh C:/Users/Admin/e3diag_work/run/smoke 1800 scripts/e3diag_map5_w1.py --out .../run/smoke/smoke.json --limit 40` | `run/smoke/` | see `run/smoke/gate.log` |
| full | same, `--out package/evidence/E3DIAG_MAP5_W1.json` | `evidence/E3DIAG_MAP5_W1.json` | see `run/full/gate.log` |
| wire mutation | `python scripts/wire_mask_mutation.py evidence/WIRE_MASK_MUTATION.json` | `evidence/WIRE_MASK_MUTATION.json` | see `HANDOFF.md` |

Controls built into the full run (it must reproduce banked numbers before any of its own numbers is quotable): MAP-5 totals ==
`EVAL_R9.json` (49,428,782 / 1,097,989 / 149,926,541); corridor 0-5 m precision == 0.6623034110503746; refcv9 − refcv8+H2cn FD /
MD delta, lo and n == `w12_s<S>.json` (s0 FD +0.1233 [0.0716, 0.1768] n 1,857).
