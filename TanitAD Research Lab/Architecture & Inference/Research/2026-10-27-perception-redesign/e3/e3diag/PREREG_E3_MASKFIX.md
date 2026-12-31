# PRE-REGISTRATION (SEALED 2026-12-05T01:53Z by the Master Mind): E3 MASKFIX — MAP-5's adapter fix, the planner-reach mutation, and the W1 attribution

**SEALED: §F (the MM's seal amendments) binds where it differs from §0-§E. Originally a DRAFT for the Master Mind to seal.** Written 2026-12-05 by the e3diag agent AFTER the E3 final read (its verdict numbers are
known) and BEFORE any number of the three experiments below exists (the CPU runs were waiting on the dev-box memory gate when
this was written; `run/*/gate.log`). Proposed register row: `H-R9-E3-MAP5-1`. Diagnosis: `DIAGNOSIS.md`.

⛔ Nothing here changes the E3 verdict. MAP-5, W1 and every other failed bar stay **FAILED as written**. Every read below is a
diagnostic or a lever read, BESIDE the verdict. HOLD has been opened by E3; these reads choose no configuration on HOLD.

## 0. Hypotheses (from source, `DIAGNOSIS.md` §1-2)

* **H-MAP5-ADAPTER.** MAP-5's 49,428,782 / 1,097,989 count is produced by the scorer adapter
  `stack/tanitad/eval/map_planes.py:96-106`, which writes raw `sigmoid(sdw)` / `sigmoid(edge_h)` and the derived `code` on unobs
  cells, where the head is trained toward p = 0.5 (`map_banded.py:466-469`) and, under T1v, supervised from GT it cannot see.
* **H-REACH-NO.** No planner output depends on the head's logits on emitted-unobs cells (`plan_wires_r9.py:55`, `:87-93`;
  R9-PF reads no map, `refc_v3.py:2146-2150`).
* **H-W1-STAGE.** Most of W1's false-deceleration gap (refcv9 − refcv8+H2cn, FD +0.1233 s0 / +0.1276 s1, raw rows of
  `w12_s<S>.json`) is the progress stage refcv9 lacks, not refcv9's raw planner.

## A. Mutation from the caller (0 GPU; CPU forward) — tests H-REACH-NO

* **Weights.** E3 EMA-73,280 `model_ema.pt` (md5 `a7069084d9b7375dd57a08e90f764ce5`, `dump_R9/dump.json`), built by the read
  tree's own loader (`stack/tanitad/eval/refcv7_loader.py`, as `r9_e1_dump.py` builds it), `eval()`, CPU, float32.
* **Windows.** 8 HOLD windows: the first window (lowest `ws`) of the first 8 HOLD episodes in `DEV_HOLD_SPLIT.json` order.
  Fixed before any run; never re-drawn.
* **Arms** (a forward hook on the 10 cm branch's output edits `out["map_banded"]["logits"]` only):
  * BASE, run twice (determinism control);
  * UNOBS-PERT: on cells where the EMITTED `unobs` is True, `sdw`, `edge_h`, `drv_sdf` logits +40 and `drv` −40;
  * OBS-PERT (control): the same edit on observed cells;
  * REGRESSION: UNOBS-PERT with `plan_wires_r9._evidence_mask` returning `inside` and `channels_1m` with `obs = 1`
    (the masks removed).
* **Recorded per window:** the E9 selected index, the emitted plan `traj`, `traj_preretime`, R9-PF's `r9_s_target`,
  `r8_drv_feat`, `map_chan_1m`. Inference seed 0 for every arm.
* **Committed outcomes:**
  * **A-PASS:** BASE == BASE bit for bit; UNOBS-PERT == BASE bit for bit on every recorded output in 8 / 8 windows; OBS-PERT
    changes `map_chan_1m` and `r8_drv_feat` in ≥ 1 window; REGRESSION differs from BASE in ≥ 1 window.
    ⇒ H-REACH-NO holds from the caller. MAP-5 has no inference-time path to any planner bar. The W1 / LONGITUDINAL lever is NOT
    a map mask; proceed with C and H2cn9 (`H-R9-W5-LEVER-1`).
  * **A-FAIL:** any UNOBS-PERT output differs from BASE. ⇒ A leak exists. Bisect on the recorded outputs (critic feature /
    `map_chan_1m` / other) and name the hop with `file:line`. Next lever: mask at that hop, then re-roll E3's T1 S2 / S6 dumps
    on eval139 at inference seeds 0 and 1 (GPU, ESTIMATED 2-3 Thor-h from D1's ~82 min per arm on 139 clips; **PI go**), and
    re-read W1 / FAM-1 beside the verdict.
  * **A-VOID:** BASE ≠ BASE, or OBS-PERT changes nothing, or REGRESSION changes nothing. ⇒ An instrument defect, no conclusion.
* **Cost:** ESTIMATED 20-40 CPU-min plus ~1 agent-hour to write the hook script (not built). Needs ≥ 10 GB free commit on the
  dev box and the 8 windows' frames locally (UNVERIFIED that the eval kit is on the dev box; else Thor CPU after its gate suite).
* Already run, weaker form (synthetic tensors, real functions): `scripts/wire_mask_mutation.py` → `evidence/WIRE_MASK_MUTATION.json`.

## B. The adapter fix and a beside re-read (0 GPU; CPU) — tests H-MAP5-ADAPTER

1. Land `PATCH_map_planes_unobs_mask.diff` with three tests in `tests/test_map_planes.py`: (i) unobs-cell perturbation leaves
   `psw` / `pedge` / `code` bit-identical; (ii) control: the same on observed cells changes them; (iii) deliberate regression:
   the unpatched function fails (i). `pytest -q` green.
2. Write a MASKED copy of the 2,357 E3 HOLD rasters (`dump_R9/rast`): `psw`, `pedge`, `code` := 0 where `unobs != 0`; `pdrv`,
   `gt`, `unobs` byte-identical. (Equal to the patched adapter's output: on unobs the patch zeroes `psw` / `pedge` and sets
   `code` to 0.)
3. Re-run `stack/scripts/r9_e1_eval.py` with the E3 read's own arguments on the masked copy.
4. Run `stack/ops/r9e3_read/s6c_hold.py --subset hold` at seeds 0 and 1 with `--rast <masked>` and again with
   `--rast dump_R9/rast`, on the E3 MAPSEL traces (`ms/E3_R9_mapsel/trace_s<S>.npz`), so MAPSEL's OWN-T1 / OWN-CAL-T1 arms read
   refcv9's own map for the first time (the E3 roll skipped own planes, `mapsel_roll_r9_e2.py:15-22`).
* **Committed outcomes:**
  * **B1 (expected):** masked `nearfield.unobs_flags` == {sidewalk 0, edge 0}; `nf_prec_lv_0_5` bit-equal to E3's 0.6693182397633981
    (no lift-valid cell is touched); MAP-4's drv IoU bit-equal (pdrv untouched). ⇒ H-MAP5-ADAPTER CONFIRMED; the fix is
    complete for the writer; it ships for the next read (E3 stays FAILED as written).
  * **B2:** masked MAP-5 ≠ 0 ⇒ the raster's `unobs` and the flags are not on the same cells (a resampling defect in
    `map_planes._to_raster`); fix that first. Any lift-valid control not bit-equal ⇒ the mask touched observed cells: defect.
  * **Own-map selection (beside, never a bar):** report OWN-T1 off-drivable masked − unmasked at both seeds. |Δ| ≥ 0.02 ⇒
    flags on unobs cells WOULD steer an own-map sidewalk selector; record that the train-time MAP-1 lever (§5.4 row 1) must read
    unobs as no evidence (the W-MAP-1 critic already does for `drv`). |Δ| < 0.02 ⇒ no effect. And report OWN-T1 (masked) vs
    BASE and vs GT-T1 (0.0184): the share of the oracle's −0.131 that refcv9's OWN map captures.
* **Cost:** MEASURED-adjacent ESTIMATE: E3's `r9_e1_eval` pass and its two S6c passes ran on the dev box in minutes each
  (`pull/read/s6c/*`); ~0.5-1 CPU-h total; ~0.5 GB disk for the masked copy (deleted after the read, rule 1).

## C. W1 attribution on the registered windows (0 GPU; CPU; banked dumps) — tests H-W1-STAGE

`scripts/e3diag_map5_w1.py` part 2: refcv9 (E3 `os`, S6) vs refcv8 RAW (battery `os`) vs refcv8 + H2cn (DEPLOY8 npz), all on
refcv9's GT (as `r9_e3_w12.py --b-gt-from-a`), the S6 ceiling-compliant population, seeds 0 and 1, paired episode-cluster
bootstrap B 2000 seed 0. **Control first:** refcv9 − refcv8+H2cn must reproduce `w12_s<S>.json` (delta, lo at 4 dp, n_windows).

* **Committed outcomes (both seeds must agree; else "seed-dependent", reported as such):**
  * **C1:** |FD(refcv8 RAW) − FD(refcv8+H2cn)| ≥ 0.5 × FD(refcv9 − refcv8+H2cn) and FD(refcv9 − refcv8 RAW) is NOT separated
    worse ⇒ H-W1-STAGE CONFIRMED: H2cn9 is the W1 lever (rank 1 in `DIAGNOSIS.md` §4) and its expected W1 effect is the measured
    refcv8 stage effect.
  * **C2:** FD(refcv9 − refcv8 RAW) separated WORSE ⇒ refcv9's raw planner adds false decelerations beyond the missing stage.
    H2cn9 alone is not expected to clear W1. Next lever: the TRAINED progress residual over `ha0_ext` (the FAIL branch of
    `H-R9-W5-LEVER-1`): an architecture change, **PI decision**.
  * **C3:** neither (stage share < 0.5 and refcv9 − RAW not separated) ⇒ the W1 gap is not attributable to one of the two
    terms on these windows; report both and do not rank H2cn9 above the MAP-1 lever on W1's account.
* **Clock caveat (stated on every number):** refcv8's plans are on the UNSHIFTED pose clock and are judged on refcv9's
  corrected GT, exactly as the sealed W1 read does (`H-R9-W12-CLOCK-1`); the conservative CI is the sealed instrument's, and
  this attribution reads the raw paired CI only.
* **Correlation (part 3, evidence not proof):** on HOLD GT-cruise compliant windows joined to refcv9's rasters (join verified by
  the MAPSEL trace's `v0_in`). A residue of the H1 mechanism is declared iff ALL of: r(FD refcv9, own sidewalk flags on unobs
  cells in the 0-5 m corridor) CI excludes 0 and is positive; r(FD refcv8 RAW, same feature) CI includes 0 (the PLACEBO: refcv8
  cannot read refcv9's map); r(FD refcv9 − FD refcv8 RAW, same feature) CI excludes 0 and is positive. Otherwise: no residue.
  Estimator: Pearson r, percentile CI from `taniteval.ci.stat_cluster_bootstrap` over EPISODES, B 2000, seed 0.

## D. Four families and the evidence class of every read

* A and B are T0 (label level) or mechanical identities; C is T1 self-action OPEN LOOP on logged eval139 frames (not driving
  performance). C's beside S6 proxies cover LONGITUDINAL (along-track final, last-second speed), LATERAL (cross-track final),
  TACTICAL (lon-class correctness); STRATEGIC is n = 0 here, reason: no route label in the S6 dumps (the PI's 2026-11-16 unpause
  is reported by the families tool, not by this read).
* Every paired interval answers *another draw of EPISODES* only (`H-ESTIM-SEED-1`): one training run per arm; one inference
  seed per block.

## E. Cost summary

| experiment | GPU | CPU (ESTIMATED) | blocker |
|---|---|---|---|
| A mutation from the caller | 0 (fallback: ~5 GPU-min, PI) | 20-40 min + ~1 agent-h to build | dev-box memory ≥ 10 GB; eval frames locally (UNVERIFIED) |
| B adapter fix + beside re-read | 0 | 0.5-1 h | dev-box memory ≥ 10 GB; MM lands the patch |
| C W1 attribution + correlation | 0 | ~10 min (script built, gated launch pending) | dev-box memory ≥ 10 GB |
| A-FAIL follow-up re-roll | 2-3 Thor-h | — | **PI go** |

## F. Master Mind seal amendments (2026-12-05T01:53Z, PRE-DATA)

Checked at the seal: `e3diag_work/package/evidence/` held only `map5_counts_all_arms.tsv` (the banked-eval census behind §0, known
when this was drafted), and `run/smoke/` held only its `gate.log`. No A, B or C output existed anywhere.

* **F1. H2cn9 does not wait on C.** The PI's go `D-R9-W5-H2CN9-GO` (2026-12-02, "go for H2cn9 if W5 fails") triggered on E3's
  W5 FAIL. H2cn9 runs under its own prereg (`H-R9-W5-LEVER-1`, `w5lever/PREREG_W5_PROGRESS_STAGE_2026-11-30.md`) whatever C
  reads. C sets only the EXPECTATION for H2cn9's W1 effect and the rank of the W1 levers. C2 (refcv9's raw planner separated
  worse than refcv8 RAW) names the trained progress residual as the next lever; that is an architecture change and a PI decision.
* **F2. B's patch lands with its three tests before the next banded read.** It lands at a commit after A1X-C's launch commit
  cf8a7513 (A1X-C does not import `map_planes.py`). `pytest -q` stays green.
* **F3. MAP-5 for FUTURE reads.** The next refcv9 read's prereg states MAP-5 as two identities: the writer identity (the
  patched adapter's flags on unobs are 0 by construction) PLUS the planner mutation identity of §A (UNOBS-PERT == BASE bit for
  bit). That is a proposal for that read's own prereg. E3's MAP-5 stays FAILED as written; this file changes no E3 bar.
* **F4. Every number from A, B and C carries:** its tier (A/B = T0 or identity; C = T1 open loop on logged frames), its
  estimator (paired episode-cluster bootstrap, B 2000, seed 0), "one training run per arm, one inference seed per block", and
  its artifact path. Rule 1 deletes the masked raster copy of §B after its read.
