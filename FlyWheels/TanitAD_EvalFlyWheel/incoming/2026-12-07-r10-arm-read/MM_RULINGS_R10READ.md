# MM rulings D1-D7 for the R10 arm read kit (Master Mind, 2026-12-07 ~21:50Z)

**When:** after A1X-C's navtrain-sample EMA selection (`SELECTION_A1XC.json`, 21:37:55Z, chosen 21,837) and BEFORE any navtest number of A1X-C or of any R10 arm exists. No R10 arm has a read; R10-BEV is stopped (PI 2026-12-07), R10-SCR is in its Thor gate.

## D1 + D2: every R10 arm is read at A1X-C's read step, 21,837 (EMA), and F_inf comes from that read
* **Conflict in the sealed texts:** `PREREG_R10SCR.md` S1 (12-04) says *"Read A1X-C's final checkpoint"*. A1X-C's own read protocol (Amendment 2, A2:37-38 selection, A2:44 *no second read*) fixes its ONE navtest read at the EMA snapshot its sample selection chose. The selection chose **21,837** (`chosen_mean` 90.312 vs incumbent 89.567; plateau holds; controls INCUMBENT_reads_89.5667, identical_tokens, scorer_count_guards all PASS). A navtest read of A1X-C at 24,956 would be a second read and is refused.
* **Ruling:** "A1X-C's final checkpoint" is read as **A1X-C's read checkpoint, the step its sealed selection chose (21,837)**. F_inf = |mean PDMS(s0) − mean PDMS(s1)| of that one read. Every R10 arm (R10-BEV, R10-SCR, R10-WPS) is read at the **matched step 21,837** (`ckpt_ema_21837.pt`), paired against A1X-C's two seeds at the same step.
* **Why it is not a goalpost move:** decided before any arm or control navtest data. The arm is NOT given a selection of its own while the control got best-of-4 on the sample, so any bias runs AGAINST the lever (conservative for a LEVER-PASS claim).
* **Kit consequence:** the reader's control `F_inf_basis_is_the_final_checkpoint` (ctrl_step == 24,956) is replaced by a control that the F_inf basis step equals `chosen_step` in `SELECTION_A1XC.json`, and that arm step == ctrl step == that step. The run-finished check (`summary.json` `final_step` 24,956, `done` true) is unchanged: the arm must finish its full schedule before any read.
* Only `R10<ARM>M` + `R10<ARM>E21837` are copied Thor -> pod.

## D3: "separated worse"
Metric guard (NC, DAC, TTC, EP): trips if separated worse on **any** seed. CAP guard per slice: trips only if separated worse on **both** seeds (slices are small). Separated = the paired log-cluster bootstrap CI excludes 0 at **both** cluster levels (log_name AND nuplan_drive). **Every** separated-worse row, tripping or not, goes to the PI (S1; standing rule "report every failing row").

## D4: CAP guard decides on slice PDMS; sub-scores are reported beside, never decide.

## D5: the knockout (X3) read needs its own PI go. The arm read go file `AMENDMENT_ACK_R10READ_<ARM>.txt` is written by the MM only with the PI's own go words for that read (REFCV10_PLAN R1); no script writes it.

## D6 (MM, 2026-12-07 ~22:15Z, before any R10-SCR row exists): FAIL-BUILD clause 1 is read on the run's own G-LIVE reading, as both cards say
* Sealed text, identical in `PREREG_R10BEV.md` :46 and `PREREG_R10SCR.md` :35: "the run's own **G-LIVE reading** shows `<labelled key>` < the batch on any logged row".
* "The run's own G-LIVE reading" is the G-LIVE check of the launch gate that minted this run's PASS token: `<OUT_ROOT>/gate_<commit12>_<arm>/evidence/G-LIVE.json` and the smoke rows it cites, `<OUT_ROOT>/gate_<commit12>_<arm>/smoke/<ts>/metrics.jsonl` (R10-BEV: `gate_1eaeb36aa73c_nt-r10bev-s0`, smoke `20261207T010556`, 3 rows, `r10_bev_n_labelled` 16 == `r10_bev_n_windows` 16).
* The first build applied the clause to EVERY training row after the resume. That is stricter than the card and wrong for R10-SCR: its online labeller can return no parts for a token, and over 12,478 steps any non-zero rate would make a healthy run FAIL-BUILD. The card's training-time protection is the labeller's own failure guard (clause 3), which stops the run.
* Over the training rows the reader REPORTS, beside and never deciding: total labelled / total batch, the number of rows with a shortfall, and the `n_failed` / `n_no_parts` totals.

## Answers to the build agent's questions (HANDOFF "MM questions")
1. **batch = labelled + failed + no_parts: CONFIRMED** from source: each set of a labeller call lands in exactly one of `n_failed` (exception), `n_no_parts` (labels None) or labelled (`mask` 1); a fan-sha mismatch raises (`refcv10_labeller.py` 215-242). For R10-BEV the batch key is `r10_bev_n_windows`.
2. **NONE REGISTERED is correct.** No numeric prediction is invented.
3. **Acceptable.** A run killed by the labeller failure guard has no `summary.json`; the reader refuses it (exit 2) and the MM records FAIL-BUILD (clause 3) from the trainer log's guard message, citing the line. The RUNBOOK says so.
4. **Correct.** The card names no loss-term finiteness reason; finiteness of every declared term is a launch-gate check (G-LIVE), not a read clause.

## Answers to the D6 build's questions (MM, 2026-12-07T22:54:17Z)
* **Q6: keep the strict match.** A pulled G-LIVE copy is matched on its last three path components (gate dir / smoke / ts); a timestamp-only match could pair a run with another gate's smoke. Strict is the safer refusal.
* **Q7: keep the separate `<ARM>G` group.** The MM fills its two placeholders from the minting gate's dir and smoke ts when appending the lines; the pull keeps reading pod copies only (no direct Thor read from the dev box in the read path).

## D7 (MM, 2026-12-08T04:27Z, before R10-WPS has launched or logged a row): the R10-WPS INVALID-DOSE next arm under the controller launch
* **Gap.** Amendment 2 (sealed, sha256 c303f9a9) launches Amendment 1's A3 arm (the P4 controller ON) directly, so the card's INVALID-DOSE next arm ("re-calibrate on 12 readings", sec. 3) and A3's are both spent. The read-kit build left the row "UNDETERMINED". Amendment 2 line 14 names the expected failure itself: *if WPS needs a weight above 109.0 it pins at the ceiling, and the card's end-state rule then reads INVALID-DOSE*.
* **Ruling.** The next arm is a pure function of the run's own dose record (`dose.mean_share`, `dose.clamp_edges` over all logged firings, `dose.shares` after the first 2 firings), in this order (`r10_rules.invalid_dose_next_arm_r10wps`, verdict field `invalid_dose_next_arm`):
  1. **CEILING-BOUND**: mean share < 0.05 and more than half the logged firings at w_hi 109.0 -> the same arm with `--r10-dose-w-hi 280.2` (3 x w_cal 93.4, the mirror of the ~3x the sister arm R10-BEV needed downward, Amendment 2 line 6).
  2. **FLOOR-BOUND**: mean share > 0.15 and more than half at W_LO 0.01 -> no dose arm: the term dominates at 1/9,340 of w_cal, a term-scale defect; diagnose the `r10_wps` magnitude and the trunk group first.
  3. **CONTROLLER-SET** (neither edge holds a strict majority): **OSCILLATION** (the post-window shares cross the target 0.10 on at least half the consecutive pairs) -> the same arm with `--r10-dose-damping 0.25`; else **LAG** -> the same arm with `--r10-dose-every 250` (the code default), damping 0.5.
  4. Any other shape (a majority edge on the side opposite the mean) -> **UNDETERMINED**; the MM / PI decides and the verdict names the shape.
* **What does not move:** the band [0.05, 0.15], the target, the window, LEVER-PASS, both guards, the control A1X-C and every other outcome row. Each branch is a new run with its own launch gate and its own PI cost approval (R10-WPS's approval, when given, does not extend to it).
* **Why it is not a goalpost move:** written before R10-WPS has launched (it awaits the PI's cost approval); it names a next arm for a launch/ops outcome and changes no bar. Tests: `tests/test_r10_rules.py::test_D7_*` (7, each branch + RED arms) and `tests/test_r10_read.py::test_D7_*` (3).
* **Also answered (the R10-WPS build's open items):** prediction 2 (val `r10_wps_drv_auroc` >= 0.90 on the final fan) and the S4 E-P3 mechanism read stay **NOT TESTED** in this reader by design; each is a work item that needs its own pod GPU time (~0.5 GPU-h for S4) and is run only after a LEVER-PASS. The zerograd check reads the run's zerograd record per head group, not per loss term (the same for all three arms); accepted.

## D8 (MM 2026-12-10, pre-data: no R10 arm has been rolled or scored)
> **D8 (MM 2026-12-10, pre-data: no R10 arm has been rolled or scored).** Every R10 arm read on B_POD builds the model from (a) **the arm's own
> `config.json`** (from its run dir, md5-paired with Thor) and (b) **a code tree at the arm's LAUNCH commit**, installed on the pod as
> `/home/nvidia/r8ns/code/tree_r10_<arm>_<c12>` (same subset as `code/tree`, with `TREE_COMMIT.txt`). Pinned launch commits: R10-SCR
> `3ef9b2a93ecbc6a1161a55871390ab32ad2e0f0e`; R10-WPS and R10-BEV: none yet (their reads refuse until pinned). (c) **Reachability:** before
> any roll, the loaded model must carry the arm's inference lever (R10-SCR: `core.decoder.r10_scr` built AND the eval selector reading it);
> otherwise refuse. (d) **EQ-A1XC equivalence control** (validation only, never quoted): A1X-C's `ckpt_ema_21837.pt` re-rolled on the SMOKE20
> tokens with **A1's bridge config under the arm's tree** must reproduce A1X-C's banked `x4c/navtest/xc_SMOKE20` rows: **PASS = the emitted plan
> of every one of the 20 tokens, at both inference seeds (R8_LEGAL, R8_LEGAL_s1), equal within 1e-4 m max abs** (the K0 bit-identity rule allows
> 0; 1e-4 m absorbs float formatting only). PASS -> the arm's read is paired against A1X-C's banked read as sealed (D2). FAIL -> the code drift
> fb47a583 -> the arm's commit moves A1X-C's own plan; the arm may NOT be paired against the banked read, and A1X-C must be re-read on the arm's
> tree first (a new PI go). Both outcomes are committed here, before any data.

## D8(e) (MM 2026-12-10, pre-data: R10-SCR's read refused at the reach check before any roll)
> **D8(e) (MM 2026-12-10, pre-data: R10-SCR's read refused at the reach check before any roll).** The arm's model is built with the eval-time path override its own launch gate's G-EVAL used (R10-SCR: `stack/ops/refcv8nt_eval_remap_thor.json` at the launch commit; `G-EVAL.json` records it as `overrides_file`, with `--agent-join` / `--join3d` as "recorded override"). On B_POD the bridge's `r8_repoint.configure_env()` forces `REFCV7_REMAP_OVERRIDES` to `<R8_BATTERY_CODE>/refcv8_eval_remap_devbox.json`. So the arm read points `R8_BATTERY_CODE` at a per-arm copy of the pod's battery code dir, `/home/nvidia/r8ns/code/batt_r10_<arm>_<c12>`. It is identical to `code/batt` except that one file, which is a byte copy of the arm's recorded override. Every file the override names must exist on the pod and be md5-paired with Thor, or the read refuses by name. The EQ-A1XC control keeps the default `code/batt`, as A1X-C's banked read did. MEASURED by hand before any roll: with such a dir the reach check reads PASS on all seven checks.

## D9 (MM 2026-12-10 ~16:30Z, pre-data: R10-WPS is training, no R10-WPS row has been rolled or scored)
* R10-WPS is read under its launch-commit tree `36e701cab85228089498b9144ef71db712fdc3e2` (`PASS_36e701cab852.json`, md5 13ba9a3d6f8470cdf77755957e366798), exactly as D8 does for R10-SCR: `pod/r10_env.sh` pins `R10_TREE_COMMIT` for `r10wps`; the tree lists are `thor/r10wps_tree_files.txt` / `thor/r10wps_tree_blobs.tsv` (from `dev/r10_tree_lists.sh r10wps 36e701cab85228089498b9144ef71db712fdc3e2`: 2,218 files, 2,385 blobs) and `thor/r10wps_tree_items.tsv` (group `R10WPST`, mode `L`, Thor's `launch_tree_r10wps_36e701cab852`).
* D8(e) for R10-WPS: its own launch gate's G-EVAL used `overrides_file` = `<launch tree>/stack/ops/refcv8nt_eval_remap_thor.json` (MEASURED from `gate_36e701cab852_nt-r10wps-s0/evidence/G-EVAL.json`), the same relative path as R10-SCR's; `R10_OVERRIDE_REL` is pinned to it.
* Nothing else changes: the read step is 21,837 (D1/D2), the go file is `AMENDMENT_ACK_R10READ_R10WPS.txt` with the PI's own go words (D5's rule), and EQ-A1XC runs on this tree before the read.
* D9(c) reachability (D8 c for R10-WPS): `code/r10_reach.py` `CHECKS["r10wps"] = check_wps`. R10-WPS's heads are TRAINING-ONLY at 36e701ca (`refcv10_wps.py:14-15`, the tap fires only under `self.training` at `models/refc_bev_coupling.py:256`), so there is no inference selector to check; the read verifies the built model carries the arm's heads: tree, `config.json[r10_wps]` built + counts, heads on `_perception.r10_wps` with head and parameter counts equal to config, eval mode, the tap's training gate, the override. MEASURED on Thor 2026-12-10 from `runs/nt-r10wps-s0/config.json`: `built` true, `n_heads` 4, `n_params` 101,388, `key_prefix` `_perception.r10_wps.`. The eval loader attaches the heads (`refcv7_loader.py:445` at 36e701ca) and the gate's G-EVAL strict round trip passed. Tests: `tests/test_d9_wps_reach.py` (GREEN + a RED arm per check).
