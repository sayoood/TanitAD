# MM rulings D1-D5 for the R10 arm read kit (Master Mind, 2026-12-07 ~21:50Z)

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
