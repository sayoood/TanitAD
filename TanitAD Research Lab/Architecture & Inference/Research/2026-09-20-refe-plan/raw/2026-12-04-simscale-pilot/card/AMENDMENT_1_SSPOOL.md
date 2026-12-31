# AMENDMENT_1_SSPOOL: CTRL-LABEL-ID FAILED on EP; the real pool is re-labelled by the metadata route (the card's pre-committed next step)

MM, 2026-12-06 ~09:00Z. Frozen (sha256 beside it) BEFORE any re-labelled real token, any SS / L2p training step, or any SS / L2p number exists.
Parent: `PREREG_SSPOOL.md` (sha256 `67f8a7d7...`), section 6 CTRL-LABEL-ID: "FAIL = INVALID; the next step is re-labelling the real pool by the
metadata route under an amendment."  No bar, step grid, arm seed, lr, judge or estimator of the parent moves.

## 0. What the MM has seen (disclosure)
- **CTRL-LABEL-ID, full card population (MEASURED, `labelrun/labelid/report_full425.json`):** 425 tokens, 27,200 proposals, 0 excluded.
  NC 0.99868 within 1e-6 (36 exceed) PASS; DAC, DDC, C exact PASS; **EP 0.99232 within 1e-3 < 0.995: FAIL** (209 exceed, worst |d| 1.0);
  TTC flips 0.70 % (reported, not barred; the build expected 0.1-0.6 %).
- **Diagnostic re-run** (`labelid_diag.py`, same inputs, wraps `judge` only; arrays `labelid_arrays.npz`): reproduces 209 exactly (deterministic).
  The 209 sit in **14 of 425 tokens** (7 tokens hold 200: 38/37/35/25/23/22/20); |d| quantiles 0.001/0.0013/0.0017/0.0024/0.038/1.0; 10 proposals
  differ by > 0.5. Reading: mostly a per-token EP normalisation shift of ~0.1-0.3 %, plus 10 flips.
- SimScale labels (metadata route) are being produced (part 8/100 at ~08:45Z, 0 failures). Descriptive only: on the first 800 SimScale scenes C1's pick
  PDMS x100 77.5 vs oracle-of-64 93.6. No SS / L2p training, OOF or CV number exists.

## 1. Change
1. **`index_l2md`** = the 7,760 rows of `index_l2.csv` with **only the six `tr_*` label arrays [64] (and `tr_pdms` recomputed by the NAVSIM v1.1 formula
   the pool uses) replaced** by labels from the **metadata route** (`ss_label` route through `ssp_label_id`'s real-window path: same code, same two shims,
   same props8 conversion as the SimScale labels). Tokens, order, props, logits, pick, split, folds, `oos`, `src` are bit-identical to `index_l2`.
   OpenScene logs: the 107 pool logs' `navsim_logs/trainval` pkls, copied read-only from the pod's full trainval copy and verified by sha256; the 8
   already local (`F:/vdactrk_trk_hc40/navsim_logs/trainval`) must be byte-identical to the pod copies.
2. **Training rows:** `index_ss` = `index_l2md` real rows + the SimScale rows. **L2p (the comparator) trains on `index_l2md`** (not `index_l2`), so every
   training row of both arms carries metadata-route labels and SS - L2p stays a pure data contrast.
3. **Judge unchanged:** OOF, `cv5m`, CTRL-RED/CV/MARGIN, every OOF stratum and every bar read the **DB-route `tr_*` of `index_l2.csv`** on the 7,760 real
   tokens, exactly as the parent and Level 2. The judge never reads a metadata-route label.
4. **CTRL-UNION re-stated:** the real rows of `index_ss` are byte-identical to `index_l2md`'s.

## 2. New controls (each can FAIL; any FAIL = INVALID)
- **CTRL-RELABEL-SCOPE:** `index_l2md` vs `index_l2`: every non-label field bit-identical on all 7,760 rows; `tr_pdms` equals the formula on the new terms
  (PDMS_TOL 1e-6). Deliberate regression: a writer that also perturbs one logit must turn it RED.
- **CTRL-RELABEL-425:** on the 425 CTRL-LABEL-ID tokens the re-label equals `labelid_arrays.npz` `new_*` bit for bit (the same route, run twice).
- **CTRL-RELABEL-COVER:** every one of the 7,760 tokens re-labelled (a token with no 12-frame window or a label failure is listed); more than 0.5 %
  unlabelled (> 38 tokens) = INVALID; 1-38 unlabelled keep their DB-route labels and are listed.
- **CTRL-RELABEL-DET:** 50 evenly spread tokens re-labelled twice: bit-identical.
- **Reported, never deciding:** per-term deviation of `index_l2md` vs `index_l2` over all 7,760 tokens (fraction within the parent's tolerances,
  tokens affected, |d| quantiles, TTC flips).

## 3. Compute (ESTIMATED)
CPU only: ~7,760 x 6.2 s (MEASURED 6.23 s/token on the smoke) = ~13.4 CPU-h, 2-3 single-thread workers (~4.5-6.7 h wall), after the SimScale labels.
Copy of ~107 log pkls from the pod (download only, size measured at copy). No GPU, no internet download.

## 4. Unchanged
Every bar, outcome, arm, seed, step grid, numerics setting, device rule (R5), estimator and the navtest read of `PREREG_SSPOOL.md`.
