# PREREG: does RE's readout hold under another fold split of its own training rows? (MM, 2026-12-20)

The committed next step of H-ST-RH-4 (PREREG_RIDGEHEAD_E.md, name UNRESOLVED): "a fit-seed replicate (other fold rng), not more windows".
Frozen after RESULT_RE.json and before any fit at another fold rng. CPU only, training rows only: no eval row is read by the fit.
It changes no name of H-ST-RH-1 to -4. Registered under H-ST-RH-4 as its replicate.

## Why (MEASURED, known before this file)
* `RESULT_RE.json`: UNRESOLVED. D_E (RE - RW, aged part) +0.395 m [-0.095, +0.925], per seed +0.298 / +0.492; fresh RE - BS +0.418 m
  [+0.160, +0.689] (not non-inferior); RE - T9r aged part -0.703 m [-1.503, +0.134]. Controls P0, C1 to C5 pass.
* Fold rng 0 chose lambda 10^4 for seed 0 (out-of-fold skill 0.0676; 10^5 reads 0.0644) and 10^6, the grid top, for seed 1 (skill rises
  monotonically to 0.0286 there).
* `ridgehead/fit_rh.py` `fit()`: the folds are used only to choose lambda; the readout is refit on ALL rows at the chosen lambda (mu, sd,
  b = mean y, w). So a fold rng that chooses the same lambda gives the same readout, and the same rollouts, by construction.

## Fit (numpy, the rows RE used)
* Rows, target, standardisation, lambda grid (10^-2 ... 10^6, 9 values), 5 folds by clip: exactly as RE (`fit_re.py`, `fit_rh.fit`), with
  the fold assignment rng set to 1 (the replicate) and, beside it, 2, 3 and 4 (lambda stability; they name nothing).
* The calls files are RE's own (`out/rec`, sha256 as in `fit_s{K}.json`); nothing is re-recorded.

## Names (fold rng 1)
| name | condition |
|---|---|
| FIT-STABLE | for both seeds, rng 1 chooses RE's lambda AND the refit readout (mu, sd, w, b) equals RE's `readout_s{K}.npz` to 1e-12 |
| FIT-MOVES | for at least one seed, rng 1 chooses another lambda |
| BLOCKED | the rows or their sha256 differ from RE's, or a readout chosen at RE's lambda does not equal RE's to 1e-12 |

## Meaning (committed)
* FIT-STABLE: RE's rollouts and read stand for the replicate with no new rollout; H-ST-RH-4 stays UNRESOLVED with RE's numbers; RW stays the
  floor and option 1 (the mask arm, H-ST-BSM-1) stays first.
* FIT-MOVES: the seeds whose lambda moved get RE's two rollouts (aged RR50E1P30, fresh RR50E1) with the rng-1 readout, read under
  PREREG_RIDGEHEAD_E.md's rules and names, the other seed's RE arms reused; reported beside RE, and RE's own name stays as read.
* BLOCKED: fix the input and re-run this fit; nothing is rolled out.

## Beside (names nothing)
Per seed and rng (1 to 4): chosen lambda, out-of-fold skill by lambda, and the spread of the chosen lambda over rng 0 to 4.

## Stated guess (HYPOTHESIS)
Seed 1 stays at 10^6 (its skill curve is monotone); seed 0 stays at 10^4 or moves to 10^5. Name FIT-STABLE or FIT-MOVES, about even.

Evidence class of the result: MEASURED (CPU, training rows only). It answers the FIT-split question only: one training run per seed and one
recording per seed (H-ESTIM-SEED-1).
