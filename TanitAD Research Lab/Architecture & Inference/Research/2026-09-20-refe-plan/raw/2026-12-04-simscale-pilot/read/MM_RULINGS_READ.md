# MM rulings on the SSPOOL read tools (2026-12-06 ~21:10Z, before any SSPOOL OOF, CV or navtest number exists)

These rule on the four items the build agent left UNVERIFIED in `HANDOFF.md`. The frozen card `PREREG_SSPOOL.md` and `AMENDMENT_1_SSPOOL.md` are not edited. No outcome number of any SSPOOL arm existed when this was written: the arms have not trained.

MM verification (MEASURED, 2026-12-06):
- `CODE.sha256`: 11/11 files OK.
- The suite re-run by the MM: **44 passed** (tanitad venv, basetemp on C:, deleted after).
- `ssp_nav_arms.py` gate: opens only for a CV-eligible SS_s0 (a step > 0 chosen AND eligible). The comparator is fixed by L2p's own CV (card 4.2 / R5).
- The reader's `BARS` P1, P2, G, R, T and D read as card 5 writes them.

## R-READ-1: F_L2 when Level 2 has no navtest read
`F:/l2_run/navtest/out/read_L2.json` is NULL-CV, and both Level 2 arms chose step 0. By card 4.1 ("No eligible step => NULL-CV: the arm IS C1"), L2_s0 and L2_s1 are both C1, so |PDMS(L2_s0) - PDMS(L2_s1)| = 0 **identically**.
- **Ruling: F_L2 = 0.0 is accepted, as an IDENTITY.** The reader's label "INTERPRETATION" stays; this note is the ruling behind it.
- It enters P2 only inside max(F_SS, F_L2, F_L2p, D_dev), so it can never loosen the bar below the other three terms.

## R-READ-2: bar D or a family fails while P1, P2, G, R and T clear
- **Ruling: accepted as built.** ADOPT needs every clause in card 5's precedence, so a failure of D or of the families withholds it.
- The reader prints `NOT ADOPTED (bar D)` or `NOT ADOPTED (families)`. The report says that clause FAILED and names the next arm from card 9 (Rule Zero).

## R-READ-3: control and stage file names copied from Level 2's chain and `ssp_chain.sh`, not yet run on real data
- **Ruling: accepted as fail-safe.** An unset or missing control reads PENDING, and PENDING withholds ADOPT.
- The names are checked on the first real run, against the files the pod chain actually writes, before the reader is trusted.

## R-READ-4: the seam device
- **Ruling: the dev box, as the default.** Level 2's seam and the banked C1 seam `stage2_p5c_c1` were produced there. CTRL-DET needs bit equality with that banked seam.
- The seam takes the shared dev-box GPU lock (`qland/work/refcv7/devbox_gpu.loc`). MEASURED cost of the banked C1 seam: 4.9 GPU-h.

## D_dev form
The **pool form** applies: there is no valid Level 2 navtest read and no banked L2 picks. CTRL-COMP is therefore NOT APPLICABLE, as the agent found. If a valid Level 2 read ever appears, the gate switches to the navtest form by itself.
