# AMENDMENT D7, ERRATUM 1: CTRL-J-C1 is a reader check under C1's own ranking (frozen 2026-12-01, before any head data)

**Status: FROZEN by the Master Mind by sha256 (`AMENDMENT_D7_ERRATUM_1.sha256`).** It amends only §5 CTRL-J-C1 of
`AMENDMENT_D7_JOINT.md` (sha256 283e0e79b32eb678dd0f90ef9c959b8d2c2c2e51baabecb8cb7c6274e7f7c440). Nothing else changes.

## What was seen when this was written
- **No head-based number exists.**
  - VDAC-TRK: s0 and shuf are trained (zero-grad PASS); s1 waits for the GPU; no navtest or HC40 dump exists.
  - VAGT: s0 is trained (zero-grad PASS, 2026-12-01 02:53Z); s1 is training; no dump exists.
- The only numbers seen are the B-J1 reader's controls on the ORACLE bits (`vagt/joint/logs/CONTROLS_real.json`, reproduced by the MM in `F:/vagt_run/tmp/mm_bj1/CONTROLS_mm.json`, 23/23 PASS). Those bits are the same perfect-perception bits disclosed in D7 §0.

## The defect
D7 §5 says: *"CTRL-J-C1: with both checkers forced to pass every proposal, the joint must return C1's pick on 12,146 / 12,146 tokens."*
- **Under R_A = agg32 that is an identity.** C1's pick is the argmax of agg32, so a correct reader passes it: MEASURED 12,146 / 12,146.
- **Under R_G = prog it is unsatisfiable by construction.** All-pass under prog is the argmax of prog over all proposals, a pure re-ranking. It differs from C1's pick on 4,734 / 12,146 tokens (MEASURED, the B-J1 control log). That count is a property of the two rankings; it involves no head.
- Left as written, the control would read INVALID (§6.1) under R_G for a correct reader. Reinterpreting it silently would be worse. Hence this erratum.

## The corrected control (it replaces CTRL-J-C1)
**CTRL-J-C1 (reader identity), run regardless of R\*_J.** Both parts must hold, or the read is INVALID:
1. **All-pass under R_A = agg32:** the joint returns C1's pick on 12,146 / 12,146 tokens.
2. **Zero survivors, under BOTH R_A and R_G:** with both checkers forced to veto every proposal, the joint returns C1's pick on 12,146 / 12,146 tokens. This is §1's "no survivor ⇒ C1's pick", tested directly.

Its purpose is unchanged: catch a reader that composes the checkers or falls back wrongly. The B-J1 red runs show it can fail. A checker that does not pass everything reads 6,085 / 12,146, and a NAND composition FAILS.

## What does not change
No bar (P1, P2 = 0.2316, G, R, X), no arm, no ranking candidate, no guard (g1–g3), no operating point, no token set, and no outcome rule. The other controls (CTRL-J-ORACLE, CTRL-J-REG, CTRL-J-T) are untouched.
