# PREREG ADD185 AM3 — one missing outcome row and one reader control made exact

**Status: FROZEN 2026-12-13 by the coordinator, before any training step of this card** (the cache copy to box 2 was still running). Parents, unedited: `PREREG_V8F_PROOF_ADD185.md` (4b1d5f91…) and its AM2 (4c923501…).

## 1. A row for an outcome that AM2 made reachable

AM2 sets the bar 4 floor to the larger of 0.257 and the box-2 floor pair. With the fixed 0.257, V2DB_s0 could not fail bar 4 alone. With a floor read from the data it can, and no row named that outcome. Read after every other row:

| card name | condition | committed next lever |
|---|---|---|
| `ACTCONS-V2D-INSIDE-FLOOR` | V2DB_s0 passes bars 1 and 2 and fails bar 4 (its shift over C0R0B_s0 is not above the floor) | the seed spread on box 2 is as large as the response: third fine-tune seed (200) of the arm and of the control on box 2, own note, before any dose or form change |

No other row changes. The enumeration test now finds no unnamed state.

## 2. The reader control on the pod's C0R0b_s0

AM2 keeps the parent's control "c* at L2 k5 reads 0.170". The inherited code only asked for a finite number. It now requires ADD184's banked value, 0.17027958614785915, to 1e-9, the same tolerance as the C0R0_s0 control. A miss reads INVALID.

## 3. Reading of AM2 section 3

"A control pair" in the machine check means the two pairs C0R0B_s0 − C0R0_s0 and C0R0Bb_s0 − C0R0b_s0. V2TB_s0 − V2T_s0 is reported beside with its own flag.

## 4. Build

`a185/b2port/reads/`: `card_b2.py` 01ff36be…, `assemble_b2.py` 3b5834ce…; 57 tests pass, with seven planted faults and one planted wrong c* caught.
