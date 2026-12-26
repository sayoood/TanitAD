# PREREG ADD183 AM2 (and ADD185 AM1) — how GPU seconds lost to a priority yield enter the projection

**Status: FROZEN 2026-12-13 by the coordinator, before any training step of either card.** Parents, unedited: `PREREG_V8F_PROOF_ADD183.md` (e97316a3…) with its AM1 (9ae384cf…), and `PREREG_V8F_PROOF_ADD185.md` (4b1d5f91…). Both GPU lines stay as the PI granted them: 6,500 and 2,600 GPU-s.

## 1. What happened (MEASURED, pod `run_a183/{GPU_LEDGER.json, YIELDS.log}`)

ADD183's first unit started at 2026-12-12T22:52:40Z. At 22:56:58Z a refcv9 job posted `PRIORITY_refcv9`, and the chain gave the GPU up as its card requires. The attempt had used 260 GPU-s, all of it start-up; no training step was logged and no checkpoint exists.

The chain's projection handled those seconds wrongly in two ways:
1. it read them as progress of the unit, so the projection was 260 s too low;
2. once the unit completed, it would have priced every later unit of that phase at the unit's full booked time, the lost seconds included. That puts the projection over the line (about 6,900 against 6,500) while the true need is about 6,150. The chain would have stopped for no real cost.

## 2. What changes

Seconds of an attempt that was stopped for `PRIORITY_refcv9` are written to `YIELD_LOSS.json`. They **stay booked as realised and count against the PI's line**. They are no price for a later unit and no progress of their own unit. A unit that resumed after a yield is never priced under the smoke estimate. The hard stop on realised seconds is unchanged.

| card | chain before | chain now |
|---|---|---|
| ADD183 | `a183b_chain.py` 2d8f5f1b… | `a183c_chain.py` 43ddf025… (49 tests pass) |
| ADD185 | `a185_chain.py` a8849b56… | `a185b_chain.py` ae65f40f… (13 tests pass) |

Both are derived by `a183/code/make_yieldfix.py` through counted replacements. Unchanged: arms, argv, trees, selfcheck PASS records, smoke rules, reads, bars, names.

## 3. State at relaunch

| ADD183 | GPU-s |
|---|---|
| smoke, booked | 600 |
| lost to the yield, booked | 260 |
| four arms still to run | 5,288 |
| **projected total** | **6,148 of 6,500** |

`YIELD_LOSS.json` is seeded with the 260.02 s of `INTW_s0_p1` from the ledger. The room left is 352 s, so one more yield during a start-up fits and a second one does not: the chain then stops, and the coordinator asks the PI again.
