# PREREG ADD183 AM1 — the GPU line raised to 6,500 GPU-s; the completed smoke is re-judged, not re-run

**Status: FROZEN 2026-12-12 by the coordinator, after the smoke STOP and the PI's go, before any run of this card started.** Parent card `PREREG_V8F_PROOF_ADD183.md`, sha256 e97316a331034ec1e399ef97f24ebb25595c1339070aa2f71fa124397a4cc8e6, unedited. Row 272 as before.

**PI, 2026-12-12, verbatim:** "Both, ADD183 first", answering "Grant ADD183 6,500 GPU-s and ADD185 2,600 GPU-s?"

## 1. Why this amendment exists (MEASURED, pod `run_a183/GPU_LEDGER.json` and `run_a183/smoke/SMOKE_PACE.json`)

* The chain `a183_chain.py` (b9d5dfa7…) stopped at its smoke at 2026-12-10T22:53:25Z: projection 5,888 GPU-s against the 5,400 line.
* The pace is normal: 0.195 s/step in phase 1 and 0.217 s/step in phase 2. The excess is startup. Each arm launches the trainer twice, and each launch takes about 287 s of GPU-lock time before its first step. The parent card's section 8 priced one startup per arm.
* Both smoke phases completed (rc 0, DONE line in each log). Only the projection failed. The ledger holds the smoke's 600 s.

| item | GPU-s |
|---|---|
| smoke, booked | 600 |
| one arm: phase 1 386 + phase 2 936 | 1,322 |
| four arms | 5,288 |
| **projected total** | **5,888** |

## 2. What changes

| item | parent | AM1 |
|---|---|---|
| GPU line (realised + projected, smoke included) | 5,400 GPU-s | **6,500 GPU-s** |
| smoke on relaunch | runs again | **the completed smoke is re-judged against the new line, with no GPU** |
| chain file | `a183_chain.py` b9d5dfa7… | **`a183b_chain.py` 2d8f5f1b…**, derived by `make_a183b.py` |
| chain test | `test_a183_chain.py` (45 pass) | `test_a183b_chain.py` 5bf0fe10… (47 pass) |

A repeated smoke would cost another 600 s and put the projection at 6,488, 12 s under the line, for a number already measured. The chain accepts the banked smoke only if:
* both phases are present with finite positive pace, startup and GPU seconds;
* the recomputed estimate equals the one in `SMOKE_PACE.json` and the one in the ledger;
* the ledger's `smoke_s` equals the sum of the two phases;
* both smoke logs carry their DONE line;
* the phase-1 artifact check passes again (only the adapter tensors differ from RH_s0).

Any miss is a STOP.

Unchanged: the arms, the 500 adapter-only steps at lr 3e-4, phase 2, the order, the tree, the 8 rendered argv, the four phase-1 selfcheck PASS records, the reads, the bars and the names.

## 3. Relaunch procedure

1. Set `run_a183/STOP.txt` aside as `STOP_20261210T225325Z_smoke_line.txt`.
2. Ship `a183b_chain.py`, its test and this card to `a183/code`; compare sha256; run the selftest and the tests.
3. Launch `a183b_chain.py` detached in `run_a183`.

## 4. What would make this amendment wrong (stated in advance)

* Run time varies. ADD184's first run took 1,000 s against an estimate of 922, 8 % over. The same excess on every unit here gives about 6,310 s (ESTIMATED), still inside the line. A larger excess stops the chain before the next unit; the line is not raised again without a new go.
* The smoke ran on 2026-12-10 under another CPU load than the relaunch will see.
