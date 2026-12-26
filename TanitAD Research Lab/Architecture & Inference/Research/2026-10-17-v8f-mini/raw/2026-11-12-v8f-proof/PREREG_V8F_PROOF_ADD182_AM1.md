# PREREG ADD182 AM1 — the GPU line raised to 3,000 GPU-s after a contended smoke

**Status: FROZEN 2026-12-10 by the coordinator, after the smoke STOP and the PI's go, before either run started.** Parent card `PREREG_V8F_PROOF_ADD182.md`, sha256 97a9b17d435e2d7ae79a46472b83bd2dc39d266e2463c852dc59fb3c1d017849, unedited. Row 270 as before.

**PI, 2026-12-10, verbatim:** "Yes", answering "Raise the ADD182 line to 3,000 GPU-s and relaunch it now that AM3 is done?"

## 1. Why this amendment exists (MEASURED, pod `run_a182/GPU_LEDGER.json` and `run_a182/smoke/U2D10_s0/SMOKE_PACE.json`)

* The chain `a182_chain.py` (sha256 a83d18ba…) stopped at its smoke at 2026-12-10T06:17:42Z: projection 1.10 GPU-h against the 0.667 GPU-h line (2,400 GPU-s).
* The smoke ran while ADD176 AM3 built a block on the pod's 7.65-core CPU quota (load 16.9). It measured startup 474 s and 0.421 s/step; ADD181's smoke on the same tree measured 226 s and 0.240 s/step.
* The ledger keeps the stopped smoke's 500 s. A relaunch adds a new smoke (~240 s at the ADD181 rate) and two runs of ~946 s each: ~2,632 GPU-s (ESTIMATED), above 2,400.
* ADD176 AM3 finished at 2026-12-10T12:50:15Z, so the relaunch runs without that build beside it.

## 2. What changes

| item | parent | AM1 |
|---|---|---|
| GPU line (realised + projected, smoke included) | 2,400 GPU-s | **3,000 GPU-s** |
| chain file | `a182_chain.py` a83d18ba… | **`a182b_chain.py` 2c59973c…** (a copy; `BUDGET_H` and two docstring lines differ, nothing else) |
| chain test | `test_a182_chain.py` | `test_a182b_chain.py` c2c933c1… (7 pass; the budget test reads 3,000 and checks the relaunch case 740 + 2 x 946 <= 3,000) |

Unchanged: the two arms, their W, seeds and probe (03c9abe3…), the tree, the render (`render.done` and both selfcheck PASS records stay valid, bound to the same argv, tree, cache and probe shas), the card control (W ratio 3), the order (U2D10_s0 first), the reads, the bars and the names.

## 3. Relaunch procedure

1. Set `run_a182/STOP.txt` aside as `STOP_20261210T061742Z_smoke_contended.txt`.
2. Set the stopped smoke's folder `run_a182/smoke/U2D10_s0` aside as `smoke_20261210T061742Z_contended/U2D10_s0`, so the new smoke starts from step 0 and its pace is read from its own log only.
3. Ship `a182b_chain.py`, its test and this card to `a182/code`, compare sha256, run the selftest, and launch `a182b_chain.py` detached in `run_a182`.

## 4. What would make this amendment wrong (stated in advance)

* The pod CPU is shared. If another job loads it during the new smoke, the pace can again exceed the line. The chain then stops as before, and the next step goes back to the PI; the line is not raised again without a new go.
* The 500 s of the stopped smoke are counted, not refunded, so the line carries ~368 s of margin over the estimate (ESTIMATED).
