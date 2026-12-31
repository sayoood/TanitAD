# PREREG — note ADD175_N1: a third encoder seed (E1_s2) of card ADD175

Allocation (coordinator, 2026-12-05): a note to card ADD175 (row 253, hold 182); it lands with row 254 / hold 183 when read. PI, in chat, 2026-12-05, answering "Next step for the distance-trained encoder?" with the choices "Third seed first" / "Card the integration": *"Third seed first"*.
Tier T0 (a perception diagnostic on logged frames; never driving performance). Family LONGITUDINAL only.

**Disclosure.** This note is written AFTER ADD175's result (row 253: UNDECIDED; E1_s0 ENCODED; E1_s1 WITHHELD by ADD173's null-B control, −0.0151 [−0.0288, −0.0011]; E1 minus E0 +0.256 and +0.323, both separated; EP_s0 +0.000). It is written BEFORE any E1_s2 training step, token or read exists.

## 1. What it is, and what it cannot do

* **Arm E1_s2:** card ADD175 section 3's E1 recipe exactly, encoder seed 2. Same training clips (`TRAIN_ROWS.npz`, 1,200 clips, d1 PASS), same build (`encdist_train.py` b289672e…, `encdist_reencode.py` da71f105…, gradient checkpointing off as for E1_s0/E1_s1), same 3,000 steps, same read (ADD173's, unedited) on the same 6,361 rows, same E0 (the banked E0 tokens and preds of row 253).
* **It cannot rename anything in row 253.** ADD175's verdict stays UNDECIDED and its names stay as read. This note answers a narrower question: does the distance encoding REPLICATE on a third training run?

## 2. Readings, committed now

| reading | rule (all at read seeds 0 and 1) | what follows |
|---|---|---|
| **N1-REPLICATES** | E1_s2 named `ENCODED` by ADD173's rule unchanged (incl. null-B), AND E1_s2 minus E0 (paired clip bootstrap, the same resamples as row 253) lower bound above 0, AND f1 not FORGETS | the integration card is raised for the PI (re-encode the v8f cache with an E1 encoder, retrain stage B, four families at T1-kin); its compute is the PI's |
| **N1-CONTRAST-REPLICATES** | the contrast and f1 clauses hold, the name is not ENCODED (the control that blocked it is stated) | the same: three of three encoder seeds then carry a separated contrast; the integration card is raised, quoting all three names as read |
| **N1-DOES-NOT-REPLICATE** | E1_s2 minus E0 lower bound at or below 0 at either read seed | no integration card; diagnose the seed sensitivity first (its own note) |
| **N1-FORGETS** | f1 FORGETS on E1_s2 | the integration card only in the joint form (card ADD175 section 7, row 2) |

## 3. Controls

* d1 unchanged (training clips disjoint from the read clips and eval-141).
* r1/r2 by the trainer's inline r1 (as for E1_s0/E1_s1).
* The re-encode compares E1_s2's tokens with the cache only as information (i0 is E0's, already PASS).
* ADD173's read controls per arm as in row 253.

## 4. Compute, order

Box 2 (RTX 4060), under `BOX2_BUSY.txt`, inside `D:\tanitad\encdist\`. ADD175's 8 GPU-h stop carries over: realised 5.90 h + E1_s2 (projected 1.7 h train + 0.1 h re-encode, from row 253's measured 6,087 s and 331 s) = about 7.7 h; the trainer's budget gate checks it before the arm. Cost $0. Order: freeze this note (sha256 sidecar) → train → re-encode → read → assemble (a wrapper that adds E1_s2 to the arm list and writes `RESULT_ADD175_N1.json`, leaving `RESULT_ADD175.json` as landed) → land with row 254 / hold 183.
