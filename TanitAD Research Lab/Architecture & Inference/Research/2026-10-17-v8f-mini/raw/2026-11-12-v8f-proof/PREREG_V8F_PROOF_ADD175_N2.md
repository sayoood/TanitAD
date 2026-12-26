# PREREG — note ADD175_N2: does the encoder's distance survive the 4 x 10 grid that v8F trains on?

Allocation (coordinator, 2026-12-05): a note to card ADD175 (rows 253, 254); it lands with row 255 / hold 184. Card ADD176 (integration, PI 2026-12-05: *"Full corpus on the pod"*) waits on it.
Tier T0 (a trained read on re-encoded tokens of logged frames; it says what the tokens allow, not what a model does with them). Family LONGITUDINAL only.

**Disclosure.** Written AFTER rows 253 and 254 (all reads at the 8 x 20 grid: E1 minus E0 +0.2565 / +0.3232 / +0.2898 at read seed 0, names ENCODED / WITHHELD / ENCODED) and after the coordinator found, while scoping ADD176, that the stage-B recipe RH and its controls train on `--grid pool4x10` (argv of ADD156's CTL_s0 on the pod; cache_union meta: grids ["4x10"], pool8x20 dropped). Written BEFORE any 4 x 10 token of an E1 encoder exists.

## 1. Question and why it is first
v8F's adapter reads 40 tokens per frame (4 x 10), each the average of 2 x 2 tokens of the 8 x 20 grid that rows 253/254 read. Averaging can erase where in the frame the lead is, and with it the distance. If E1's distance does not survive at 4 x 10, an integration on the pod at 4 x 10 tests nothing, and ADD176 must be redesigned (the 8 x 20 grid in stage B) before any pod GPU hour is spent.

## 2. What runs (box 2, RTX 4060, under `BOX2_BUSY.txt`)
* Re-encode the read rows of row 253 (MID 5,625 rows, FAR 736 rows, the same frames) with `encdist_reencode.py`'s route unchanged except the pool size: the builder's `pool_field(f, 4, 10)` instead of `(f, 8, 20)`, then fp8, through `encode_clip_rows` (true-size final batch, FIX-I0). Arms: E0 (frozen), E1_s0, E1_s1, E1_s2 (the banked LoRA heads, sha256 a13d99db…, 2c35a2a3…, 8dcebf5c…), EP_s0 (1acb22d9…).
* Read with ADD173's stage-2 instrument unedited (`train173.py`, `train171.py` and their rule), on the arm `MID-DEP-4x10` (40 tokens) with its linear reference `POOL-MID|DEP-4x10` of `RESULT_ADD170.json`, and `FAR-DEP-4x10` beside; read seeds 0 and 1; contrasts against E0 by the paired clip-cluster bootstrap with the same resamples as row 253; f1 (ego speed, yaw rate) as in row 253.

## 3. Controls
* **i0-4x10:** E0's 4 x 10 re-encode equals the cache's `pool4x10` field on every read row, same device, max abs 0.0. Fail ⇒ nothing is read (`-ROUTE`).
* **i1-4x10:** a deliberate mutation of the pool size (8 x 20 tokens averaged on the host instead of the builder's pool) is caught by i0.
* Every ADD173 control inside the names (planted-B, sanity-B, null-B, share check), as in row 253.

## 4. Readings (committed now; at read seeds 0 and 1)
| reading | rule | what follows |
|---|---|---|
| **N2-SURVIVES** | E1 minus E0 lower bound above 0 for at least two of the three E1 seeds at 4 x 10, and f1 not FORGETS | ADD176 runs as asked: 4 x 10, the union corpus, on the pod; its cost goes to the PI before the GPU stage |
| **N2-WEAKENS** | lower bound above 0 for at least two seeds, but the 4 x 10 contrast is below half of the same seed's 8 x 20 contrast for all of them | ADD176 still runs at 4 x 10, and its card states the expected size; an 8 x 20 stage-B arm is named as the next lever |
| **N2-LOST** | fewer than two E1 seeds with a lower bound above 0 at 4 x 10 | ADD176 is redesigned before any pod GPU: stage B on the 8 x 20 grid (a lever of its own with a matched 8 x 20 control) |
Names by ADD173's rule are reported for every arm, as read; this note renames nothing in rows 253/254.

## 5. Compute
Box 2: re-encode 5 arms x 6,361 frames at 11.6 frames/s (MEASURED in row 254's re-encode) ≈ 46 min GPU; the read ≈ CPU minutes per arm. Stop at 1.5 box-2 GPU-h. $0.
