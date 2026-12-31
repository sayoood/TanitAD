# PREREG ADD185 AM2 — the card trains on box 2, with its controls retrained there

**Status: FROZEN 2026-12-13 by the coordinator, before any training step of this card on any machine.** Parent, unedited: `PREREG_V8F_PROOF_ADD185.md` (4b1d5f91…). AM1 is the yield accounting in `PREREG_V8F_PROOF_ADD183_AM2.md` (6559d382…); it has no object here, because box 2 has no priority yield.

## 1. Why

The shared RTX A5000 pod is gone (PI, 2026-12-13: "the pod is gone"). At the last contact, 2026-12-12T23:03Z, no step of this card had run. Box 2 (RTX 4060 8 GB) is free for this stream by a standing PI ruling. The pod line of 2,600 GPU-s is not used.

The card reuses controls that were trained on the pod. Two machines give two training trajectories even at one seed, so a box-2 arm against a pod control would mix the lever with the machine. Every training comparison that decides a name is therefore retrained on box 2.

## 2. Arms (3,000 steps each, in this order)

| box-2 run | stands for | argv against the pod argv | seed | read pseudo seed |
|---|---|---|---|---|
| C0R0B_s0 | C0R0_s0, control | paths only | 0 | 9047 |
| V2DB_s0 | V2D_s0, the named arm | paths only | 0 | 9042 |
| C0R0Bb_s0 | C0R0b_s0, control and floor pair | paths only | 100 | 9048 |
| V2DBb_s0 | V2Db_s0, the seed replicate | paths only | 100 | 9043 |
| V2TB_s0 | V2T_s0, ADD184's weight | paths only | 0 | 9049 |

Weights, probe, level, target form, steps, batch, learning rate: unchanged. Pseudo seeds 9047 to 9049 were searched at freeze and occur in no other card.

## 3. How the parent's reads map (nothing else in section 5 changes)

* Pairs: V2DB_s0 − C0R0B_s0 and V2DBb_s0 − C0R0Bb_s0. Cost floor pair: C0R0Bb_s0 − C0R0B_s0.
* Bar 4 floor: the larger of the parent's 0.257 and the box-2 floor pair's absolute A4 L2 k5 difference. It can only get harder.
* STILL-SHORT: A4 shift of V2DB_s0 over V2TB_s0 at most 0.10, or last-sixth `act_cons_par` of V2DB_s0 not below that of V2TB_s0.
* Bar 5 (NEG3_s0) and the reader controls r1 to r3, with the c* reproductions 0.169 and 0.170 on the pod's C0R0 dumps, stay as they are: they test the reader, not the lever.
* Card names, conditions and committed next levers: unchanged.

**Machine check (beside, decides no name, committed now):** C0R0B_s0 − C0R0_s0, C0R0Bb_s0 − C0R0b_s0 and V2TB_s0 − V2T_s0 on A4 L2 k5, A3 and the four families. If a control pair differs on A4 L2 k5 by more than the box-2 floor pair does, the result says first that pod and box-2 arms are not to be pooled or compared, and ADD182's and ADD184's pod numbers stand only against their own pod controls.

The read scripts are adapted to this mapping, and tested, before any box-2 checkpoint is read.

## 4. Build (MEASURED, zero GPU)

* Chain `a185/b2port/code/b2_a185_chain.py` f674f12c…, 18 tests pass; it refuses any argv difference other than paths, resumes after a reboot and books seconds per attempt.
* Trainer tree: 873 of 873 files equal the parent's `expected_tree.json` (09fee8ac…).
* Inputs: all sha256 values equal the values pinned on the pod.
* Cache: the union manifest is byte-equal (86024091…). The 10,000 added clips are copied and md5-checked. The 4,512 corpus clips are links to box 2's `cache_full`; all 4,512 source md5 values agree, and 20 of 20 sampled clips hold bit-equal arrays. Those files also hold an 8 × 20 grid, which the loader does not read.

## 5. Launch rules

The trainer's selfcheck PASS bound to argv, tree and cache sha, as in ADD184; a 60-step smoke on V2DB_s0 that records pace and peak memory; **STOP** when realised plus projected time exceeds **10 GPU-h** on box 2. An out-of-memory stop does not change the batch size: it stops the card, and a batch change needs its own amendment.

## 6. Limits

As the parent's section 7. In addition, the box-2 floor pair is one pair of seeds on one machine.
