# HEADREAD_SPEC -- the trained auxiliary head's own read (ADD174 AM4 section 5)

Status: built, tested, NOT frozen (the coordinator freezes the note). Tier T0. Evidence class of every number below: MEASURED (ours).

## Inputs
* Unstripped checkpoint (heads present): `C:/Users/Admin/v8proof_runs/AXRK_s<b>/train/ckpt_last.pt`; its sha256 must equal the run record's pod-verified `ckpt_sha256` (AXRK_s0 3ce25e1a..., AXRK_s1 per its RUN_RECORD). The heads are `wm.aux_heads.<l-1>.{weight,bias}`, Linear(128, 3); output 1 = gap / 30.
* Stripped checkpoint (the i1 export, A3's input): `.../stripped/ckpt_stripped.pt`, loaded through the pinned reader tree (`wua_extract.load`, readers sha-asserted: wua_extract 039181c1, wua_imag 1d2dd802, wua_a1 3ca2befb, wua_labels 1523d7c8). Every non-head tensor of the two checkpoints is checked bit-equal (i1, 276 tensors, both bases) before any read, so the states are the trained model's.
* Eval-141 cache (A3's), near labels `C:/Users/Admin/v8proof_reads/near_labels/near/WUA_LABELS.npz` (`wua_near.py` output, kB2 = 2,520 near gap frames). Labels are privileged and only score; the model input is vision tokens.
* AXRK4 later: add `AXRK4_s0/1` (pseudo seeds 9013/9014 already in `PSEUDO`) and pull `train/ckpt_last.pt` + `stripped/ckpt_stripped.pt` + `RUN_RECORD.json` to `C:/Users/Admin/v8proof_runs/AXRK4_s<b>/` as for AXRK.

## Estimator
Imagined states = ADD155's `wua_extract.rollouts` unchanged (context 1, logged actions, condition `base`, anchors 10, 12, ..), only the offset conditions dropped. Cells: L1 k10 and L2 k5 (both h = 2.0 s). Target frame = anchor + k x stride; kept rows = A3's near cell (finite state, target frame present, lead gap in [0, 30) m). Prediction = 30 x head output 1 (metres). R^2 = 1 - SSE / SST about the cell's label mean. Interval = clip-cluster bootstrap, B 2,000, the ratio form with the weighted mean inside SST, weights = `wua_a1.boot_w(141)` (multinomial over clips, rng seed 0; a test asserts equality). The head IMAGINES at a base when the lower bound is > 0 at BOTH cells; the card's rule needs both bases.
Beside (decide nothing): head R^2 on the encoded start state (copy), paired imag-minus-copy delta with the same draws, Pearson r, A3 ridge oracle R^2 and skill.

## Controls (each has a deliberate-regression arm in `test_headread.py`, all passing: 14 passed)
* (a) head on ENCODED true-future states: point R^2 > 0. Regression arm: encoded states shuffled across rows reads red.
* (b) shuffled-label null (labels permuted across cell rows, clip membership kept, same estimator, plus 200 permutations). Pass = lower bound <= 0 (no positive from noise). NOTE: the card's literal "interval contains 0" cannot hold for a head with prediction variance, since the null R^2 is about -(var p + bias^2) / var y; the real reads give intervals entirely below 0 (record carries `interval_contains_0` false and the permutation maximum). Regression arm: unshuffled labels give lower bound > 0 and read red.
* (c) head weights replaced by zeros (bias kept): R^2 <= 0 on every cell. Regression arm: a no-op mutation reads red.
* (d) clip list = A3's near cell: (n, n_clips) equal `RESULT_IMAG_near` for the run (967 rows, 47 clips, both cells, both bases), clip set a subset of the 51 near-label clips, near frames 2,520. Regression arms: n +1, n_clips -1, no A3 record, a dropped clip all read red. Clip-list sha256 in the JSON.

## Readings, AXRK x1 (beside; names nothing)
Files: `out/AXRK_s<b>/HEADREAD_AXRK_s<b>.json`. Head imagined R^2 [95%]: s0 L1 k10 0.297 [0.169, 0.386], L2 k5 0.430 [0.198, 0.577]; s1 L1 k10 0.267 [0.054, 0.411], L2 k5 0.410 [0.216, 0.560]. Lower bounds > 0 at both cells, both bases: the head IMAGINES by the rule. Controls b, c, d, i1 pass on both bases; (a) passes at L1 (0.445, 0.417) and reads not positive at L2 (s0 0.053 [-0.234, 0.263], s1 -0.127 [-0.462, 0.115]): the L2 head does not generalise to held-out ENCODED states, so the L2 imagined reading is not backed by its encoded sanity. Imag minus copy (head on the encoded start state): L1 -0.021 [-0.222, 0.211] and -0.035 [-0.231, 0.155] (no gain over copy, as A3's WORSE-THAN-COPY), L2 +0.453 [0.185, 0.745] and +0.580 [0.322, 0.882].

## Files and sha256
* be63218e5aadc516a7d1859bb667cc42fdeed5914d3350fdd74ebcbcd50800c7  headread.py
* 9b2e92be3c63068ec159f491b50e81cfb92271e93763d4f01526b207c8d44c43  test_headread.py
* 827ba7cc7804b927013cd0636ce29222fe2a035845b50f542c71df351babf345  out/AXRK_s0/states.npz
* d67575b7c1c5176cbcc5ee94b3ff378a5002e43570d3f8d6076558a8fd25e182  out/AXRK_s1/states.npz
* b3523b673928b5cc84098d0dc1d3f8512abd08ace8aef39beee6b98589e67c3d  out/AXRK_s0/HEADREAD_AXRK_s0.json
* 4b9e1784778cc7540eb38acb2c25b75f1c62da39fc633e72e9d4ad2aac085399  out/AXRK_s1/HEADREAD_AXRK_s1.json
