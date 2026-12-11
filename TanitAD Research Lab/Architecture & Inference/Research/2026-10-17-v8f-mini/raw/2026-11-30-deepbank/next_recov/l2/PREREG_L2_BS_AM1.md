# PREREG_L2_BS amendment 1: one test pin, new tree manifest (MM, frozen 2026-12-10, before any B-s data)

Amends `next_recov/l2/PREREG_L2_BS.md` (sha256 da9f8c0d...). Written before any B-s smoke, training, rollout, replay or statistic:
no B-s arm exists, no launch token was minted, no GPU step ran.

## What happened (MEASURED)
G-SUITE (R6) on tree_bs against tree_l2b's own result read ONE confirmed regression (`kit12/records/gsuite_bs.json`, 19:39Z;
16,005 tests on tree_bs, 15,994 on tree_l2b; the other candidate cleared on a lone re-run on both trees):
`tests.test_v8f_t2bank::test_reachability_from_the_caller_source` fails on tree_bs and passes on tree_l2b, also when re-run alone.
The test pins the trainer's caller line verbatim, `bad = declared_vs_built(a, cfg, model, opt, info, enc, ego, lr_at, dag, comp,
rcv, t2b)`; the B-s patch appends `, asup` to that call (`tree_bs/stack/scripts/v8f_mini_train.py:3809`). The t2-bank lever is
still passed and still checked (`bad += bad_t2bank(a, t2b, data_info)` is unchanged); only the literal text moved. The launch gate
refused, as it must, and nothing launched.

## The change
* `tree_bs/stack/tests/test_v8f_t2bank.py`: the one assertion now pins the same call by regex,
  `^\s+bad = declared_vs_built\(a, cfg, model, opt, info, enc, ego, lr_at, dag, comp, rcv, t2b(, asup)?\)$` (multiline), with the
  `bad_t2bank` line kept as is. sha256 `8df3250002323640...` (tree_l2b, unchanged) -> `cce01ef38e51c524...` (tree_bs).
  MEASURED: the pattern matches the tree_bs trainer and the tree_l2b trainer, and does NOT match a trainer whose call drops t2b or
  adds an extra argument (`C:/Users/Admin/deepbank/mm_am1_check/check_t2b_pin.py`, PIN CHECK OK); the file passes on tree_bs, 11 passed.
* So tree_bs differs from tree_l2b in three files, not two. Its manifest sha256 changes from `d5ed2cac2f80d891...` to
  `b9ea204628c3ad5717d477239295115efafc8c1cecb9c52138400e7aae72f525` (`kit12/records/TREE_OK_BS.json`, `bs_tree.py` OK).
* Unchanged: the trainer (`53c953b997a66052...`), the new test (`9be49cfa13de59a6...`), the model file (`976803aeb83fd895...`), the
  argv of both arms, W 1.0, K swap, every name, bar, control and estimator of PREREG_L2_BS.

## Consequences (all before data)
* Every place that names the tree manifest now names `b9ea2046`: the kit's records gate, the checker's commit string
  `TREE_BS@b9ea2046+along_sup_BS`, the dry mint, the kit tests; G-EVAL and G-CKPT are re-run on the new tree; G-SUITE re-runs
  `test_v8f_t2bank.py` alone on tree_bs (the only changed test file; the other 771 junit files are of a tree that differs only in
  this file) and the comparison is redone. The old junit of that file is kept in `deepbank/bs_suite/new_before_am1/`.
* The read's P0 checks this file's sha256 (`PREREG_L2_BS_AM1.sha256`) beside the base prereg's.
* Where PREREG_L2_BS says "manifest `d5ed2cac2f80d891...`", read `b9ea2046...`.
