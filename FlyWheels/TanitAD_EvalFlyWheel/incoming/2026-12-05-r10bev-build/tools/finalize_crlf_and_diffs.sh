#!/bin/bash
# idempotent: CRLF for package .py files (repo convention), copy tests to package/tests, regenerate diffs of the 4 changed files
W=C:/Users/Admin/r10bev_work; P=$W/package
for f in $(find $P/code/stack $P/tools -name "*.py"); do sed -i 's/\r$//; s/$/\r/' "$f"; done
mkdir -p $P/tests; cp $P/code/stack/tests/test_r10_bevsem.py $P/code/stack/tests/test_r10_bevsem_labels.py $P/code/stack/tests/test_r10_bev_gate.py $P/tests/
mkdir -p $P/code/diffs
for f in scripts/refc_v3_train.py scripts/launch_gate.py tanitad/eval/refcv7_loader.py; do diff -u --label a/stack/$f --label b/stack/$f $W/tree0/stack/$f $P/code/stack/$f > $P/code/diffs/$(echo $f | tr '/' '_').diff; done
diff -u --label a/stack/tests/test_declared_vs_built.py --label b/stack/tests/test_declared_vs_built.py $W/tree0/stack/tests/test_declared_vs_built.py $P/code/stack/tests/test_declared_vs_built.py > $P/code/diffs/tests_test_declared_vs_built.py.diff
wc -l $P/code/diffs/*
