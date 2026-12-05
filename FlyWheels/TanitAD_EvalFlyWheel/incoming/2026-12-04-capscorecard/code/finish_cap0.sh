#!/bin/bash
# finish_cap0.sh -- from a finished pod chain: pull the small results and build CAP0_RESULT.json / CAP0_REPORT.md (dev box, CPU).  Run from C:/Users/Admin/capsc_work.
set -e
P=root@69.30.85.198; O="-i C:/Users/Admin/.ssh/tanitad_pod -P 22056"; D=src/data; mkdir -p $D/labels $D/sample $D/fan
scp -q $O $P:/workspace/capsc/out/cap_labels_navtest.shard0of2.jsonl $P:/workspace/capsc/out/cap_labels_navtest.shard1of2.jsonl $D/labels/
scp -q $O $P:/workspace/capsc/out/cap_labels_sample.shard0of2.jsonl $P:/workspace/capsc/out/cap_labels_sample.shard1of2.jsonl $D/sample/
scp -q $O $P:/workspace/capsc/out/cap_fan_s0.jsonl $P:/workspace/capsc/out/cap_fan_s1.jsonl $D/fan/
scp -q $O $P:/workspace/capsc/out/frame_check.json $P:/workspace/capsc/out/geom_spotcheck.json package/logs/ 2>/dev/null || true
C:/Users/Admin/venvs/tanitad/Scripts/python.exe package/code/run_cap0.py --labels-dir $D/labels --a1-s0 $D/r8nt_a1_R8_LEGAL.csv --a1-s1 $D/r8nt_a1_R8_LEGAL_s1.csv \
  --human src/human/HUMAN_navtest.csv --ade $D/cap_ade.json --out package --x2-verdict src/X2_VERDICT.json \
  --sample-labels-dir $D/sample --fan-s0 $D/fan/cap_fan_s0.jsonl --fan-s1 $D/fan/cap_fan_s1.jsonl
