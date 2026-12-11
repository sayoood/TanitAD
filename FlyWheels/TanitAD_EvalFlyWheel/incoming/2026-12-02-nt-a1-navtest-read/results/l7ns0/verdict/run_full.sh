#!/bin/bash
# run_full.sh -- dev box, MM 2026-12-03: the L7-NS-0 Stage A full read (PREREG ddcd7a63 + AMENDMENT-1 landed 2d5e5de8, before this run).
set -u
K=E:/Projects/TanitAD-artifacts/mm/x2pod/l7ns0_build
D=E:/Projects/TanitAD-artifacts/mm/x2pod/fanhead_out/workspace/r8ns/nt/x2x3/fanhead
O=$K/out
mkdir -p $O
cd $K
echo "run_full start $(date -u +%FT%TZ)"
C:/Users/Admin/venvs/tanitad/Scripts/python.exe code/l7ns0_rerank.py --fan-s0 $D/roll_fh12478/bridge/fan_R8_LEGAL.npz \
  --fan-s1 $D/roll_fh12478/bridge/fan_R8_LEGAL_s1.npz --scores-s0 $D/scores_s0 --scores-s1 $D/scores_s1 \
  --tokens-json $K/inputs/NAVTRAIN_SAMPLE_TOKENS.json --navsim-ci E:/Projects/TanitAD/taniteval/adapters/navsim_ci.py \
  --banked-verdict $D/verdict/FANHEAD_VERDICT.json --amendment $K/PREREG_L7NS0_RERANK.AMENDMENT-1.md --out $O > $O/run.log 2>&1
echo "run_full rc=$? $(date -u +%FT%TZ)"
cat $O/read.out
