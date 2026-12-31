#!/bin/bash
# run_full.sh -- dev box, MM 2026-12-03: the L7-NS-1 Stage A full read (PREREG ec60e387 + AMENDMENT-1, landed 3efaa9e4 before any q).
#   Fans + scores = the banked E-NS-HEAD ones (Q2 proves the tapped roll's fans equal them bit-exact); q + Q1/Q2 records = the pull.
set -u
K=E:/Projects/TanitAD-artifacts/mm/x2pod/l7ns1_build
D=E:/Projects/TanitAD-artifacts/mm/x2pod/fanhead_out/workspace/r8ns/nt/x2x3/fanhead
P=E:/Projects/TanitAD-artifacts/mm/x2pod/l7ns1_out/workspace/r8ns/nt/x2x3/l7ns1
O=$K/out
mkdir -p $O
cd $K
echo "run_full start $(date -u +%FT%TZ)"
C:/Users/Admin/venvs/tanitad/Scripts/python.exe code/l7ns1_rerank.py --fan-s0 $D/roll_fh12478/bridge/fan_R8_LEGAL.npz \
  --fan-s1 $D/roll_fh12478/bridge/fan_R8_LEGAL_s1.npz --q-s0 $P/roll_l7q12478/bridge/q_R8_LEGAL.npz --q-s1 $P/roll_l7q12478/bridge/q_R8_LEGAL_s1.npz \
  --scores-s0 $D/scores_s0 --scores-s1 $D/scores_s1 --tokens-json E:/Projects/TanitAD-artifacts/mm/x2pod/l7ns0_build/inputs/NAVTRAIN_SAMPLE_TOKENS.json \
  --navsim-ci E:/Projects/TanitAD/taniteval/adapters/navsim_ci.py --banked-verdict $D/verdict/FANHEAD_VERDICT.json \
  --q1-json $P/Q1.json --q2-json $P/Q2.json --l7ns0-picks E:/Projects/TanitAD-artifacts/mm/x2pod/l7ns0_build/out \
  --prereg $K/PREREG_L7NS1_QRERANK.md --amendment $K/PREREG_L7NS1_QRERANK.AMENDMENT-1.md --out $O > $O/run.log 2>&1
echo "run_full rc=$? $(date -u +%FT%TZ)"
cat $O/read.out
