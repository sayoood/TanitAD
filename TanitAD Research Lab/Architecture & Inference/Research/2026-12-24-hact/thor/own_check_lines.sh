#!/bin/bash
# puts the raw lines of the checks before the seal of card H-HACT2-17 into one file
cd /home/nvidia/hact/q; g() { grep -v "Warn\|print(" "$@"; }
echo "== collapse check, processor, 720 real scenes, 64 unseen ones, batch 8, from the parent's weights (own_collapse.py)"; g -h "ZZEVAL\|ZZSPACE \|s/step" s_tied.out s60_shared.out s60_tied4.out 2>/dev/null || cat s_tied.out s60_shared.out s60_tied4.out | grep "ZZEVAL\|ZZSPACE \|s/step"
echo "== pull on the shared layers at the start (own_collapse.py with SHARE=1)"; grep -h ZZSHARE arms.out
echo "== scenes per step (own_scenes_per_step.py)"; cat cnt2.out
echo "== launch check ahead of time (own_rehearsal.py)"; grep -h "as declared\|^planted\|G-LIVE\|G-EVAL\|G-CKPT\|G-HYG" dry_*.out | cut -c1-600
echo "== planted faults (own_faults.py)"; cat mut.out
echo "== the judges on made-up cases (own_read_check.py, own_spaces_check.py)"; cat judge1.out judge2.out
echo "== the reads end to end, stand-in encoder, untrained spaces: B and C must fail (own_reads_check.py)"; grep -h "^ZZ" reads_T.out reads_J.out
echo "== tests"; cat t16.out t17.out | cut -c1-200
