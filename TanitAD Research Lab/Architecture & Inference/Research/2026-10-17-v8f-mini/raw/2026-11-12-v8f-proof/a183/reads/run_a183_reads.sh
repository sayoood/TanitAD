#!/usr/bin/env bash
# run_a183_reads.sh -- ADD183 reads, CPU only, AFTER drive_a183.sh printed ZZA183-DONE (the four AC_INT/AC_CTLr dumps are in $FAM/pull, sha-verified against box 2, plus the two eval-cache identity files).
#   bash F:/TanitAD-scratch/v8proof/a183/reads/run_a183_reads.sh        (run it as a detached/background job: ~1-2 h CPU, the strategic engine is the long part)
# Steps: (0) combined pull: copy ADD156's AC_CTL_s0, AC_CTL_s1, AC_CTLb_s0 dumps (24 MB each, sha-verified against their own box2sha lists) next to the new dumps
#        (1) read_acfam_a183.py : q3 family cells + STRATEGIC cell, pairs INT-CTLr (primary) / INT-CTL / CTLr-CTL pooled over bases 0,1, floor CTLb-CTL
#        (2) headway_read_r2.py : U, C, F for the three pairs (seeds 0,1) and the floor pair CTLb:CTL (seed 0, spread seeds 0,1 as the ADD156 floor_fix)
#        (3) assemble_a183.py   : names INTW-HELPS / INTW-NO-COST / INTW-COSTS -> $RD/RESULT/{RESULT_A183.json,VERDICT_A183.md}
# Markers on stdout: ZZA183READS-STOP <why> | ZZA183READS-DONE. Never touches the pod, box 2 or the GPU.
set -u
V=/f/TanitAD-scratch/v8proof; RH10=$V/rhacc10k; B=$V/a183/reads; HK=$V/rulefc/hk
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
RD=/c/Users/Admin/v8proof_reads_a183; FAM=$RD/fam; PULL=$FAM/pull; OLD=/c/Users/Admin/v8proof_reads_a176/fam/pull
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
stop() { echo "ZZA183READS-STOP $1 $(ts)"; exit 2; }
export HEADWAY_Q3DIR=$V/spatial/q3 HIERREP_STAGEB=$V/pod/stageB TANITEVAL_ROOT=$RH10/tree/taniteval HEADWAY_JOIN=$RH10/pins/join_eval141.npz HEADWAY_BANK=$V/res/cache/frames.npz CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
for a in AC_INTW_s0 AC_INTW_s1 AC_CTLrW_s0 AC_CTLrW_s1; do [ -f "$PULL/$a/RUN_DONE.json" ] || stop "dump of $a absent in $PULL"; done
for e in E0 E1_s0; do [ -f "$PULL/cache_$e.ADD176_EVAL_CACHE.json" ] || stop "eval-cache identity file cache_$e absent in $PULL"; done
# (0) the banked comparison dumps
for a in AC_INT_s0 AC_INT_s1 AC_CTLr_s0 AC_CTLr_s1 AC_CTL_s0 AC_CTL_s1 AC_CTLb_s0; do
  if [ ! -d "$PULL/$a" ]; then
    cp -r "$OLD/$a" "$PULL/$a" && cp "$OLD/$a.box2sha.txt" "$PULL/$a.box2sha.txt" || stop "copy $a"
  fi
  v=$($PY -I -B $HK/verify_pull.py "$PULL/$a.box2sha.txt" "$PULL/$a"); echo "$(ts) $a $v"; [[ "$v" == VERIFY-OK* ]] || stop "verify $a"
done
mkdir -p $FAM/read $RD/RESULT
# (1)
$PY -I -B $B/read_acfam_a183.py --pull $(cygpath -m $PULL) --out $(cygpath -m $FAM/read/acfam) --seeds 0,1 > $FAM/read/acfam.log 2>&1; echo "$(ts) acfam rc $?"
[ -s $FAM/read/acfam/READ_ACFAM_A183.json ] || stop "READ_ACFAM_A183.json absent (see $FAM/read/acfam.log)"
# (2)
P1="AC_INTW:AC_CTLrW,AC_INTW:AC_INT,AC_CTLrW:AC_CTLr,AC_INTW:AC_CTLr"
cd $V/headway
$PY -I -B headway_read_r2.py read --t1-root $(cygpath -m $PULL) --pairs $P1 --seeds 0,1 --spread-arm AC_CTL --spread-seeds 0,1 --out-dir $(cygpath -m $FAM/read/hw) > $FAM/read/hw.log 2>&1; echo "$(ts) hw rc $?"
$PY -I -B headway_read_r2.py read --t1-root $(cygpath -m $PULL) --pairs AC_CTLb:AC_CTL --seeds 0 --spread-arm AC_CTL --spread-seeds 0,1 --out-dir $(cygpath -m $FAM/read/hw_floor2) > $FAM/read/hw_floor2.log 2>&1; echo "$(ts) hw floor rc $?"
[ -s $FAM/read/hw/RESULT_HEADWAY.json ] && [ -s $FAM/read/hw_floor2/RESULT_HEADWAY.json ] || stop "headway result absent (see $FAM/read/hw.log, hw_floor2.log)"
# (3)
A183_READS=$(cygpath -m $RD) $PY -I -B $B/assemble_a183.py > $RD/RESULT/assemble.out 2>&1; echo "$(ts) assemble rc $?: $(tail -n 2 $RD/RESULT/assemble.out | cut -c1-300)"
[ -s $RD/RESULT/RESULT_A183.json ] || stop "assemble failed (see $RD/RESULT/assemble.out)"
echo "ZZA183READS-DONE $(ts)"
