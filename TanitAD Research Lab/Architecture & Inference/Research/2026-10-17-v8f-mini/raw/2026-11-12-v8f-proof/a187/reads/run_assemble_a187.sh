#!/usr/bin/env bash
# run_assemble_a187.sh -- the ADD187 assemble step, CPU only. Run AFTER A187_READS_DONE.txt (reads) and ZZA187-DONE (drive_a187_fam.out) both exist. Writes new files only (the ADD186 and ADD185 folders are read, never written).
#   0. copy ADD186's dump folders AC_V2F_s0, AC_V2Fb_s0 and the controls AC_C0R0B_s0, AC_C0R0Bb_s0 (all four live in ADD186's pull folder) into this card's pull folder and verify each copy against the box-2 hash list the earlier card verified (never edits the source folder)
#   1. build_hw3root_a187.py  renamed copies for the three-seed reads: AC_CTRB_s0/_s1/_s2 = C0R0B_s0 / C0R0Bb_s0 / C0R0Bc_s0, AC_V2FX_s0/_s1/_s2 = V2F_s0 / V2Fb_s0 / V2Fc_s0 (fine-tune seeds 0, 100, 200)
#   2. read_acfam_a187.py     four families, bar 3 on the three own-seed pairs, the three control pairs (cost floor), the pooled read over the three pairs (beside); pulled dumps C:/Users/Admin/v8proof_reads_a187/fam/pull
#   3. headway_read_r2.py     the THREE-SEED headway / time-gap read, beside (decides nothing): read --pairs AC_V2FX:AC_CTRB --seeds 0,1,2 --spread-arm AC_CTRB --spread-seeds 0,1,2 (arm seeds {0, 100, 200} against control seeds {0, 100, 200}, spread from the three controls)
#   4. assemble_a187.py       bars 1-5, controls, the seven card names -> RESULT_A187.json, VERDICT_A187.md. The headway line reads "read" ONLY when the headway file's controls.ALL_PASS is true.
#   5. own temp: the renamed copies (fam/hw3root) and the copies of ADD186's four dump folders (their sources, ADD186's pull folder, are checked to exist first) are deleted by literal path; each deletion is logged in DELETIONS_A187.log. The pulled dumps of THIS card's two runs are never deleted (their box-2 copies are gone).
# The kit root is ONE variable: A187_KIT (default /f/TanitAD-scratch/v8proof); with a copy of the kit on C: set A187_KIT=/c/<folder> and A187_KIT_WIN=C:/<folder>.
set -u
V=${A187_KIT:-/f/TanitAD-scratch/v8proof}; VW=${A187_KIT_WIN:-F:/TanitAD-scratch/v8proof}; RH10=$V/rhacc10k; R=C:/Users/Admin/v8proof_reads_a187; A186=C:/Users/Admin/v8proof_reads_a186
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; HK=$V/rulefc/hk
export A187_KIT=$VW HEADWAY_Q3DIR=$V/spatial/q3 HIERREP_STAGEB=$V/pod/stageB TANITEVAL_ROOT=$RH10/tree/taniteval HEADWAY_JOIN=$RH10/pins/join_eval141.npz HEADWAY_BANK=$V/res/cache/frames.npz CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
mkdir -p $R/fam/read $R/fam/pull
PARENT_DUMPS="AC_C0R0B_s0 AC_C0R0Bb_s0 AC_V2F_s0 AC_V2Fb_s0"
for a in $PARENT_DUMPS; do
  if [ ! -e $R/fam/pull/$a ]; then
    df=$(df -k /c | awk 'NR==2{print int($4/1048576)}'); [ "$df" -ge 1 ] || { echo "C: free ${df} GB, stop"; exit 2; }
    cp -r $A186/fam/pull/$a $R/fam/pull/$a && cp $A186/fam/pull/$a.box2sha.txt $R/fam/pull/$a.box2sha.txt || { echo "copy $a failed"; exit 2; }
  fi
  v=$($PY -I -B $HK/verify_pull.py $R/fam/pull/$a.box2sha.txt $R/fam/pull/$a); echo "step0 $a $v"
  case "$v" in VERIFY-OK*) ;; *) echo "step0 verify failed for $a"; exit 2 ;; esac
done
for a in AC_C0R0Bc_s0 AC_V2Fc_s0; do
  [ -e $R/fam/pull/$a ] && [ -e $R/fam/pull/$a.box2sha.txt ] || { echo "this card's pulled dump $a missing"; exit 2; }
done
$PY -I -B $V/anticopy/read2/build_hw3root_a187.py --pull $R/fam/pull --dest $R/fam/hw3root > $R/fam/read/hw3root_a187.log 2>&1; echo "step1 rc $?"
cd $V/anticopy/read2 || exit 1
$PY -I -B read_acfam_a187.py --pull $R/fam/pull --pooled-root $R/fam/hw3root --out $R/fam/read/acfam_a187 > $R/fam/read/acfam_a187.log 2>&1; echo "step2 rc $?"
cd $V/headway && $PY -I -B headway_read_r2.py read --t1-root $R/fam/hw3root --pairs AC_V2FX:AC_CTRB --seeds 0,1,2 --spread-arm AC_CTRB --spread-seeds 0,1,2 --out-dir $R/fam/read/hw3_a187 > $R/fam/read/hw3_a187.log 2>&1; echo "step3 rc $?"
cd $V/anticopy/read2 && A187_READ_DIR=$R $PY -I -B assemble_a187.py; rc=$?; echo "step4 rc $rc"
if [ $rc -eq 0 ] && [ -s $R/RESULT_A187.json ]; then
  DEL=$R/DELETIONS_A187.log
  for d in fam/hw3root $(for a in $PARENT_DUMPS; do echo fam/pull/$a; done); do
    p=$R/$d; src=$A186/$d
    case "$d" in fam/pull/*) [ -e "$A186/$d" ] || { echo "step5 keep $p (source $A186/$d absent)"; continue; } ;; esac
    [ -e "$p" ] || continue
    sz=$(du -sk "$p" | cut -f1); rm -rf "${p:?}" && echo "$(date -u +%FT%TZ) deleted $p ${sz} KB (own temp, re-creatable from ADD186's pull folder)" >> $DEL
  done
  echo "step5 own temp swept (see $DEL)"
fi
echo "ZZASSEMBLE-A187-DONE $(date -u +%FT%TZ)"
