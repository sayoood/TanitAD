#!/usr/bin/env bash
# run_assemble_a188.sh -- the ADD188 assemble step, CPU only. Run AFTER A188_READS_DONE.txt (reads) and ZZA188-DONE (drive_a188_fam.out) both exist. Writes new files only (the ADD185 and ADD186 folders are read, never written).
#   0. copy ADD185's control dump folders AC_C0R0B_s0 and AC_C0R0Bb_s0 (both live in ADD186's pull folder) into this card's pull folder and verify each copy against the box-2 hash list the earlier card verified (never edits the source folder)
#   1. build_hw2root_a188.py  renamed copies for the two-seed headway read: AC_CTRB_s0/_s1 = C0R0Bb_s0 / C0R0Bc_s0, AC_R1XX_s0/_s1 = C0R1Bb_s0 / C0R1Bc_s0 (fine-tune seeds 100, 200)
#   2. read_acfam_a188.py     four families (bar 4): the two own-seed pairs, the three control pairs (single-seed cost floor)
#   3. headway_read_r2.py     the TWO-seed headway / time-gap read, beside (decides nothing): --pairs AC_R1XX:AC_CTRB --seeds 0,1 --spread-arm AC_CTRB --spread-seeds 0,1
#   4. assemble_a188.py       bars 1-5 (paired per-anchor reader), controls, the five card names -> RESULT_A188.json, VERDICT_A188.md. The headway line reads "read" ONLY when the headway file's controls.ALL_PASS is true.
#   5. own temp: the renamed copies (fam/hw2root) and the copies of ADD185's two dump folders (their sources, ADD186's pull folder, are checked to exist first) are deleted by literal path; each deletion is logged in DELETIONS_A188.log. The pulled dumps of THIS card are never deleted.
# The kit root is ONE variable: A188_KIT (default /f/TanitAD-scratch/v8proof); with a copy of the kit on C: set A188_KIT=/c/<folder> and A188_KIT_WIN=C:/<folder>.
set -u
V=${A188_KIT:-/f/TanitAD-scratch/v8proof}; VW=${A188_KIT_WIN:-F:/TanitAD-scratch/v8proof}; RH10=$V/rhacc10k; R=C:/Users/Admin/v8proof_reads_a188; A186=C:/Users/Admin/v8proof_reads_a186
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; HK=$V/rulefc/hk
export A188_KIT=$VW HEADWAY_Q3DIR=$V/spatial/q3 HIERREP_STAGEB=$V/pod/stageB TANITEVAL_ROOT=$RH10/tree/taniteval HEADWAY_JOIN=$RH10/pins/join_eval141.npz HEADWAY_BANK=$V/res/cache/frames.npz CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
mkdir -p $R/fam/read $R/fam/pull
PARENT_DUMPS="AC_C0R0B_s0 AC_C0R0Bb_s0"
for a in $PARENT_DUMPS; do
  if [ ! -e $R/fam/pull/$a ]; then
    df=$(df -k /c | awk 'NR==2{print int($4/1048576)}'); [ "$df" -ge 1 ] || { echo "C: free ${df} GB, stop"; exit 2; }
    cp -r $A186/fam/pull/$a $R/fam/pull/$a && cp $A186/fam/pull/$a.box2sha.txt $R/fam/pull/$a.box2sha.txt || { echo "copy $a failed"; exit 2; }
  fi
  v=$($PY -I -B $HK/verify_pull.py $R/fam/pull/$a.box2sha.txt $R/fam/pull/$a); echo "step0 $a $v"
  case "$v" in VERIFY-OK*) ;; *) echo "step0 verify failed for $a"; exit 2 ;; esac
done
for a in AC_C0R0Bc_s0 AC_C0R1Bb_s0 AC_C0R1Bc_s0; do
  [ -e $R/fam/pull/$a ] && [ -e $R/fam/pull/$a.box2sha.txt ] || { echo "this card's pulled dump $a missing"; exit 2; }
done
$PY -I -B $V/anticopy/read2/build_hw2root_a188.py --pull $R/fam/pull --dest $R/fam/hw2root > $R/fam/read/hw2root_a188.log 2>&1; echo "step1 rc $?"
cd $V/anticopy/read2 || exit 1
$PY -I -B read_acfam_a188.py --pull $R/fam/pull --out $R/fam/read/acfam_a188 > $R/fam/read/acfam_a188.log 2>&1; echo "step2 rc $?"
cd $V/headway && $PY -I -B headway_read_r2.py read --t1-root $R/fam/hw2root --pairs AC_R1XX:AC_CTRB --seeds 0,1 --spread-arm AC_CTRB --spread-seeds 0,1 --out-dir $R/fam/read/hw2_a188 > $R/fam/read/hw2_a188.log 2>&1; echo "step3 rc $?"
cd $V/anticopy/read2 && A188_READ_DIR=$R $PY -I -B assemble_a188.py; rc=$?; echo "step4 rc $rc"
if [ $rc -eq 0 ] && [ -s $R/RESULT_A188.json ]; then
  DEL=$R/DELETIONS_A188.log
  for d in fam/hw2root $(for a in $PARENT_DUMPS; do echo fam/pull/$a; done); do
    p=$R/$d
    case "$d" in fam/pull/*) [ -e "$A186/$d" ] || { echo "step5 keep $p (source $A186/$d absent)"; continue; } ;; esac
    [ -e "$p" ] || continue
    sz=$(du -sk "$p" | cut -f1); rm -rf "${p:?}" && echo "$(date -u +%FT%TZ) deleted $p ${sz} KB (own temp, re-creatable from ADD186's pull folder)" >> $DEL
  done
  echo "step5 own temp swept (see $DEL)"
fi
echo "ZZASSEMBLE-A188-DONE $(date -u +%FT%TZ)"
