#!/usr/bin/env bash
# run_assemble_a181.sh -- the ADD181 assemble step, CPU only. Run AFTER A181_READS_DONE.txt (reads) and ZZA181-DONE (drive_a181.out) both exist. Writes new files only.
#   0. copy the reused ADD157 dumps (C0R0_s0, C0R0b_s0) into the ADD181 pull folder and verify each copy against the box-2 hash list ADD157 verified (never edits the ADD157 folder)
#   1. read_acfam_a181.py   four families, bar 3 (q3 engine + strategic engine), pulled dumps C:/Users/Admin/v8proof_reads_a181/fam/pull
#   2. headway_read_r2.py   headway / time-gap pairs, beside (decides nothing)
#   3. assemble_a181.py     bars 1-5, controls, names -> RESULT_A181.json + VERDICT_A181.md
set -u
V=/f/TanitAD-scratch/v8proof; RH10=$V/rhacc10k; R=C:/Users/Admin/v8proof_reads_a181; RP=/c/Users/Admin/v8proof_reads_a157; VW=F:/TanitAD-scratch/v8proof
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; HK=$V/rulefc/hk
export HEADWAY_Q3DIR=$V/spatial/q3 HIERREP_STAGEB=$V/pod/stageB TANITEVAL_ROOT=$RH10/tree/taniteval HEADWAY_JOIN=$RH10/pins/join_eval141.npz HEADWAY_BANK=$V/res/cache/frames.npz CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
mkdir -p $R/fam/read $R/fam/pull
for a in AC_C0R0_s0 AC_C0R0b_s0; do
  if [ ! -e $R/fam/pull/$a ]; then
    df=$(df -k /c | awk 'NR==2{print int($4/1048576)}'); [ "$df" -ge 1 ] || { echo "C: free ${df} GB, stop"; exit 2; }
    cp -r $RP/fam/pull/$a $R/fam/pull/$a && cp $RP/fam/pull/$a.box2sha.txt $R/fam/pull/$a.box2sha.txt || { echo "copy $a failed"; exit 2; }
  fi
  v=$($PY -I -B $HK/verify_pull.py $R/fam/pull/$a.box2sha.txt $R/fam/pull/$a); echo "step0 $a $v"
  case "$v" in VERIFY-OK*) ;; *) echo "step0 verify failed for $a"; exit 2 ;; esac
done
cd $V/anticopy/read2 || exit 1
$PY -I -B read_acfam_a181.py --pull $R/fam/pull --out $R/fam/read/acfam_a181 > $R/fam/read/acfam_a181.log 2>&1; echo "step1 rc $?"
cd $V/headway && $PY -I -B headway_read_r2.py read --t1-root $R/fam/pull --pairs AC_U2M77:AC_C0R0,AC_U2D3:AC_C0R0 --seeds 0 --spread-arm AC_C0R0 --spread-seeds 0 --out-dir $R/fam/read/hw_a181 > $R/fam/read/hw_a181.log 2>&1; echo "step2 rc $?"
cd $V/anticopy/read2 && A181_READ_DIR=$R $PY -I -B assemble_a181.py; echo "step3 rc $?"
echo "ZZASSEMBLE-A181-DONE $(date -u +%FT%TZ)"
