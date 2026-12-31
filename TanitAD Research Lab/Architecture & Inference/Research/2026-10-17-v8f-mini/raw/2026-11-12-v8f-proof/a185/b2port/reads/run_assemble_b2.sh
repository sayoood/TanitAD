#!/usr/bin/env bash
# run_assemble_b2.sh -- the ADD185 AM2 assemble step, CPU only. Run AFTER A185B2_READS_DONE.txt (reads) and ZZA185B2-DONE (drive_b2.out) both exist. Writes new files only.
#   0. copy the reused POD dumps into the pull folder and verify each copy against the box-2 hash list its card verified (never edits the source folder): ADD157's C0R0_s0 and C0R0b_s0, ADD184's V2T_s0, ADD182's U2D10_s0 (~24 MB each)
#   1. read_acfam_b2.py    four families, bar 3 (q3 engine + strategic engine) + the machine-check pairs, pulled dumps C:/Users/Admin/v8proof_reads_a185b2/fam/pull
#   2. headway_read_r2.py  headway / time-gap pairs, beside (decides nothing)
#   2b. adam_sat_b2.py     mechanism prediction read (beside, decides no name): C:/Users/Admin/v8proof_reads_a185b2/beside/ADAM_SAT_A185B2.json
#   3. assemble_b2.py      bars 1-5, controls, names, machine check -> RESULT_A185B2.json + VERDICT_A185B2.md
set -u
V=/f/TanitAD-scratch/v8proof; RH10=$V/rhacc10k; R=C:/Users/Admin/v8proof_reads_a185b2; RP=/c/Users/Admin/v8proof_reads_a157; R4=/c/Users/Admin/v8proof_reads_a184; R2=/c/Users/Admin/v8proof_reads_a182; VW=F:/TanitAD-scratch/v8proof
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; HK=$V/rulefc/hk
export HEADWAY_Q3DIR=$V/spatial/q3 HIERREP_STAGEB=$V/pod/stageB TANITEVAL_ROOT=$RH10/tree/taniteval HEADWAY_JOIN=$RH10/pins/join_eval141.npz HEADWAY_BANK=$V/res/cache/frames.npz CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
mkdir -p $R/fam/read $R/fam/pull
for a in AC_C0R0_s0 AC_C0R0b_s0 AC_V2T_s0 AC_U2D10_s0; do
  case $a in AC_V2T*) RP=$R4;; AC_U2D10*) RP=$R2;; *) RP=/c/Users/Admin/v8proof_reads_a157;; esac
  if [ ! -e $R/fam/pull/$a ]; then
    df=$(df -k /c | awk 'NR==2{print int($4/1048576)}'); [ "$df" -ge 1 ] || { echo "C: free ${df} GB, stop"; exit 2; }
    cp -r $RP/fam/pull/$a $R/fam/pull/$a && cp $RP/fam/pull/$a.box2sha.txt $R/fam/pull/$a.box2sha.txt || { echo "copy $a failed"; exit 2; }
  fi
  v=$($PY -I -B $HK/verify_pull.py $R/fam/pull/$a.box2sha.txt $R/fam/pull/$a); echo "step0 $a $v"
  case "$v" in VERIFY-OK*) ;; *) echo "step0 verify failed for $a"; exit 2 ;; esac
done
cd $V/anticopy/read2 || exit 1
$PY -I -B read_acfam_b2.py --pull $R/fam/pull --out $R/fam/read/acfam_b2 > $R/fam/read/acfam_b2.log 2>&1; echo "step1 rc $?"
cd $V/headway && $PY -I -B headway_read_r2.py read --t1-root $R/fam/pull --pairs AC_V2DB:AC_C0R0B,AC_V2DBb:AC_C0R0Bb,AC_V2DB:AC_V2TB,AC_C0R0B:AC_C0R0,AC_C0R0Bb:AC_C0R0b,AC_V2TB:AC_V2T,AC_V2DB:AC_U2D10 --seeds 0 --spread-arm AC_C0R0B --spread-seeds 0 --out-dir $R/fam/read/hw_b2 > $R/fam/read/hw_b2.log 2>&1; echo "step2 rc $?"
mkdir -p $R/beside; $PY -I -B $V/next_arms/adam_sat_b2.py --out $R/beside/ADAM_SAT_A185B2.json > $R/beside/adam_sat_b2.log 2>&1; echo "step2b adam_sat_b2 rc $?"          # mechanism prediction read (beside); a failed read leaves the file absent and the -OVER consequences print PENDING-MECHANISM-READ
cd $V/anticopy/read2 && B2_READ_DIR=$R $PY -I -B assemble_b2.py; echo "step3 rc $?"
echo "ZZASSEMBLE-A185B2-DONE $(date -u +%FT%TZ)"
