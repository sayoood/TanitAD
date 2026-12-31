#!/usr/bin/env bash
# run_assemble_a186.sh -- the ADD186 assemble step, CPU only. Run AFTER A186_READS_DONE.txt (reads) and ZZA186-DONE (drive_a186_fam.out) both exist. Writes new files only (the ADD185 folders are read, never written).
#   0. copy ADD185's control dump folders AC_C0R0B_s0 and AC_C0R0Bb_s0 into this card's pull folder and verify each copy against the box-2 hash list ADD185's card verified (never edits the source folder)
#   1. read_acfam_a186.py     four families, bar 3 (q3 engine + strategic engine), pulled dumps C:/Users/Admin/v8proof_reads_a186/fam/pull
#   2. build_hw2root_a186.py + headway_read_r2.py   the TWO-SEED headway / time-gap read, beside (decides nothing): renamed copies AC_CTRB_s0/_s1 = C0R0B_s0 / C0R0Bb_s0, AC_V2EX_s0/_s1 = V2E_s0 / V2Eb_s0, AC_V2FX_s0/_s1 = V2F_s0 / V2Fb_s0;
#        read --pairs AC_V2EX:AC_CTRB,AC_V2FX:AC_CTRB --seeds 0,1 --spread-arm AC_CTRB --spread-seeds 0,1 (arm seeds {0, 100} against control seeds {0, 100}, spread from the two controls)
#   2b. adam_sat_a186.py      mechanism prediction read (beside, decides no name): C:/Users/Admin/v8proof_reads_a186/beside/ADAM_SAT_A186.json
#   3. assemble_a186.py       bars 1-5, controls, per-dose names, card name -> RESULT_A186.json, VERDICT_A186.md. The headway line reads "read" ONLY when the headway file's controls.ALL_PASS is true.
# The kit root is ONE variable: A186_KIT (default /f/TanitAD-scratch/v8proof); with a copy of the kit on C: set A186_KIT=/c/<folder> and A186_KIT_WIN=C:/<folder>.
set -u
V=${A186_KIT:-/f/TanitAD-scratch/v8proof}; VW=${A186_KIT_WIN:-F:/TanitAD-scratch/v8proof}; RH10=$V/rhacc10k; R=C:/Users/Admin/v8proof_reads_a186; A185=C:/Users/Admin/v8proof_reads_a185b2
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; HK=$V/rulefc/hk
export A186_KIT=$VW HEADWAY_Q3DIR=$V/spatial/q3 HIERREP_STAGEB=$V/pod/stageB TANITEVAL_ROOT=$RH10/tree/taniteval HEADWAY_JOIN=$RH10/pins/join_eval141.npz HEADWAY_BANK=$V/res/cache/frames.npz CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
mkdir -p $R/fam/read $R/fam/pull
for a in AC_C0R0B_s0 AC_C0R0Bb_s0; do
  if [ ! -e $R/fam/pull/$a ]; then
    df=$(df -k /c | awk 'NR==2{print int($4/1048576)}'); [ "$df" -ge 1 ] || { echo "C: free ${df} GB, stop"; exit 2; }
    cp -r $A185/fam/pull/$a $R/fam/pull/$a && cp $A185/fam/pull/$a.box2sha.txt $R/fam/pull/$a.box2sha.txt || { echo "copy $a failed"; exit 2; }
  fi
  v=$($PY -I -B $HK/verify_pull.py $R/fam/pull/$a.box2sha.txt $R/fam/pull/$a); echo "step0 $a $v"
  case "$v" in VERIFY-OK*) ;; *) echo "step0 verify failed for $a"; exit 2 ;; esac
done
cd $V/anticopy/read2 || exit 1
$PY -I -B read_acfam_a186.py --pull $R/fam/pull --out $R/fam/read/acfam_a186 > $R/fam/read/acfam_a186.log 2>&1; echo "step1 rc $?"
$PY -I -B $V/anticopy/read2/build_hw2root_a186.py --a185-pull $A185/fam/pull --new-pull $R/fam/pull --dest $R/fam/hw2root > $R/fam/read/hw2root_a186.log 2>&1; echo "step2a rc $?"
cd $V/headway && $PY -I -B headway_read_r2.py read --t1-root $R/fam/hw2root --pairs AC_V2EX:AC_CTRB,AC_V2FX:AC_CTRB --seeds 0,1 --spread-arm AC_CTRB --spread-seeds 0,1 --out-dir $R/fam/read/hw2_a186 > $R/fam/read/hw2_a186.log 2>&1; echo "step2b rc $?"
mkdir -p $R/beside; $PY -I -B $V/next_arms/adam_sat_a186.py --out $R/beside/ADAM_SAT_A186.json > $R/beside/adam_sat_a186.log 2>&1; echo "step2c adam_sat_a186 rc $?"          # a failed read leaves the file absent and the mechanism line prints NOT READ
cd $V/anticopy/read2 && A186_READ_DIR=$R $PY -I -B assemble_a186.py; echo "step3 rc $?"
echo "ZZASSEMBLE-A186-DONE $(date -u +%FT%TZ)"
