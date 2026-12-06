#!/usr/bin/env bash
# run_assemble_axrk4.sh -- the AXRK4 assemble step, CPU only. Run AFTER AXRK4_READS_DONE.txt, headread/HEADREAD_AXRK4.done and ZZAXRK4-DONE (drive_axrk4.out) all exist. Writes new files only.
set -u
V=/f/TanitAD-scratch/v8proof; RH10=$V/rhacc10k; R=C:/Users/Admin/v8proof_reads; VW=F:/TanitAD-scratch/v8proof
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
export HEADWAY_Q3DIR=$V/spatial/q3 HIERREP_STAGEB=$V/pod/stageB TANITEVAL_ROOT=$RH10/tree/taniteval HEADWAY_JOIN=$RH10/pins/join_eval141.npz HEADWAY_BANK=$V/res/cache/frames.npz CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
cd $V/anticopy/read2 || exit 1
$PY -I -B assemble_reads_axrk4.py --arm AXRK4 --ref RKHI --dose-ref AXRK; echo "step1 rc $?"
$PY -I -B read_acfam_axrk4.py --arm AXRK4 --dose-ref AXRK --pull $R/fam/pull --out $R/fam/read/acfam_axrk4 > $R/fam/read/acfam_axrk4.log 2>&1; echo "step2 rc $?"
cd $V/headway && $PY -I -B headway_read_r2.py read --t1-root $R/fam/pull --pairs AC_AXRK4:AC_CTL,AC_AXRK4:AC_RKHI,AC_AXRK4:AC_AXRK --seeds 0,1 --spread-arm AC_CTL --spread-seeds 0,1 --out-dir $R/fam/read/hw_axrk4 > $R/fam/read/hw_axrk4.log 2>&1; echo "step3 rc $?"
cd $V/anticopy/b2fam/read && $PY -I -B assemble_acfam_axrk4.py --arm AXRK4 --dose-ref AXRK; echo "step4 rc $?"
cd $V/next_arms/headread && $PY -I -B summarise_headread_axrk4.py --arm AXRK4 --dose-ref AXRK --a3 $R/READ_A3A4_AXRK4.json; echo "step5 rc $?"
echo "ZZASSEMBLE-AXRK4-DONE $(date -u +%FT%TZ)"
