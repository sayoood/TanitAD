#!/usr/bin/env bash
# run_assemble_a157.sh -- the ADD157 assemble step, CPU only. Run AFTER A157_READS_DONE.txt (reads) and ZZA157-DONE (drive_a157.out) both exist. Writes new files only.
#   1. read_acfam_a157.py   four families, bar 3 (q3 engine + strategic engine), pulled dumps C:/Users/Admin/v8proof_reads_a157/fam/pull
#   2. headway_read_r2.py   headway / time-gap pairs, beside (decides nothing)
#   3. assemble_a157.py     bars 1-5, controls, names, interaction -> RESULT_A157.json + VERDICT_A157.md
set -u
V=/f/TanitAD-scratch/v8proof; RH10=$V/rhacc10k; R=C:/Users/Admin/v8proof_reads_a157; VW=F:/TanitAD-scratch/v8proof
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
export HEADWAY_Q3DIR=$V/spatial/q3 HIERREP_STAGEB=$V/pod/stageB TANITEVAL_ROOT=$RH10/tree/taniteval HEADWAY_JOIN=$RH10/pins/join_eval141.npz HEADWAY_BANK=$V/res/cache/frames.npz CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
mkdir -p $R/fam/read
cd $V/anticopy/read2 || exit 1
$PY -I -B read_acfam_a157.py --pull $R/fam/pull --out $R/fam/read/acfam_a157 > $R/fam/read/acfam_a157.log 2>&1; echo "step1 rc $?"
cd $V/headway && $PY -I -B headway_read_r2.py read --t1-root $R/fam/pull --pairs AC_C1R1:AC_C0R1,AC_C1R0:AC_C0R0,AC_C0R1:AC_C0R0 --seeds 0,1 --spread-arm AC_C0R0 --spread-seeds 0,1 --out-dir $R/fam/read/hw_a157 > $R/fam/read/hw_a157.log 2>&1; echo "step2 rc $?"
cd $V/anticopy/read2 && A157_READ_DIR=$R $PY -I -B assemble_a157.py; echo "step3 rc $?"
echo "ZZASSEMBLE-A157-DONE $(date -u +%FT%TZ)"
