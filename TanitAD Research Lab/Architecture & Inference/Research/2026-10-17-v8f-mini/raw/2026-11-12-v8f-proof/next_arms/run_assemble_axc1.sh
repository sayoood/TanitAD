#!/usr/bin/env bash
# run_assemble_axc1.sh -- the AXC1 assemble step (ADD177), CPU only. Run AFTER AXC1_READS_DONE.txt, headread/HEADREAD_AXC1.done (and HEADREAD_AXC1_CTX3.done) and ZZAXC1-DONE (drive_axc1.out) all exist. Writes new files only.
# Pattern of run_assemble_axrk4.sh; pairs AXC1-CTL (deciding), AXC1-RKHI, AXC1-AXRK4 (form at equal dose) and AXC1-AXRK (form plus dose) beside; floors from the same CTLb and CTL runs (hw_floor2 reused unchanged).
set -u
V=/f/TanitAD-scratch/v8proof; RH10=$V/rhacc10k; R=C:/Users/Admin/v8proof_reads; VW=F:/TanitAD-scratch/v8proof
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
export HEADWAY_Q3DIR=$V/spatial/q3 HIERREP_STAGEB=$V/pod/stageB TANITEVAL_ROOT=$RH10/tree/taniteval HEADWAY_JOIN=$RH10/pins/join_eval141.npz HEADWAY_BANK=$V/res/cache/frames.npz CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
cd $V/anticopy/read2 || exit 1
$PY -I -B assemble_reads_axc1.py --arm AXC1 --ref RKHI --dose-ref AXRK4 --dose-ref2 AXRK; echo "step1 rc $?"
$PY -I -B read_acfam_axc1.py --arm AXC1 --dose-ref AXRK4,AXRK --pull $R/fam/pull --out $R/fam/read/acfam_axc1 > $R/fam/read/acfam_axc1.log 2>&1; echo "step2 rc $?"
cd $V/headway && $PY -I -B headway_read_r2.py read --t1-root $R/fam/pull --pairs AC_AXC1:AC_CTL,AC_AXC1:AC_RKHI,AC_AXC1:AC_AXRK4,AC_AXC1:AC_AXRK --seeds 0,1 --spread-arm AC_CTL --spread-seeds 0,1 --out-dir $R/fam/read/hw_axc1 > $R/fam/read/hw_axc1.log 2>&1; echo "step3 rc $?"
cd $V/anticopy/b2fam/read && $PY -I -B assemble_acfam_axc1.py --arm AXC1 --dose-ref AXRK4,AXRK; echo "step4 rc $?"
cd $V/next_arms/headread && $PY -I -B summarise_headread_axc1.py --arm AXC1 --dose-ref AXRK4 --dose-ref2 AXRK --a3 $R/READ_A3A4_AXC1.json; echo "step5 rc $?"
echo "ZZASSEMBLE-AXC1-DONE $(date -u +%FT%TZ)"
