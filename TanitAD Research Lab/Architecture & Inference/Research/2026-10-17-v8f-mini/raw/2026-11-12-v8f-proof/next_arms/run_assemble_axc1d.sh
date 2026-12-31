#!/usr/bin/env bash
# run_assemble_axc1d.sh -- the AXC1D assemble step (ADD178), CPU only. Run AFTER AXC1D_READS_DONE.txt, headread/HEADREAD_AXC1D.done (and HEADREAD_AXC1D_CTX3.done) and ZZAXC1D-DONE (drive_axc1d.out) all exist. Writes new files only.
# Pattern of run_assemble_axc1.sh; pairs AXC1D-CTL (deciding), AXC1D-RKHI, AXC1D-AXC1 (the depth lever alone) and AXC1D-AXRK4 beside; floors from the same CTLb and CTL runs (hw_floor2 reused unchanged).
set -u
V=/f/TanitAD-scratch/v8proof; RH10=$V/rhacc10k; R=C:/Users/Admin/v8proof_reads; VW=F:/TanitAD-scratch/v8proof
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
export HEADWAY_Q3DIR=$V/spatial/q3 HIERREP_STAGEB=$V/pod/stageB TANITEVAL_ROOT=$RH10/tree/taniteval HEADWAY_JOIN=$RH10/pins/join_eval141.npz HEADWAY_BANK=$V/res/cache/frames.npz CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
cd $V/anticopy/read2 || exit 1
$PY -I -B assemble_reads_axc1d.py --arm AXC1D --ref RKHI --dose-ref AXC1 --dose-ref2 AXRK4; echo "step1 rc $?"
$PY -I -B read_acfam_axc1d.py --arm AXC1D --dose-ref AXC1,AXRK4 --pull $R/fam/pull --out $R/fam/read/acfam_axc1d > $R/fam/read/acfam_axc1d.log 2>&1; echo "step2 rc $?"
cd $V/headway && $PY -I -B headway_read_r2.py read --t1-root $R/fam/pull --pairs AC_AXC1D:AC_CTL,AC_AXC1D:AC_RKHI,AC_AXC1D:AC_AXC1,AC_AXC1D:AC_AXRK4 --seeds 0,1 --spread-arm AC_CTL --spread-seeds 0,1 --out-dir $R/fam/read/hw_axc1d > $R/fam/read/hw_axc1d.log 2>&1; echo "step3 rc $?"
cd $V/anticopy/b2fam/read && $PY -I -B assemble_acfam_axc1d.py --arm AXC1D --dose-ref AXC1,AXRK4; echo "step4 rc $?"
cd $V/next_arms/headread && $PY -I -B summarise_headread_axc1d.py --arm AXC1D --dose-ref AXC1 --dose-ref2 AXRK4 --a3 $R/READ_A3A4_AXC1D.json; echo "step5 rc $?"
echo "ZZASSEMBLE-AXC1D-DONE $(date -u +%FT%TZ)"
