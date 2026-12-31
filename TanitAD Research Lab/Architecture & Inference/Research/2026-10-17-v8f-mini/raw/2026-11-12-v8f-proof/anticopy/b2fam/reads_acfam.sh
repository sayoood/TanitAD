#!/usr/bin/env bash
# reads_acfam.sh -- family engines on the pulled box-2 runs (CPU): headway_read_r2.py and q3_read_r3.py of the ADD139 reader (read_rhacc10k.sub_read form), pairs per ADD156/ADD174, seeds 0,1 pooled;
# CTLb - CTL (noise floor, s0 only) separately. UNTESTED on these arm names until the dumps exist. The STRATEGIC cell (route goal: read_rhacc10k.strategic_engine) and the final family reading
# (read_rhacc10k.cells_of / reading / ucf) are NOT in this script: next step in HANDOFF_ADD156_174_READS.md. Marker: ZZACFAMREADS-DONE.
set -u
V=/f/TanitAD-scratch/v8proof; RH10=$V/rhacc10k; FAM=/c/Users/Admin/v8proof_reads/fam
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
export HEADWAY_Q3DIR=$V/spatial/q3 HIERREP_STAGEB=$V/pod/stageB TANITEVAL_ROOT=$RH10/tree/taniteval HEADWAY_JOIN=$RH10/pins/join_eval141.npz HEADWAY_BANK=$V/res/cache/frames.npz CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
P1="AC_RKHI:AC_CTL,AC_RKLO:AC_CTL,AC_AXRK:AC_CTL,AC_AX1:AC_CTL,AC_AXRK:AC_RKHI"
mkdir -p $FAM/read
cd $V/headway && $PY -I -B headway_read_r2.py read --t1-root C:/Users/Admin/v8proof_reads/fam/pull --pairs $P1 --seeds 0,1 --spread-arm AC_CTL --spread-seeds 0,1 --out-dir C:/Users/Admin/v8proof_reads/fam/read/hw > $FAM/read/hw.log 2>&1; echo "hw rc $?"
cd $V/spatial/q3 && $PY -I -B q3_read_r3.py read --t1-root C:/Users/Admin/v8proof_reads/fam/pull --pairs $P1 --seeds 0,1 --spread-arm AC_CTL --spread-seeds 0,1 --out-dir C:/Users/Admin/v8proof_reads/fam/read/q3 --same-sign > $FAM/read/q3.log 2>&1; echo "q3 rc $?"
cd $V/headway && $PY -I -B headway_read_r2.py read --t1-root C:/Users/Admin/v8proof_reads/fam/pull --pairs AC_CTLb:AC_CTL --seeds 0 --spread-arm AC_CTL --spread-seeds 0 --out-dir C:/Users/Admin/v8proof_reads/fam/read/hw_floor > $FAM/read/hw_floor.log 2>&1; echo "hw floor rc $?"
echo "ZZACFAMREADS-DONE $(date -u +%FT%TZ)"
