#!/bin/bash
# read_after_thor.sh <a1xc|r10bev|r10wps> -- MM, dev box, CPU: pulls one finished Thor navtest read and writes its verdict (RUNBOOK_THOR sec. 4 in one call). Work dir on F: (C: is short). Rehearsed 2026-12-14 with fakessh.sh.
# a1xc first (backend check), then r10bev, then r10wps. Needs READKIT = a clean export of the landed tip.
set -u
J=${1:?a1xc|r10bev|r10wps}; I=FlyWheels/TanitAD_EvalFlyWheel/incoming
export READKIT=${READKIT:-F:/TanitAD-scratch/readkit_tip} W=${W:-F:/TanitAD-scratch/thorread}
export INP=${INP:-E:/Projects/TanitAD-artifacts/mm/x2pod/navtest/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz}
export A1XC_SELECTION=$READKIT/$I/2026-12-06-a1xc-read/results/read/SELECTION_A1XC.json PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=-1
[ "$(md5sum "$INP" | cut -c1-32)" = 335c82bc1e69130ec061ec4f44090694 ] || { echo "ZZREFUSE_inputs $INP is not the navtest_inputs.json.gz Thor rolls from"; exit 9; }
P="bash $(cygpath -u "$READKIT")/$I/2026-12-13-thor-navtest-read/dev/thor_pull_read.sh"
case $J in
a1xc) $P a1xc pull && $P a1xc backend;;
r10bev) export GLIVE_GATE_DIR=gate_3201be5ce256_nt-r10bev-s0 GLIVE_SMOKE_TS=20261213T000252; $P r10bev pull && $P r10bev all_read;;
r10wps) export R10_ADMIT_STOPPED=1 GLIVE_GATE_DIR=gate_36e701cab852_nt-r10wps-s0 GLIVE_SMOKE_TS=20261210T122446; $P r10wps pull && $P r10wps all_read;;
*) exit 2;;
esac
