#!/bin/bash
# pod_k0_rescore.sh -- re-run ONLY the CPU scoring of pod_k0's two finished rolls (a0pod R8_LEGAL / R8_LEGAL_s1, rolled 2026-12-03 00:41-00:58Z,
# unchanged). The first scoring failed before scoring anything: the pod's navsim-cpu venv lacked Thor's zz_nuplan_devkit.pth /
# zz_navsim_v2_devkit.pth (ModuleNotFoundError: nuplan), and nine helper pins differed (setuptools 82 has no pkg_resources).
# Fixed 2026-12-03 ~01:10Z to Thor's exact listing. The failed outputs are kept, renamed *.failed_nopth.
set -u
K=/workspace/r8ns/x2x3kit/x2x3
. $K/x2x3_env.sh
export PATH=/workspace/r8ns/syspy/bin:$PATH
[ "$(command -v python3)" = /workspace/r8ns/syspy/bin/python3 ] || { echo ZZREFUSE_syspy_shim_not_first; exit 9; }
for A in R8_LEGAL R8_LEGAL_s1; do
  [ -e $X23/sample/a0pod/bridge/READY_$A ] || { echo "ZZREFUSE_no_ready_$A"; exit 16; }
  d=$X23/sample/scores/r8sel_a0pod_$A
  [ -d $d ] && mv $d $d.failed_nopth
  [ -e $X23/sample/score_r8sel_a0pod_$A.log ] && mv $X23/sample/score_r8sel_a0pod_$A.log $X23/sample/score_r8sel_a0pod_$A.log.failed_nopth
done
echo "rescore start $(date -u +%FT%TZ)"
for A in R8_LEGAL R8_LEGAL_s1; do bash $K/x2x3_score_sample.sh a0pod $A; done
for A in R8_LEGAL R8_LEGAL_s1; do
  grep -q '"status": *"PASS"' $X23/sample/scores/r8sel_a0pod_$A/r8sel_a0pod_$A.counts.json 2>/dev/null || { echo "ZZREFUSE_score_guard_$A"; exit 18; }
done
echo "ZZK0POD_DONE (rescored after the navsim-cpu .pth fix; rolls of 00:41-00:58Z unchanged) $(date -u +%FT%TZ)" | tee -a $X23/pod_k0.out
