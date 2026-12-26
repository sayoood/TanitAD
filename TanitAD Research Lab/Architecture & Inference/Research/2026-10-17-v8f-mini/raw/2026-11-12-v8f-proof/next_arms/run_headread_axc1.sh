#!/usr/bin/env bash
# run_headread_axc1.sh -- ADD177: waits for the AXC1 reads driver (per-run near-imag marker; stops if the driver stops), then
#   (1) headread.py (unedited, via headread_axc1.py: pseudo seeds 9015/9016) `all` on AXC1_s0, AXC1_s1, one at a time -> next_arms/headread/out/AXC1_s*/ ; marker HEADREAD_AXC1.done ; failure HEADREAD_AXC1.STOP
#   (2) beside, deciding nothing (card section 8 Q3): headread_ctx.py --ctx 3 `all` on the same two checkpoints -> next_arms/headread/out_ctx3/AXC1_s*/ ; marker HEADREAD_AXC1_CTX3.done ; failure HEADREAD_AXC1_CTX3.STOP
# Logs next_arms/headread/run_AXC1_s*.log and run_ctx3_AXC1_s*.log. Pattern of run_headread_axrk4.sh; each step gated on dev-box free commit (cgate.py), CPU only.
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; DPY=/c/Users/Admin/venvs/driverl-eval/Scripts/python.exe; CG=E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py
H=/f/TanitAD-scratch/v8proof/next_arms/headread; S=/c/Users/Admin/v8proof_reads/state; RD=/c/Users/Admin/v8proof_reads
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
g() { $DPY -I $CG 5500 7200 -- $PY -I -B "$@"; }
[ "$(sha256sum $H/headread.py | cut -c1-8)" = be63218e ] || { echo "headread sha mismatch" > $H/HEADREAD_AXC1.STOP; exit 2; }
for r in AXC1_s0 AXC1_s1; do
  until [ -f $S/imag_near_$r.done ]; do
    [ -f $RD/STOP.txt ] && [ ! -f $RD/AXC1_READS_DONE.txt ] && grep -q AXC1 $RD/STOP.txt && { echo "reads driver STOP" > $H/HEADREAD_AXC1.STOP; exit 3; }
    sleep 60
  done
  g $H/headread_axc1.py all $r > $H/run_$r.log 2>&1 || { echo "headread $r rc $?" > $H/HEADREAD_AXC1.STOP; exit 4; }
done
date -u +%FT%TZ > $H/HEADREAD_AXC1.done
for r in AXC1_s0 AXC1_s1; do
  g $H/headread_ctx.py all $r --ctx 3 > $H/run_ctx3_$r.log 2>&1 || { echo "headread_ctx $r rc $?" > $H/HEADREAD_AXC1_CTX3.STOP; exit 5; }
done
date -u +%FT%TZ > $H/HEADREAD_AXC1_CTX3.done
