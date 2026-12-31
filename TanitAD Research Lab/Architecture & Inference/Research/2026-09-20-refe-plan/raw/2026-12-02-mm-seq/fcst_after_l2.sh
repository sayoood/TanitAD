#!/bin/bash
# MM 2026-12-03 ~04:10Z. Trains the forecast heads (HF s0, s1, rep; PI go 2026-12-01 "Go, after D7 dumps") AFTER Level 2 has finished with the GPU.
# Why: VAGT read CAL-NULL; diagnosis = the single-frame heads' velocity collapsed (vel_collapse_probe.json). Temporal input (the HF heads) is the
# fix that addresses an unobservable velocity. D7 is BLOCKED, so the old wrapper's D7 wait can never end; this replaces it.
# GO RULE (committed 2026-12-03 ~04:10Z, BEFORE the full diag_velrank result exists; only its 20-token smoke was seen):
#   proceed iff vagt/read/diag/diag_velrank_read.json has CTRL_identity True AND
#   pdms point(DX-HEAD-GTV@0.90) - pdms point(DX-HEAD-CV@0.90) > 0.25 (PDMS points, x100 scale, agg32, full HC40)
#   i.e. true velocity on the head's own boxes recovers more than a quarter point. Else: STOP, log, the MM decides (no training).
# Waits for: F:/l2_run/markers/OOF.DONE | CHAIN.DONE | CHAIN.FAILED | any TRAIN_*.FAILED / OOF.FAILED | the L2 train driver (cmd 65600) gone.
# Relaunched ~04:55Z (cmd 68368 stopped by the MM) with a not-before of 07:00Z; rule and waits unchanged.
# Then: SKIP_D7_WAIT written, the stale HOLD (post_vagt's, which can never be released) moved aside, run_after_d7.cmd launched (WMI).
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
LOG=/e/Projects/TanitAD-artifacts/mm/seq/fcst_after_l2.log
say() { echo "[$(date -u +%FT%TZ)] FAL2 $*" >> $LOG; }
alive() { tasklist //FI "PID eq $1" 2>/dev/null | grep -qw "$1"; }
launch() { CMDFILE="$1" powershell -NoProfile -Command - < /e/Projects/TanitAD-artifacts/ttcveto/hist/launch_chain.ps1.txt 2>&1 | tr -d '\r'; }
M=/f/l2_run/markers; DJ=/e/Projects/TanitAD-artifacts/vagt/read/diag/diag_velrank_read.json
say "start pid $$"
n=0
while :; do
  [ -f $M/OOF.DONE ] && { say "L2 OOF.DONE"; break; }
  [ -f $M/CHAIN.DONE ] && { say "L2 CHAIN.DONE"; break; }
  [ -f $M/CHAIN.FAILED ] && { say "L2 CHAIN.FAILED: $(head -c 200 $M/CHAIN.FAILED)"; break; }
  ls $M/TRAIN_*.FAILED $M/OOF.FAILED > /dev/null 2>&1 && { say "L2 stage FAILED: $(ls $M/*.FAILED | tr '\n' ' ')"; break; }
  alive 65600 || { say "L2 train driver 65600 gone"; break; }
  n=$((n+1)); [ $((n % 30)) -eq 0 ] && say "waiting for Level 2 to release the GPU"
  sleep 120
done
until [ -f $DJ ]; do sleep 120; done
v=$(C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe -I -c "
import json; d=json.load(open('$DJ')); a=d['arms']
g=a['DX-HEAD-GTV@0.90']['pdms']['point']-a['DX-HEAD-CV@0.90']['pdms']['point']
print('GO' if (d['CTRL_identity_DX-A0_eq_banked_A0-HC40'] is True and g>0.25) else 'NOGO', round(g,4), d['CTRL_identity_DX-A0_eq_banked_A0-HC40'])")
say "go rule: $v"
case "$v" in GO*) ;; *) say "STOP: go rule not met; no forecast training (the MM decides)"; exit 3;; esac
# MM 2026-12-03 ~04:55Z (relaunch): NOT BEFORE 07:00Z - a commit window agreed with the TanitADRuled session (its CPU chains gate at 12 GB free).
until [ "$(date -u +%Y%m%d%H%M)" -ge 202612030700 ]; do sleep 60; done; say "not-before 07:00Z reached"
date -u +%FT%TZ > /f/vagt_fcst_run/inputs/SKIP_D7_WAIT && say "SKIP_D7_WAIT written"
[ -f /f/vagt_fcst_run/inputs/HOLD ] && mv /f/vagt_fcst_run/inputs/HOLD "/f/vagt_fcst_run/inputs/HOLD.aside_$(date -u +%Y%m%dT%H%M%S)_postvagt_never" && say "stale post_vagt HOLD moved aside"
say "forecast chain: $(launch 'E:\Projects\TanitAD-artifacts\vagt\forecast\chain\run_after_d7.cmd')"
say "done"
