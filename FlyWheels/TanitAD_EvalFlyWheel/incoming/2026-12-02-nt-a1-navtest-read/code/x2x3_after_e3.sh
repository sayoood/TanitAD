#!/bin/bash
# x2x3_after_e3.sh [--dry]  -- Thor waiter: when E3's done-marker is seen AND the GPU is idle, run RUNBOOK_X2X3.md step 1 (preflight) and
# step 2 (K0 bridge, nt_k0_bridge.sh).  NOT INSTALLED, NOT STARTED (written 2026-12-02).  Polling is by this script, never by model turns.
#   --dry : evaluate every condition ONCE, print what it would do, change nothing, exit 0 (all gates met) / 1 (some not met).
#   live  : nohup setsid bash x2x3_after_e3.sh > $X23/after_e3.out 2>&1 < /dev/null &      (the MM starts it after the freeze + go)
# E3 done-marker (stack/ops/r9e3_read/r9e3_read_env.thor.sh:8, HANDOFF_E3READ.md): summary.json has "done": true and "final_step": 73280.
# Markers: ZZX2X3_WAIT / ZZX2X3_PREFLIGHT_PASS / ZZX2X3_STEP2_DONE / ZZREFUSE_<why>.
set -u
. "$(dirname "$0")/x2x3_env.sh"
DRY=0; [ "${1:-}" = "--dry" ] && DRY=1
mkdir -p $X23 2>/dev/null
e3_done() { grep -q '"done": *true' "$E3_SUMMARY" 2>/dev/null && grep -q '"final_step": *73280' "$E3_SUMMARY" 2>/dev/null; }
gpu_idle() { [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && [ "$(ps -u nvidia -o comm= | awk '$1 ~ /^python/' | wc -l)" = 0 ]; }
preflight() {   # RUNBOOK step 1: artifacts, never exit codes
  local bad=0
  [ -s $NTD/AMENDMENT_ACK_X2X3.txt ] || { echo "ZZREFUSE_no_ack (the MM writes the PI go + frozen X3 prereg shas)"; bad=1; }
  [ "$(md5sum $THETA_DEC | cut -c1-32)" = $THETA_DEC_MD5 ] || { echo ZZREFUSE_md5_thetaDEC; bad=1; }
  [ "$(md5sum $R8_EMA | cut -c1-32)" = $R8_EMA_MD5 ] || { echo ZZREFUSE_md5_r8ema; bad=1; }
  for s in 0 1560 3120 6239 9359 12478; do for k in ckpt ckpt_ema; do [ -s $A1RUN/${k}_$s.pt ] || { echo "ZZREFUSE_missing_${k}_$s"; bad=1; }; done; done
  [ -s $SAMPLE_INP ] && [ -s $SAMPLE_BANK/index.json ] && [ -s $SAMPLE ] || { echo ZZREFUSE_sample_inputs; bad=1; }
  [ -s $C/x2x3/gate_knockout.py ] && [ -s $C/x2x3/nt_decide_rules.py ] || { echo "ZZREFUSE_kit_not_shipped ($C/x2x3/)"; bad=1; }
  [ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 15 ] || { echo ZZREFUSE_disk_lt15G; bad=1; }
  [ $bad = 0 ]
}
if [ $DRY = 1 ]; then
  e3_done && echo "E3 done-marker: SEEN" || echo "E3 done-marker: not yet ($E3_SUMMARY)"
  gpu_idle && echo "GPU: idle" || echo "GPU: busy"
  preflight && echo ZZX2X3_PREFLIGHT_PASS || echo "preflight: not met"
  echo "would run: bash $C/x2x3/nt_k0_bridge.sh $A1RUN   (RUNBOOK step 2)"
  { e3_done && gpu_idle && preflight; } && exit 0 || exit 1
fi
t0=$(date +%s)
until e3_done && gpu_idle; do echo "ZZX2X3_WAIT $(date -Is)"; [ $(( $(date +%s) - t0 )) -gt 259200 ] && { echo ZZREFUSE_timeout_72h; exit 20; }; sleep 120; done
preflight || exit 21
echo ZZX2X3_PREFLIGHT_PASS
bash "$C/x2x3/nt_k0_bridge.sh" "$A1RUN" > $X23/k0.out 2>&1       # unchanged NT script, shipped next to the kit; takes the GPU lock itself
echo ZZX2X3_STEP2_DONE
