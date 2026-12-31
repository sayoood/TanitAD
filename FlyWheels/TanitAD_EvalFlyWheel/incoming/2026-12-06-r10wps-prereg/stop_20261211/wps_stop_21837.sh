#!/bin/bash
# MM 4a3d05 2026-12-11: PI ruling "1 stop" (2026-12-11 ~12:30Z, answering "stop R10-WPS after its step-21,837 checkpoint, or let it finish"):
# stop R10-WPS (nt-r10wps-s0) once its step-21,837 checkpoint + EMA exist and are quiet. Reason: projected INVALID-DOSE (GOALS D-R10WPS-DOSE-PROJ-1).
# Order (R10-BEV stop precedent + memory thor-kill-gpu-before-lock-holder): supervisor (so it cannot relaunch) -> trainer + its workers ->
# wait for an EMPTY GPU -> report the lock holders (nothing is queued on the lock now). Then: manifest renamed aside (no resurrection),
# STOPPED.json, the old xfer watcher (waits for step 21,900, which a stopped run may never log) replaced by a direct xfer of R10WPSE21837.
# Run dir stays in place (WP10 / E-5 / read paths). No Python. Status: /home/nvidia/r8ns/podxfer/wps_stop.status  (ZZWPSSTOP-*)
set -u
R=/home/nvidia/r8ns/nt/runs/nt-r10wps-s0; MAN=/home/nvidia/r8ns/nt/runs.d/nt-r10wps-s0.env; S=/home/nvidia/r8ns/podxfer/wps_stop.status
SUP=179883; TRN=179929; XW=313822
st() { echo "$(date -u +%FT%TZ) $*" >> "$S"; }
cmd() { tr '\0' ' ' < /proc/$1/cmdline 2>/dev/null; }
last_step() { tail -n 1 "$R/metrics.jsonl" 2>/dev/null | grep -oE '"step": *[0-9]+' | grep -oE '[0-9]+$'; }
quiet() { local f=$1 a b; a=$(stat -c %s "$f" 2>/dev/null) || return 1; sleep 120; b=$(stat -c %s "$f" 2>/dev/null) || return 1; [ "$a" = "$b" ] && [ "$a" -gt 100000000 ]; }
st "ZZWPSSTOP-ARMED sup=$SUP trn=$TRN"
case "$(cmd $SUP)" in *sup_refcv7.sh*nt-r10wps-s0*) ;; *) st "ZZWPSSTOP-REFUSE_sup_pid_mismatch"; exit 2;; esac
case "$(cmd $TRN)" in *refc_v3_train.py*nt-r10wps-s0*) ;; *) st "ZZWPSSTOP-REFUSE_trainer_pid_mismatch"; exit 2;; esac
t=0
until [ -f "$R/ckpt_ema_21837.pt" ] && [ -f "$R/ckpt_21837.pt" ] && [ "$(last_step || echo 0)" -ge 21840 ]; do
  sleep 60; t=$((t+60)); [ $((t % 1800)) = 0 ] && st "ZZWPSSTOP-STEP wait_ckpt step=$(last_step) t=${t}s"
  [ -d /proc/$TRN ] || { st "ZZWPSSTOP-REFUSE_trainer_gone_before_21837 step=$(last_step)"; exit 3; }
  [ $t -ge 21600 ] && { st "ZZWPSSTOP-GIVEUP wait_ckpt"; exit 4; }
done
quiet "$R/ckpt_ema_21837.pt" && quiet "$R/ckpt_21837.pt" || { st "ZZWPSSTOP-REFUSE_ckpt_not_quiet"; exit 5; }
st "ZZWPSSTOP-STEP ckpt_quiet step=$(last_step)"
WK=$(for p in /proc/[0-9]*; do [ "$(awk '{print $4}' $p/stat 2>/dev/null)" = "$TRN" ] && echo "${p#/proc/}"; done | tr '\n' ' ')
case "$(cmd $SUP)" in *sup_refcv7.sh*nt-r10wps-s0*) kill -9 $SUP;; esac; sleep 2
[ -d /proc/$SUP ] && { st "ZZWPSSTOP-REFUSE_sup_survived"; exit 6; }
STEP_AT=$(last_step)
case "$(cmd $TRN)" in *refc_v3_train.py*nt-r10wps-s0*) kill -9 $TRN;; esac
for w in $WK; do case "$(cmd $w)" in *refc_v3_train.py*) kill -9 $w;; esac; done
t=0; while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')" ]; do sleep 5; t=$((t+5)); [ $t -ge 300 ] && break; done
GPU=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | tr '\n' ' ')
LOCKH=$(for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q thor_gpu.lock && echo "${p#/proc/}"; done | tr '\n' ' ')
st "ZZWPSSTOP-STOPPED step=$STEP_AT gpu_apps='${GPU}' lock_holders='${LOCKH}' workers_killed='${WK}'"
[ -f "$MAN" ] && mv "$MAN" "$MAN.stopped_20261211" && st "ZZWPSSTOP-STEP manifest_aside $MAN.stopped_20261211"
E=$(md5sum "$R/ckpt_ema_21837.pt" | cut -c1-32); C=$(md5sum "$R/ckpt_21837.pt" | cut -c1-32); F=$(md5sum "$R/ckpt.pt" | cut -c1-32)
printf '{"stopped": true, "arm": "nt-r10wps-s0", "stopped_utc": "%s", "last_logged_step": %s,\n "reason": "PI ruling 2026-12-11, verbatim \\"1 stop\\" (answering: stop R10-WPS after its step-21,837 checkpoint, or let it finish). Projected INVALID-DOSE: GOALS D-R10WPS-DOSE-PROJ-1 (DOSE-MEAN 0.209 vs [0.05, 0.15] at step 20,901).",\n "order": "supervisor %s, trainer %s, workers %s; GPU empty afterwards: %s",\n "md5": {"ckpt_ema_21837.pt": "%s", "ckpt_21837.pt": "%s", "ckpt.pt": "%s"},\n "manifest": "runs.d/nt-r10wps-s0.env -> .env.stopped_20261211 (no supervisor can resurrect this run)",\n "note": "No done-marker and no supervisor zero-grad record: the run did not finish. Written by /home/nvidia/r8ns/podxfer/wps_stop_21837.sh (MM 4a3d05)."}\n' \
  "$(date -u +%FT%TZ)" "$STEP_AT" "$SUP" "$TRN" "$WK" "$([ -z "$GPU" ] && echo yes || echo NO)" "$E" "$C" "$F" > "$R/STOPPED.json"
st "ZZWPSSTOP-STEP stopped_json ema_md5=$E"
case "$(cmd $XW)" in *wps_xfer_watch.sh*) kill $XW; for c in $(for p in /proc/[0-9]*; do [ "$(awk '{print $4}' $p/stat 2>/dev/null)" = "$XW" ] && echo "${p#/proc/}"; done); do kill $c 2>/dev/null; done; st "ZZWPSSTOP-STEP old_xfer_watcher_stopped $XW";; esac
st "ZZWPSSTOP-STEP xfer_R10WPSE21837_start"
bash /home/nvidia/r8ns/podxfer/xfer_stream.sh R10WPSE21837 > /home/nvidia/r8ns/podxfer/run2/R10WPSE21837.stream.out 2>&1
st "ZZWPSSTOP-DONE xfer_e21837_done=$([ -f /home/nvidia/r8ns/podxfer/run2/R10WPSE21837.DONE ] && echo yes || echo no)"
