#!/bin/bash
# thor_start_reads.sh [RUN|DRY] -- MM 2026-12-13. Fires thor_run_queue.sh ON THOR as soon as R10-BEV has FINISHED (a dev-box driver died between a gate PASS and its fire on 2026-12-13: 6 h idle).
# Fires iff, at one poll: (1) no trainer / supervisor process lives (tq_scan, thor_env's patterns); (2) the run's summary.json has done:true, final_step 24956 AND the supervisor's zerograd_gate
# record; (3) no ZEROGRAD_FAIL.json. Then, once: every kit file equals the sha256 list given at arming, and the three go files are non-empty. It writes no go file, deletes nothing, kills nothing.
# A dead, unfinished run is NOT a stop: the status says BEV_DEAD_UNFINISHED and it keeps waiting (the MM may relaunch the run), up to MAX_S.
# Status file: $ST (ZZREADS-*). The queue's own output: $TR/thor_run_queue.out.
set -u
MODE=${1:-}; case "$MODE" in RUN|DRY) ;; *) echo "ZZREADS-REFUSE_usage thor_start_reads.sh RUN|DRY"; exit 9;; esac
NTD=${NTD_OVERRIDE:-/home/nvidia/r8ns/nt}; KIT=${THOR_KIT:-$NTD/r10read_kit}; TR=$NTD/thor_read; RUN=$NTD/runs/nt-r10bev-s0
SUMS=${KIT_SUMS:-$NTD/r10read_kit.sha256}; ST=${READS_STATUS:-/home/nvidia/r8ns/podxfer/thor_reads.status}
POLL_S=${READS_POLL_S:-60}; MAX_S=${READS_MAX_S:-345600}; QUEUE=${READS_QUEUE:-$KIT/thor_run_queue.sh}
DRY=0; refuse() { st "ZZREADS-REFUSE_$1 ${2:-}"; exit 10; }
st() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }
. "$KIT/thor_queue.sh"
THOR_TRAINER_PATTERNS=${THOR_TRAINER_PATTERNS:-"refc_v3_train.py v8f_mini_train.py refcv8_train.py sup_refcv7.sh supervise_run.sh"}
finished() { grep -qE '"done": *true' "$RUN/summary.json" 2>/dev/null && grep -qE '"final_step": *24956' "$RUN/summary.json" && grep -q '"zerograd_gate"' "$RUN/summary.json" && [ -s "$RUN/zerograd_gate.json" ]; }
kit_ok() { [ -s "$SUMS" ] && (cd "$KIT" && sha256sum -c --quiet "$SUMS" > /dev/null 2>&1); }
go_ok() { local a; for a in A1XC R10BEV R10WPS; do [ -s "$NTD/AMENDMENT_ACK_THOR_$a.txt" ] || { echo "$a"; return 1; }; done; }
kit_ok || refuse kit_changed "$KIT does not match $SUMS"
m=$(go_ok) || refuse no_go_file "AMENDMENT_ACK_THOR_$m.txt"
if [ "$MODE" = DRY ]; then echo "DRY trainer=$(tq_scan "$THOR_TRAINER_PATTERNS" || echo none) finished=$(finished && echo yes || echo no) kit=ok go=ok queue=$QUEUE"; exit 0; fi
st "ZZREADS-ARMED pid=$$ poll=${POLL_S}s max=${MAX_S}s"
t=0; last=""
while :; do
  hit=$(tq_scan "$THOR_TRAINER_PATTERNS") || hit=""
  if [ -s "$RUN/ZEROGRAD_FAIL.json" ]; then refuse zerograd_fail "$RUN/ZEROGRAD_FAIL.json: the MM decides, nothing was started"; fi
  if [ -n "$hit" ]; then now=TRAINING; elif finished; then break; else now=BEV_DEAD_UNFINISHED; fi
  [ "$now" = "$last" ] || { st "ZZREADS-WAIT $now $hit t=${t}s"; last=$now; }
  [ "$t" -lt "$MAX_S" ] || refuse timeout "after ${MAX_S}s, state $now"
  sleep "$POLL_S"; t=$((t + POLL_S))
done
kit_ok || refuse kit_changed "$KIT does not match $SUMS"
m=$(go_ok) || refuse no_go_file "AMENDMENT_ACK_THOR_$m.txt"
[ ! -e "$TR/READS_FIRED" ] || refuse already_fired "$TR/READS_FIRED"
mkdir -p "$TR" && cd "$TR" || refuse no_dir "$TR"
date -u +%FT%TZ > "$TR/READS_FIRED"
st "ZZREADS-FIRE t=${t}s free=$(df -BG --output=avail / 2>/dev/null | tail -1 | tr -dc 0-9)G"
bash "$QUEUE" > "$TR/thor_run_queue.out" 2>&1 < /dev/null
for a in a1xc r10bev r10wps; do st "ZZREADS-RESULT $a $(grep -hoE 'ZZNT_ALL_DONE|ZZR10NT_ALL_DONE_[A-Z0-9]+' "$TR/$a/THOR_MARKERS.txt" 2>/dev/null | tail -1 | grep . || echo NOT_DONE)"; done
st "ZZREADS-END $(grep -hE '^ZZ(REFUSE|FAIL|R10EQ_FAIL)|^ZZTHORQ_(STOP|SKIP)' "$TR/thor_run_queue.out" | cut -c1-160 | tr '\n' ';')"
