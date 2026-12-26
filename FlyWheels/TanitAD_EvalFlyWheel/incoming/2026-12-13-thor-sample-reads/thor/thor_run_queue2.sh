#!/bin/bash
# thor_run_queue2.sh [--dry] -- the SECOND Thor queue: the two navtrain-SAMPLE reads (NEVER navtest), ONE driver, bash only (it holds no lock itself: each roll takes Thor's GPU lock for its own roll).
#   1. X-TAC on A1 EMA-12,478 (sealed card PREREG_XTAC.md + the Thor amendment)         thor_xtac.sh          needs $NTD/AMENDMENT_ACK_THOR_XTAC.txt
#   2. SCR-REWEIGHT stage A on R10-SCR EMA-21,837 (sealed card + the Thor amendment)       thor_scrrw_dump.sh    needs $NTD/GO_SCRRW.txt
# The queue rule (refusals, never races):  it REFUSES while a trainer / supervisor process, any of the three r10s3 chains, or the FIRST queue (thor_run_queue.sh or any of its steps) is alive.
#   THOR_Q2_WAIT_Q1=1 (MM ruling 2026-12-13: how it is ARMED) makes it WAIT instead, until the first queue AND its starter, the three chains AND every trainer are gone (poll 60 s, max THOR_QUEUE_MAX_S,
#   default 36 h; arm with 345600). After the wait the trainer / chain refusals below still run.
# The two jobs are independent: a missing go for one does not stop the other. No script of this kit writes a go file.
#   live: cd $THOR_ROOT; nohup setsid bash $THOR_KIT/thor_run_queue2.sh > thor_run_queue2.out 2>&1 < /dev/null &        dry (any time, writes nothing): bash $THOR_KIT/thor_run_queue2.sh --dry
set -u
export THOR_JOB=xtac THOR_KIT=${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit2}; RUNNER=thor_run_queue2
. $THOR_KIT/thor_common.sh
. $K/thor_queue.sh
pc_args "$@"
DRYF=""; [ $DRY = 1 ] && DRYF=--dry
TOTAL=0
echo "thor_run_queue2 start $(date -u +%FT%TZ) dry=$DRY"
# (0) a second instance of THIS queue never runs
q2_dup=""   # inline (no $(...) subshell: a forked subshell shares this script's cmdline and would match itself)
for d in "$THOR_PROC_ROOT"/[0-9]*; do
  pid=${d##*/}; [ "$pid" = "$$" ] && continue; [ "$pid" = "$PPID" ] && continue; [ -r "$d/cmdline" ] || continue
  while IFS= read -r -d '' tok; do [ "${tok##*/}" = thor_run_queue2.sh ] && { q2_dup=$pid; break 2; }; done < "$d/cmdline"
done
[ -z "$q2_dup" ] || refuse ZZREFUSE_queue2_running "pid $q2_dup (another instance of this queue is alive)" 14
# (1) the first queue (and any of its steps run alone): wait if asked, else refuse
Q2W="$THOR_QUEUE1_PATTERNS"; [ "${THOR_Q2_WAIT_Q1:-0}" = 1 ] && Q2W="$Q2W $THOR_CHAIN_PATTERNS $THOR_TRAINER_PATTERNS"
q1=$(tq_scan_all "$Q2W")
if [ -n "$q1" ]; then
  if [ "${THOR_Q2_WAIT_Q1:-0}" = 1 ] && [ $DRY = 0 ]; then
    t=0
    while [ -n "$q1" ]; do
      [ $t -lt "$THOR_QUEUE_MAX_S" ] || { echo "ZZREFUSE_queue_timeout still alive after ${THOR_QUEUE_MAX_S}s: $q1"; exit 12; }
      [ "$q1" = "${lastq1:-}" ] || { echo "ZZTHORQ2_wait $(date -u +%FT%TZ) t=${t}s alive=$q1"; lastq1=$q1; }; sleep "$THOR_QUEUE_POLL_S"; t=$((t + THOR_QUEUE_POLL_S)); q1=$(tq_scan_all "$Q2W")
    done
    echo "ZZTHORQ2_queue1_gone waited=${t}s"
  elif [ "${THOR_Q2_WAIT_Q1:-0}" = 1 ]; then echo "DRY_QUEUE the first queue is alive: $q1 -> a live run WAITS for it (THOR_Q2_WAIT_Q1=1), poll ${THOR_QUEUE_POLL_S}s, max ${THOR_QUEUE_MAX_S}s; this is a wait, never a refusal"
  else refuse ZZREFUSE_queue1_running "$q1 (the first Thor queue, or one of its steps, is alive; start this queue after it has ended, or set THOR_Q2_WAIT_Q1=1)" 14; fi
fi
# (2) a trainer / supervisor, then the three r10s3 chains: refusals
tq_trainer_check
ch=$(tq_scan_all "$THOR_CHAIN_PATTERNS")
[ -z "$ch" ] || refuse ZZREFUSE_chain_running "$ch (an r10s3 chain is alive; this queue never races it: start it after the chains have ended)" 14
step() {   # step <label> <cmd...>
  local lbl=$1 out rc w; shift
  echo "ZZTHORQ2_STEP_START $lbl $(date -u +%FT%TZ)"
  out=$("$@" 2>&1); rc=$?; echo "$out"
  w=$(echo "$out" | sed -n 's/^ZZDRY_END would_refuse=\([0-9]*\).*/\1/p' | tail -1); [ -n "$w" ] && TOTAL=$((TOTAL + w))
  echo "ZZTHORQ2_STEP_END $lbl rc=$rc"
  return $rc
}
step xtac bash $K/thor_xtac.sh $DRYF
step scrrw bash $K/thor_scrrw_dump.sh $DRYF
[ $DRY = 1 ] && echo "ZZTHORQ2_DRY_END would_refuse_total=$((TOTAL + WOULD))"
exit 0
