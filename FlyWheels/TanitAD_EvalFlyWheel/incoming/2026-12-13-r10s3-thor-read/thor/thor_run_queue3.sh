#!/bin/bash
# thor_run_queue3.sh [--dry] <item>... -- the THIRD Thor queue: the S3 reads and controls, ONE driver, bash only (it holds no lock itself: each roll takes Thor's GPU lock for its own roll).
# THE ARM LIST IS AN ARGUMENT, because reads happen BETWEEN trainings (R10-H s0 ends -> mech; R10-F s0 ends -> its reads; ...). Items, run in the order given:
#   mech            the X-TAC S3 mechanism check on R10-H s0 (thor_s3_mech.sh; OWN, OWNREP, K-SHUF, O-TGP4, SELF, C-D1 positive control)       needs AMENDMENT_ACK_THOR_R10S3MECH.txt
#   d1:<h|f><0|1>   C-D1 on the trained arm (thor_s3_d1.sh)                                                                                  needs AMENDMENT_ACK_THOR_R10S3SAMPLE.txt
#   eq:<h|f><0|1>   EQ-A1XC under the arm's tree (thor_s3_eq.sh; validation only)                                                            needs the first kit's Thor A1X-C read (ZZNT_ALL_DONE)
#   eqhf:<0|1>      C-EQHF of a pair (thor_s3_eqhf.sh): SAME_TREE, or R10-H re-rolled under R10-F's tree
#   nt:<h|f><0|1>   the navtest read at EMA 21,837, both inference seeds, tgp_xy exported (thor_s3_nt.sh)                                      needs its OWN go AMENDMENT_ACK_THOR_R10S3<H|F>_S<n>.txt + a PASS eq record
#   sample:<h|f><0|1>  the navtrain-sample reads at EMA 18,717 and 21,837 (thor_s3_sample.sh, convergence guard)                              needs AMENDMENT_ACK_THOR_R10S3SAMPLE.txt
#   arm:<h|f><0|1>  = d1, eq, nt, sample in that order (everything one finished run needs)
# Branch rule: `nt` runs only if the arm's EQ-A1XC record PASSES (assert on the artifact). Every item is independent otherwise (a missing go for one does not stop the next).
# The queue rule (refusals, never races): it REFUSES while a trainer / supervisor process lives, while any of the three r10s3 chains lives, while the FIRST or SECOND kit's queue (or a step of
# either) lives, and while another instance of itself lives. THOR_Q3_WAIT=1 makes it WAIT for all of those instead (poll 60 s, max THOR_QUEUE_MAX_S, default 36 h), then re-checks the trainer.
# An empty list refuses (ZZREFUSE_no_items), an unknown item refuses (ZZREFUSE_bad_item), before anything is created. No script of this kit writes a go file.
#   live: cd $THOR_ROOT; nohup setsid bash $THOR_KIT/thor_run_queue3.sh arm:h0 > thor_run_queue3.out 2>&1 < /dev/null &        dry (any time, writes nothing): bash $THOR_KIT/thor_run_queue3.sh --dry mech arm:h0 arm:f0
set -u
export THOR_JOB=r10s3h THOR_TSEED=0 THOR_KIT=${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit3}; RUNNER=thor_run_queue3
. $THOR_KIT/thor_common.sh
. $K/thor_queue.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
DRYF=""; [ $DRY = 1 ] && DRYF=--dry
export THOR_QUEUE_DRY=$DRY
TOTAL=0
echo "thor_run_queue3 start $(date -u +%FT%TZ) dry=$DRY items=$*"
# (a) the list: every item named, before anything else
[ $# -gt 0 ] || refuse ZZREFUSE_no_items "no item given (usage: thor_run_queue3.sh [--dry] mech|arm:<h|f><0|1>|nt:..|sample:..|eq:..|d1:..|eqhf:<0|1> ...)" 9
ITEMS=()
for it in "$@"; do
  case "$it" in
    mech) ITEMS+=("mech");;
    arm:[hf][01]) for k in d1 eq nt sample; do ITEMS+=("$k:${it#arm:}"); done;;
    d1:[hf][01]|eq:[hf][01]|nt:[hf][01]|sample:[hf][01]) ITEMS+=("$it");;
    eqhf:[01]) ITEMS+=("$it");;
    *) refuse ZZREFUSE_bad_item "'$it' (mech | arm:<h|f><0|1> | nt: | sample: | eq: | d1: <h|f><0|1> | eqhf:<0|1>)" 9;;
  esac
done
# (b) a second instance of THIS queue never runs (inline scan: a forked subshell shares this script's cmdline and would match itself)
q3_dup=""
for d in "$THOR_PROC_ROOT"/[0-9]*; do
  pid=${d##*/}; [ "$pid" = "$$" ] && continue; [ "$pid" = "$PPID" ] && continue; [ -r "$d/cmdline" ] || continue
  while IFS= read -r -d '' tok; do [ "${tok##*/}" = thor_run_queue3.sh ] && { q3_dup=$pid; break 2; }; done < "$d/cmdline"
done
[ -z "$q3_dup" ] || refuse ZZREFUSE_queue3_running "pid $q3_dup (another instance of this queue is alive)" 14
# (c) everything ahead of us: wait if asked, else refuse
Q3W="$THOR_QUEUE1_PATTERNS $THOR_QUEUE2_PATTERNS"; [ "${THOR_Q3_WAIT:-0}" = 1 ] && Q3W="$Q3W $THOR_CHAIN_PATTERNS $THOR_TRAINER_PATTERNS"
q1=$(tq_scan_all "$Q3W")
if [ -n "$q1" ]; then
  if [ "${THOR_Q3_WAIT:-0}" = 1 ] && [ $DRY = 0 ]; then
    t=0
    while [ -n "$q1" ]; do
      [ $t -lt "$THOR_QUEUE_MAX_S" ] || { echo "ZZREFUSE_queue_timeout still alive after ${THOR_QUEUE_MAX_S}s: $q1"; exit 12; }
      [ "$q1" = "${lastq1:-}" ] || { echo "ZZTHORQ3_wait $(date -u +%FT%TZ) t=${t}s alive=$q1"; lastq1=$q1; }; sleep "$THOR_QUEUE_POLL_S"; t=$((t + THOR_QUEUE_POLL_S)); q1=$(tq_scan_all "$Q3W")
    done
    echo "ZZTHORQ3_ahead_gone waited=${t}s"
  elif [ "${THOR_Q3_WAIT:-0}" = 1 ]; then echo "DRY_QUEUE something ahead is alive: $q1 -> a live run WAITS for it (THOR_Q3_WAIT=1), poll ${THOR_QUEUE_POLL_S}s, max ${THOR_QUEUE_MAX_S}s; this is a wait, never a refusal"
  else refuse ZZREFUSE_queue_ahead_running "$q1 (the first / second Thor queue or one of their steps is alive; start this queue after it has ended, or set THOR_Q3_WAIT=1)" 14; fi
fi
tq_trainer_check
ch=$(tq_scan_all "$THOR_CHAIN_PATTERNS")
[ -z "$ch" ] || refuse ZZREFUSE_chain_running "$ch (an r10s3 chain is alive; this queue never races it)" 14
step() {   # step <label> <cmd...>
  local lbl=$1 out rc w; shift
  echo "ZZTHORQ3_STEP_START $lbl $(date -u +%FT%TZ)"
  out=$("$@" 2>&1); rc=$?; echo "$out"
  w=$(echo "$out" | sed -n 's/^ZZDRY_END would_refuse=\([0-9]*\).*/\1/p' | tail -1); [ -n "$w" ] && TOTAL=$((TOTAL + w))
  echo "ZZTHORQ3_STEP_END $lbl rc=$rc"
  return $rc
}
EQ_OK() { [ $DRY = 1 ] || { grep -qE '"verdict": *"PASS"' $THOR_ROOT/r10s3${1:0:1}_s${1:1:1}/eq_a1xc/EQ_A1XC.json 2>/dev/null; }; }
for it in "${ITEMS[@]}"; do
  kind=${it%%:*}; arg=${it#*:}
  case "$kind" in
    mech) step mech bash $K/thor_s3_mech.sh $DRYF;;
    d1) step $it bash $K/thor_s3_d1.sh ${arg:0:1} ${arg:1:1} $DRYF;;
    eq) step $it bash $K/thor_s3_eq.sh ${arg:0:1} ${arg:1:1} $DRYF;;
    eqhf) step $it bash $K/thor_s3_eqhf.sh $arg $DRYF;;
    nt) if EQ_OK $arg; then step $it bash $K/thor_s3_nt.sh ${arg:0:1} ${arg:1:1} $DRYF; else echo "ZZTHORQ3_SKIP $it (no EQ-A1XC PASS under its tree: run eq:$arg first)"; fi;;
    sample) for s in $THOR_SAMPLE_STEPS; do step $it:$s bash $K/thor_s3_sample.sh ${arg:0:1} ${arg:1:1} $s $DRYF; done;;
  esac
done
[ $DRY = 1 ] && echo "ZZTHORQ3_DRY_END would_refuse_total=$((TOTAL + WOULD))"
exit 0
