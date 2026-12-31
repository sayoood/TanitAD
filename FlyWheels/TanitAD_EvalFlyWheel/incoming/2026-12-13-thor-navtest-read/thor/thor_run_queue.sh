#!/bin/bash
# thor_run_queue.sh [--dry] -- the three Thor jobs in the PI's order, ONE driver (bash; holds no lock itself: each launcher takes Thor's GPU lock for its own roll).
#   1. A1X-C EMA 21,837 re-rolled on Thor, both seeds (the SAME-BACKEND comparator)         thor_a1xc_nt.sh
#   2. R10-BEV at 21,837, both seeds: EQ-A1XC control under its tree, then the read          thor_r10_eq.sh r10bev ; thor_r10_nt.sh r10bev
#   3. R10-WPS DIAGNOSTIC at 21,837 (MM D10): EQ control, then the read with R10_ADMIT_STOPPED=1 (exported HERE, printed; the verdict is diagnostic_only, never presentable)
# Branch rule: a step runs only if the marker it depends on EXISTS (assert on artifacts, never an rc). Job 1 gates both arms; the two arms are independent of each other (a missing BEV go does not stop WPS).
# The queue rule (thor_queue.sh): refuse while a trainer / supervisor runs; wait for the r10s3 chains (wp10 -> hier_aux -> e5) to end first. No script of this kit writes a go file.
#   live: cd $THOR_ROOT; nohup setsid bash $THOR_KIT/thor_run_queue.sh > thor_run_queue.out 2>&1 < /dev/null &      dry (any time, writes nothing): bash $THOR_KIT/thor_run_queue.sh --dry
set -u
KIT=${THOR_KIT:-/home/nvidia/r8ns/nt/r10read_kit}; DRYF=""; [ "${1:-}" = --dry ] && DRYF=--dry
export THOR_QUEUE_DRY=0; [ -n "$DRYF" ] && export THOR_QUEUE_DRY=1
NTD=${NTD_OVERRIDE:-/home/nvidia/r8ns/nt}; TR=$NTD/thor_read
TOTAL=0
step() {   # step <label> <cmd...>
  local lbl=$1 out rc w; shift
  echo "ZZTHORQ_STEP_START $lbl $(date -u +%FT%TZ)"
  out=$("$@" 2>&1); rc=$?; echo "$out"
  w=$(echo "$out" | sed -n 's/^ZZDRY_END would_refuse=\([0-9]*\).*/\1/p' | tail -1); [ -n "$w" ] && TOTAL=$((TOTAL + w))
  echo "ZZTHORQ_STEP_END $lbl rc=$rc"
  return $rc
}
have() { grep -q "$2" "$1" 2>/dev/null; }
A1_DONE() { [ -n "$DRYF" ] || have $TR/a1xc/THOR_MARKERS.txt ZZNT_ALL_DONE; }
EQ_OK() { [ -n "$DRYF" ] || { grep -qE '"verdict": *"PASS"' $TR/$1/eq_a1xc/EQ_A1XC.json 2>/dev/null; }; }
step a1xc bash $KIT/thor_a1xc_nt.sh $DRYF
if A1_DONE; then
  step eq_r10bev bash $KIT/thor_r10_eq.sh r10bev $DRYF
  if EQ_OK r10bev; then step r10bev bash $KIT/thor_r10_nt.sh r10bev $DRYF; else echo "ZZTHORQ_SKIP r10bev (no EQ-A1XC PASS under its tree)"; fi
  echo "INFO job 3 is the DIAGNOSTIC read of the PI-stopped R10-WPS: exporting R10_ADMIT_STOPPED=1 (MM D10; verdict diagnostic_only, never presentable)"
  step eq_r10wps bash $KIT/thor_r10_eq.sh r10wps $DRYF
  if EQ_OK r10wps; then step r10wps env R10_ADMIT_STOPPED=1 bash $KIT/thor_r10_nt.sh r10wps $DRYF; else echo "ZZTHORQ_SKIP r10wps (no EQ-A1XC PASS under its tree)"; fi
else echo "ZZTHORQ_STOP job 1 (A1X-C on Thor) has no ZZNT_ALL_DONE: nothing else can be paired"; fi
[ -n "$DRYF" ] && echo "ZZTHORQ_DRY_END would_refuse_total=$TOTAL"
exit 0
