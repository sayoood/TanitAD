# thor_queue.sh -- SOURCE after thor_common.sh. Replaces the pod's pod_gpu_stage.sh (PRIORITY file + /workspace/locks) with Thor's OWN discipline.  Bash only (no python starts here).
#
# THE ORDER THIS KIT ASSUMES on Thor (MM, please confirm -- AMENDMENT_B_THOR.md open question 1):
#   [R10-BEV trains, holds thor_gpu.lock]  ->  chain r10s3_wp10 (CPU label build, waits for no trainer)  ->  chain r10s3_hier_aux (CPU, waits for wp10)  ->  chain r10s3_e5 (GPU, short,
#   flock -w 7200 on the SAME lock)  ->  THIS KIT (job 1 A1X-C, EQ, job 2 R10-BEV, EQ, job 3 R10-WPS).
# Why last: r10s3_e5_chain.sh bounds its lock wait at LOCK_WAIT_SEC=7200 and then REFUSES (lock_timeout); a multi-hour read holding the lock in front of it would kill that chain's step.
# Never racing: (1) REFUSE while any trainer or supervisor process exists (tq_trainer_check; the GPU lock is held by that trainer's fd 9 anyway); (2) WAIT while any of the three chains is alive
# (tq_queue_chains; poll 60 s, bounded by THOR_QUEUE_MAX_S, default 129600 s = 36 h); (3) the launcher then takes the GPU lock itself (x2x3_gpu_protocol: blocking flock -o on $GPU_LOCK, then
# refuses if any compute app is on the GPU). THOR_READ_WAIT_CHAINS=0 skips (2) (the MM's decision to read BEFORE the chains; then flock arbitrates and e5's 7200 s wait may expire).
# A wait is NOT a refusal: DRY prints it as DRY_QUEUE and it never counts in would_refuse.
THOR_PROC_ROOT=${PROC_ROOT:-/proc}
THOR_QUEUE_POLL_S=${THOR_QUEUE_POLL_S:-60}; THOR_QUEUE_MAX_S=${THOR_QUEUE_MAX_S:-129600}

# tq_scan "<pattern> ..." -> prints "<pid>:<pattern>" for the FIRST process one of whose argv TOKENS has a basename equal to a pattern (never a substring of a path or of a one-token shell
# string: the `pgrep -f` self-match and install-path traps). Skips this shell and its parent. Reads <PROC_ROOT>/<pid>/cmdline only.
tq_scan() {
  local pats=$1 d pid tok p
  for d in "$THOR_PROC_ROOT"/[0-9]*; do
    pid=${d##*/}; [ "$pid" = "$$" ] && continue; [ "$pid" = "$PPID" ] && continue
    [ -r "$d/cmdline" ] || continue
    while IFS= read -r -d '' tok; do
      tok=${tok##*/}
      for p in $pats; do [ "$tok" = "$p" ] && { echo "$pid:$p"; return 0; }; done
    done < "$d/cmdline"
  done
  return 1
}
tq_scan_all() { local pats=$1 d pid tok p out=""; for d in "$THOR_PROC_ROOT"/[0-9]*; do pid=${d##*/}; [ "$pid" = "$$" ] && continue; [ "$pid" = "$PPID" ] && continue; [ -r "$d/cmdline" ] || continue
  while IFS= read -r -d '' tok; do tok=${tok##*/}; for p in $pats; do [ "$tok" = "$p" ] && { out="$out $pid:$p"; break 2; }; done; done < "$d/cmdline"; done; echo "${out# }"; }

# the ONE refusal the brief names for a running training job
tq_trainer_check() {
  local hit; hit=$(tq_scan "$THOR_TRAINER_PATTERNS") || return 0
  refuse ZZREFUSE_trainer_running "${hit} (a trainer or its supervisor is alive: the GPU is never shared with a training job; start this after it has ended)" 14
}
tq_queue_chains() {
  local hits t=0; hits=$(tq_scan_all "$THOR_CHAIN_PATTERNS")
  if [ -z "$hits" ]; then echo "INFO queue: no r10s3 chain alive"; return 0; fi
  if [ "${THOR_READ_WAIT_CHAINS:-1}" = 0 ]; then echo "INFO queue: chains alive ($hits) and THOR_READ_WAIT_CHAINS=0: NOT waiting (the MM chose to read before them; flock arbitrates)"; return 0; fi
  if [ $DRY = 1 ]; then echo "DRY_QUEUE chains alive: $hits -> a live run WAITS for them to end (poll ${THOR_QUEUE_POLL_S}s, max ${THOR_QUEUE_MAX_S}s), then re-checks the trainer; this is a wait, never a refusal"; return 0; fi
  while [ -n "$hits" ]; do
    [ $t -lt "$THOR_QUEUE_MAX_S" ] || { echo "ZZREFUSE_queue_timeout chains still alive after ${THOR_QUEUE_MAX_S}s: $hits"; exit 12; }
    echo "ZZTHORQ_wait t=${t}s chains=$hits"; sleep "$THOR_QUEUE_POLL_S"; t=$((t + THOR_QUEUE_POLL_S)); hits=$(tq_scan_all "$THOR_CHAIN_PATTERNS")
  done
  echo "ZZTHORQ_chains_gone waited=${t}s"; tq_trainer_check
}
# tq_dep <marker> <detail> : a dependency produced by an EARLIER step of the same queue. Standalone DRY: a refusal like any other. Under the queue's DRY (THOR_QUEUE_DRY=1): planned, not a refusal.
tq_dep() { if [ "$DRY" = 1 ] && [ "${THOR_QUEUE_DRY:-0}" = 1 ]; then echo "DRY_DEP_PLANNED $1 $2 (produced by an earlier step of the queue)"; return 0; fi; refuse "$1" "$2" 10; }
tq_dep_ok() { [ "$DRY" = 1 ] && [ "${THOR_QUEUE_DRY:-0}" = 1 ]; }
