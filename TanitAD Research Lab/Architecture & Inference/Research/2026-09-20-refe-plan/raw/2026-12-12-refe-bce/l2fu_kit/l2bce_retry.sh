# Sourced by l2bce_chain.sh: run a stage again after a MEMORY failure only (2026-12-14T03:09Z: this PC ran out of commit and killed L2_BCE at step 1,837 of 2,000).  Any other failure still stops the chain.
MEMRX='Insufficient memory|MemoryError|[Oo]ut of memory|bad_alloc|badbit|WinError 1455|paging file|Auslagerungsdatei|not enough memory'
mem_fail() { tail -n 40 "$1" | grep -qaE "$MEMRX"; }
last_state() { local s; s=$(ls "$1"/state/state_*.json 2> /dev/null | grep -oE 'state_[0-9]+' | grep -oE '[0-9]+' | sort -n | tail -n 1); [ -n "$s" ] && echo $((10#$s)) || echo 0; }
# $1 = run folder, $2 = log, $3.. = command that trains once (gate, lock and log are its business).  Continues from <run>/state while each attempt gets further than the one before.
train_retry() {
  local od=$1 log=$2 rc s last=0 n=0; shift 2
  while :; do
    "$@"; rc=$?; [ $rc -eq 0 ] && return 0
    s=$(last_state "$od"); n=$((n+1)); cp "$log" "${log%.log}_attempt$n.log"
    mem_fail "$log" || { say "attempt $n failed, rc $rc, not a memory failure"; return $rc; }
    [ "$s" -gt "$last" ] || { say "attempt $n ran out of memory with no new saved state (last $last)"; return $rc; }
    last=$s; say "attempt $n ran out of memory (rc $rc): continuing from the state at step $s"; sleep "${RETRY_SLEEP:-120}"
  done
}
# $1 = output folder, $2 = log, $3 = folder for partial outputs, $4.. = command.  Scoring has no resume: a memory failure moves the partial output aside and starts again, at most 3 attempts.
oof_retry() {
  local od=$1 log=$2 as=$3 rc n=0; shift 3
  while :; do
    "$@"; rc=$?; [ $rc -eq 0 ] && return 0
    n=$((n+1)); cp "$log" "${log%.log}_attempt$n.log"; { mem_fail "$log" && [ $n -lt 3 ]; } || return $rc
    [ -e "$od" ] && mv "$od" "$as/oof_attempt$n"; say "scoring attempt $n ran out of memory (rc $rc): starting it again"; sleep "${RETRY_SLEEP:-120}"
  done
}
# Memory gates from MEASURED peaks (mm/commitlog/commit_20261202T1835.tsv, 2-minute samples of Level 2's own runs): training 12,224 MB, scoring 7,579 MB, each x 1.1.  l2_env.sh uses one estimate (10,700) for both: too low for training, too high for scoring.
need_mb() { case "$1" in train_*) echo 13500;; oof) echo 8400;; mint_*) echo "${L2_MINT_COMMIT_MB:-8800}";; *) echo 6000;; esac; }
# 2026-12-16 (MM): train_x waited 10 h at 13,500 MB while free commit peaked at 10,659 MB.  The page file is auto-managed: Windows grows it on demand, so
# free commit stays low and understates the room.  For train_* and oof the gate counts the room the page file can still grow into (C: free above a 10 GB floor),
# and still needs a real free floor (train 8,000 MB, oof 6,000 MB).  On 12-14 the page file grew 20 -> 47 GB without a failure until C: was nearly full.
memgate() {   # $1 tag
  local ok=0 f c n=0 need eff floor; need=$(need_mb "$1")
  case "$1" in train_*) floor=8000;; oof) floor=6000;; *) floor=;; esac
  while [ $ok -lt 3 ]; do
    f=$(fm); eff=${f:-0}; c=
    if [ -n "$floor" ]; then c=$(df -Pk /c | awk 'NR==2{print int($4/1024)}'); [ "${c:-0}" -gt 10240 ] && eff=$(( ${f:-0} + c - 10240 )); [ "${f:-0}" -lt "$floor" ] && eff=0; fi
    [ "$eff" -ge "$need" ] && ok=$((ok+1)) || ok=0
    n=$((n+1)); [ $((n % 30)) -eq 1 ] && say "memgate $1: commit free ${f:-?} MB, C: ${c:--} MB, effective $eff (need $need, floor ${floor:--}) ok $ok/3"
    [ $ok -lt 3 ] && sleep 20
  done
}
