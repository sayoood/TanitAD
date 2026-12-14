#!/bin/bash
# Self-test of l2bce_retry.sh with a stand-in trainer (no GPU, no python).  test_retry.sh <empty work folder>
set -u; W=$1; HERE=$(cd "$(dirname "$0")" && pwd); source $HERE/l2bce_retry.sh; RETRY_SLEEP=0; F=0
say() { echo "$*" >> $W/say.log; }
ok() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: got '$2' want '$3'"; F=1; fi; }
fresh() { C=$W/$1; mkdir -p $C/run/state $C/aside; N=0; L=$C/t.log; : > $W/say.log; }
OOM="cv2.error: (-4:Insufficient memory) Failed to allocate 6220800 bytes"
st() { echo x > "$C/run/state/state_$1.json"; }
# 1 fails twice on memory with progress, then finishes
fresh a; t() { N=$((N+1)); case $N in 1) st 01800; echo "$OOM" > $L; return 1;; 2) rm "$C/run/state/state_01800.json"; st 01850; echo "MemoryError" > $L; return 1;; *) echo fine > $L; return 0;; esac; }
train_retry $C/run $L t; ok "resumes after two memory failures" "$? $N" "0 3"; ok "octal-safe step" "$(last_state $C/run)" 1850; ok "both logs kept" "$(ls $C/t_attempt*.log | wc -l | tr -d ' ')" 2
# 2 the same saved step twice: stop, do not loop
fresh b; t() { N=$((N+1)); st 00050; echo "$OOM" > $L; return 1; }; train_retry $C/run $L t; ok "stops without progress" "$? $N" "1 2"
# 3 memory failure before the first state: stop
fresh c; t() { N=$((N+1)); echo "$OOM" > $L; return 1; }; train_retry $C/run $L t; ok "stops with no state" "$? $N" "1 1"
# 4 another kind of failure is never retried, even with a state (and 1455 in a pace line is not a memory failure)
fresh d; t() { N=$((N+1)); st 00100; printf 'step 100/2000 1455s\nRuntimeError: the trunk changed\n' > $L; return 3; }; train_retry $C/run $L t; ok "other failures stop the chain" "$? $N" "3 1"
# 5 scoring: partial output aside, at most 3 attempts; another failure stops at once
fresh e; t() { N=$((N+1)); mkdir -p $C/oof; echo $N > $C/oof/p; echo "$OOM" > $L; return 1; }; oof_retry $C/oof $L $C/aside t; ok "scoring stops after 3" "$? $N $(ls $C/aside | wc -l | tr -d ' ')" "1 3 2"
fresh f; t() { N=$((N+1)); [ $N = 2 ] && return 0; mkdir -p $C/oof; echo "$OOM" > $L; return 1; }; oof_retry $C/oof $L $C/aside t; ok "scoring restarts once" "$? $N" "0 2"
fresh g; t() { N=$((N+1)); echo "KeyError: x" > $L; return 1; }; oof_retry $C/oof $L $C/aside t; ok "scoring stops on another failure" "$? $N" "1 1"
[ $F = 0 ] && echo ZZRETRY_OK || { echo ZZRETRY_FAIL; exit 1; }
