#!/bin/bash
# Thor, MM 4a3d05 2026-11-29: start the refcv9 D1 early read (Thor half) the moment D1 (r9e3-K2DC02-d1, af1ce565, 30,000 -> 36,000) has ended
# cleanly. A script polls, not a model turn. It launches ONLY when all of these hold:
#   the af1ce565 chain segment has ALLDONE and no STOP / PAUSED / FAIL line; the trainer pid is dead; summary.json says done, final_step 36000,
#   zerograd PASS; ZEROGRAD_FAIL.json absent; model_ema.pt nonempty; D1_READ does not exist yet.
# The roll then takes the Thor GPU lock itself and requires the GPU to be empty (r9e2_roll.sh). Read tree: read_tree_57abcfe2bb8d_d1 (blob-checked).
# Log: /home/nvidia/r8ns/r9e3/d1read/WAITER.log   Roll log: /home/nvidia/r8ns/r9e3/runs/D1_READ.log   Status: /home/nvidia/r8ns/r9e3/runs/D1_READ/ROLL_STATUS.txt
set -u
R=/home/nvidia/r8ns/r9e3; D=/home/nvidia/r8ns/r9e3/d1read; RUN=/home/nvidia/r8ns/r9e3/runs/r9e3-K2DC02-d1
S=/home/nvidia/r8ns/r9e3/gate3/CHAIN_STATUS.txt; LOG=/home/nvidia/r8ns/r9e3/d1read/WAITER.log
TREE=/home/nvidia/r8ns/r9e3/read_tree_57abcfe2bb8d_d1
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
say "WAITER-START pid $$"
for i in $(seq 1 480); do
  N=$(grep -n "START commit af1ce5655397" $S | tail -1 | cut -d: -f1)
  SEG=$(tail -n +$N $S)
  if echo "$SEG" | grep -qE " STOP|K2DC02_d1-(PAUSED|FAIL)"; then say "WAITER-HOLD the chain segment ended without a clean finish: $(echo "$SEG" | grep -E " STOP|K2DC02_d1-(PAUSED|FAIL)" | tail -1)"; exit 2; fi
  echo "$SEG" | grep -q " ALLDONE " && break
  sleep 60
done
echo "$SEG" | grep -q " ALLDONE " || { say "WAITER-HOLD no ALLDONE after 8 h"; exit 2; }
say "SEEN ALLDONE: $(echo "$SEG" | grep " ALLDONE " | tail -1)"
p=$(cat $RUN/train.pid 2>/dev/null); if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then say "WAITER-HOLD trainer pid $p still alive"; exit 2; fi
python3 -I $D/d1_summary_check.py $RUN 36000 >> "$LOG" 2>&1 || { say "WAITER-HOLD summary / zerograd check did not pass"; exit 2; }
[ ! -e $RUN/ZEROGRAD_FAIL.json ] || { say "WAITER-HOLD ZEROGRAD_FAIL.json present"; exit 2; }
[ -s $RUN/model_ema.pt ] || { say "WAITER-HOLD model_ema.pt missing"; exit 2; }
[ ! -e $R/runs/D1_READ ] || { say "WAITER-HOLD $R/runs/D1_READ already exists"; exit 2; }
say "model_ema.pt $(stat -c '%s B %y' $RUN/model_ema.pt)"
export R9E2_TREE=$TREE
source $TREE/stack/ops/r9d1_read/r9d1_read_env.thor.sh K2DC02 || { say "WAITER-HOLD env source rc $?"; exit 2; }
say "LAUNCH roll: K0=$R9E2_K0_RUN K2=$R9E2_K2_RUN OUT=$R9E2_OUT TREE=$R9E2_TREE OPS=$R9E2_OPS D1=$R9E2_D1_MODE"
nohup setsid bash $R9E2_OPS/r9e2_roll.sh < /dev/null > $R9E2_OUT.log 2>&1 &
say "LAUNCHED roll pid $!"
