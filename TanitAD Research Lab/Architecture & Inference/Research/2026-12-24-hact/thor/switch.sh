#!/bin/bash
# switch.sh OLD_PID MORE_PID: as soon as the running chain_every.sh has written the reading Uf0six_d, it is replaced by the version that lets the plan maker in between two reading steps. Finished steps are skipped by the chain itself.
cd /home/nvidia/hact || exit 1; P=$1; M=$2; say() { echo "$(date -u +%FT%TZ) $*"; }
python3 - <<'PY'
import os
s = "every/chain_every.sh"; t = open(s, encoding="utf-8").read()
def sub(a, b, n):
    global t
    assert t.count(a) == n, (a, t.count(a)); t = t.replace(a, b)
sub("guard() { # while it trains", "yield_() { asks && { free_; turn; }; return 0; }      # between two reading steps the plan maker of the new moments gets its turn\nguard() { # while it trains", 1)
sub("[ -s $I/$o.npz ] && return 0; lock", "[ -s $I/$o.npz ] && return 0; yield_; lock", 1)
sub("[ -s $LK/$o.npz ] && return 0; lock", "[ -s $LK/$o.npz ] && return 0; yield_; lock", 1)
sub("]; then lock; $PY $K/", "]; then yield_; lock; $PY $K/", 2)
open("every/chain_every.new", "w", encoding="utf-8", newline="\n").write(t)
PY
[ -s every/chain_every.new ] && bash -n every/chain_every.new || { say ZZSWITCH_FAIL syntax; exit 1; }
[ "${1:-}" = only_edit ] && { diff every/chain_every.sh every/chain_every.new; exit 0; }
[ "$(ps -o args= -p $P)" = "bash every/chain_every.sh" ] && [ "$(ps -o args= -p $M)" = "bash more/chain_more.sh" ] || { say ZZSWITCH_FAIL other processes; exit 1; }
g=$(ps -o pgid= -p $P | tr -d ' '); say "ZZSWITCH_WAITS chain $P, group $g: $(pgrep -g $g | wc -l) processes"
until grep -q "ZZEVERY_ALONE Uf0six_d" chain_every.out; do kill -0 $P 2>/dev/null || { say ZZSWITCH_FAIL the chain is gone; exit 1; }; sleep 3; done
. env.sh > /dev/null 2>&1; k0=$(sed 's/.*"token": "//; s/".*//' $W/gpu_token.lock); n=$(wc -l < chain_every.out); kill -STOP $M; kill -TERM -- -$g; for i in $(seq 30); do sleep 1; [ -z "$(pgrep -g $g)" ] && break; done; [ -z "$(pgrep -g $g)" ] || { say "still there: $(pgrep -a -g $g | cut -c1-100)"; kill -KILL -- -$g; sleep 2; }
sleep 2; [ -n "$k0" ] && grep -qs "$k0" $W/gpu_token.lock && { say "old token still there, released"; R7_GPU_LOCK=$W/gpu_token.lock $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$k0')"; }
python3 - $n <<'PY'
import sys
f = "chain_every.out"; n = int(sys.argv[1]); b = open(f, "rb").read(); p = 0
for _ in range(n): p = b.index(b"\n", p) + 1
with open(f, "r+b") as h:
    k = b.find(b"ZZEVERY_FAIL", p)
    while k >= 0: h.seek(k); h.write(b"ZZEVERY_SWAP"); k = b.find(b"ZZEVERY_FAIL", k + 5)
PY
mv every/chain_every.sh every/chain_every_v1.sh && mv every/chain_every.new every/chain_every.sh; . env.sh > /dev/null 2>&1; say "token file: $(cat $W/gpu_token.lock 2>/dev/null | cut -c1-200)"
(setsid nohup bash every/chain_every.sh >> chain_every.out 2>&1 < /dev/null &); sleep 20; kill -CONT $M; say "ZZSWITCH_DONE $(pgrep -af '^bash every/chain_every.sh' | head -1)"; tail -n 4 chain_every.out | cut -c1-300
