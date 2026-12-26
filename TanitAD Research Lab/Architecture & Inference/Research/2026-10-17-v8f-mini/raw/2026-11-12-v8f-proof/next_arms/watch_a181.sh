#!/bin/bash
# watch_a181.sh -- polls the ADD181 chain on the pod; prints ONE EVENT line and exits on SMOKE_DONE, STOP, DONE, or a dead chain pid.
# usage: bash watch_a181.sh [--skip-smoke]   (with --skip-smoke a SMOKE_DONE alone is not an event; use it for the second watch)
SSH="bash /f/TanitAD-scratch/v8proof/pod/pssh.sh"
R=/workspace/v8proof/run_a181
SKIP=0; [ "$1" = "--skip-smoke" ] && SKIP=1
while true; do
  out=$($SSH "R=$R; pid=\$(cat \$R/chain.pid 2>/dev/null); alive=0; [ -n \"\$pid\" ] && kill -0 \$pid 2>/dev/null && alive=1
    if [ -f \$R/STOP.txt ]; then echo \"STOP \$(head -c 400 \$R/STOP.txt)\"
    elif [ -f \$R/A181_CHAIN.DONE ]; then echo \"DONE \$(cat \$R/GPU_LEDGER.json 2>/dev/null | tr -d ' \n' | head -c 600)\"
    elif [ -f \$R/SMOKE_DONE ] && [ $SKIP = 0 ]; then echo \"SMOKE_DONE \$(cat \$R/SMOKE_DONE | head -c 500)\"
    elif [ \$alive = 0 ]; then echo \"DEAD chain pid \$pid not running; last: \$(tail -1 \$R/logs/chain.log | head -c 300)\"
    else echo WAIT; fi" 2>/dev/null)
  case "$out" in
    ""|WAIT) ;;
    *) echo "EVENT $(date -u +%FT%TZ) $out"; exit 0;;
  esac
  sleep 300
done
