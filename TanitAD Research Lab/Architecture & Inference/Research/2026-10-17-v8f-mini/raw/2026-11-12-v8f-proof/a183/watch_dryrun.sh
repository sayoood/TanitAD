#!/bin/bash
# wakes the coordinator when the ADD183 pod dry run has written both B and C verdicts (or no a183 process is left)
while true; do
  out=$(timeout 60 bash F:/TanitAD-scratch/v8proof/pod/pssh.sh "cd /workspace/v8proof/a183/dryrun && python3 -c \"import json;d=json.load(open('RESULT.json'));ks=[k for k in d if k.startswith(('B_','C_')) and k.endswith('bad')];print('KEYS',len(ks),{k:d[k] for k in ks})\"; n=\$(ps -eo args | grep -c '[a]183/tree_a183'); echo PROCS \$n" < /dev/null 2>/dev/null)
  k=$(echo "$out" | sed -n 's/^KEYS \([0-9]*\).*/\1/p'); p=$(echo "$out" | sed -n 's/^PROCS \([0-9]*\)/\1/p')
  if [ "${k:-0}" -ge 2 ] || { [ -n "$p" ] && [ "$p" = 0 ]; }; then echo "EVENT $(date -u +%FT%TZ)"; echo "$out"; exit 0; fi
  sleep 300
done
