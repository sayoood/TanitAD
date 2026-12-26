#!/bin/bash
# Dev-box watcher (MM 2026-12-16): exits when the Thor kit driver's status file shows ALLDONE or STOP, or after 9 h. Reads only the status file.
ST=/home/nvidia/r8ns/nt/r10rl_kit/run_33ee4facb750.status
end=$(( $(date +%s) + 9*3600 ))
while [ "$(date +%s)" -lt "$end" ]; do
  s=$(ssh -n -o BatchMode=yes -o ConnectTimeout=20 tanitad-thor-wifi "cat $ST 2>/dev/null" | tr -d '\r' | awk '/START driver/{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}')   # only the LATEST driver run
  if echo "$s" | grep -q -E "ZZR10RLKIT-(ALLDONE|STOP)"; then echo "$s"; echo "WATCH-END"; exit 0; fi
  sleep 300
done
echo "$s"; echo "WATCH-TIMEOUT 9h"
