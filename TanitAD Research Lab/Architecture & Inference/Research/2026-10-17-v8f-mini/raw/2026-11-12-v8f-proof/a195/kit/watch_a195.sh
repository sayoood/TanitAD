#!/usr/bin/env bash
# watch_a195.sh PATTERN [MAX_MIN] -- polls box 2's a195 chain every 60 s; exits 0 when chain.log holds a line matching PATTERN (grep -E),
# exits 2 on STOP.txt, 3 on A195_CHAIN.DONE, 4 after MAX_MIN minutes (default 720). Prints the last log lines on exit.
pat=$1; max=${2:-720}; n=0
while :; do
  out=$(ssh -o ServerAliveInterval=30 -o ConnectTimeout=30 tanitad-box2 "type D:\\tanitad\\a195\\chain.log & if exist D:\\tanitad\\a195\\STOP.txt (echo ZZSTOPFILEZZ & type D:\\tanitad\\a195\\STOP.txt) & if exist D:\\tanitad\\a195\\A195_CHAIN.DONE echo ZZDONEFILEZZ" 2>/dev/null | tr -d '\r')
  if printf '%s\n' "$out" | grep -q '^ZZSTOPFILEZZ'; then printf '%s\n' "$out" | tail -8; exit 2; fi
  if printf '%s\n' "$out" | grep -q '^ZZDONEFILEZZ'; then printf '%s\n' "$out" | tail -8; exit 3; fi
  if printf '%s\n' "$out" | grep '^\[a195' | grep -qE "$pat"; then printf '%s\n' "$out" | tail -8; exit 0; fi
  n=$((n+1)); [ "$n" -ge "$max" ] && { printf '%s\n' "$out" | tail -5; exit 4; }
  sleep 60
done
