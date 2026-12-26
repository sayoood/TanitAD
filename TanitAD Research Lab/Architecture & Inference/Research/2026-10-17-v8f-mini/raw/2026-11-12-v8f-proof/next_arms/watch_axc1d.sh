#!/usr/bin/env bash
# watch_axc1d.sh : polls the AXC1D pod chain (run_axc1d) every 5 min; prints one EVENT line and exits on DONE, STOP or a dead chain.
# The chain process is matched by the exact token pod/axc1d_chain.py on a python command line; the token is assembled inside the remote command
# so the command line of this probe never contains it whole (the probe cannot count itself).
P=F:/TanitAD-scratch/v8proof/pod/pssh.sh
REMOTE='n=axc1d; s="pod/${n}_chain.py"; R=/workspace/v8proof/run_axc1d; c=$(ps -eo args | awk -v s="$s" '"'"'$1 ~ /python/ {for(i=2;i<=NF;i++) if($i==s){c++; break}} END{print c+0}'"'"'); if [ -e $R/AXC1D_CHAIN.DONE ]; then echo DONE; elif [ -e $R/STOP.txt ]; then echo STOP $(head -c 300 $R/STOP.txt); elif [ "$c" -ge 1 ]; then echo ALIVE $c; else echo DEAD $(tail -n 2 $R/logs/chain.log 2>/dev/null | tr "\n" " "); fi'
while :; do
  s=$(timeout 90 bash $P "$REMOTE" 2>/dev/null | tail -n 1)
  case "$s" in
    DONE*|STOP*|DEAD*) echo "EVENT AXC1D_$s"; exit 0 ;;
  esac
  sleep 300
done
