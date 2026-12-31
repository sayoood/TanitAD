#!/bin/bash
# MM 2026-12-13: wakes the MM when one of the three S3 label chains refuses / dies, when all three are done, or when the read starter leaves its waiting state
bad=0
while :; do
  o=$(timeout 60 ssh -n -o BatchMode=yes -o ConnectTimeout=20 tanitad-thor 'cd /home/nvidia/r8ns/nt/labels/r10_s3 && for c in wp10 hier_aux e5; do f=${c}_chain.status; l=$(tail -n 1 $f | cut -c1-260); n=$(ps -eo args | grep -c "^bash ./r10s3_${c}_chain.sh RUN"); d=$(grep -cE "ZZ(WP10|HIERAUX|E5)-DONE" $f); r=$(echo "$l" | grep -c "REFUSE"); echo "C $c alive=$n done=$d refuse=$r $l"; done; tail -n 1 /home/nvidia/r8ns/podxfer/thor_reads.status | cut -c1-260' 2>/dev/null)
  if [ -z "$o" ]; then bad=$((bad + 1)); [ $bad -ge 24 ] && { echo "THOR UNREACHABLE for 2 h"; exit 0; }
  else bad=0
    echo "$o" | grep -q "refuse=1" && { echo "CHAIN REFUSED"; echo "$o"; exit 0; }
    echo "$o" | grep -qE "alive=0 done=0" && { echo "CHAIN DIED"; echo "$o"; exit 0; }
    echo "$o" | grep -qE "^C e5 .*done=1" && { echo "CHAINS ALL DONE"; echo "$o"; exit 0; }
    echo "$o" | tail -n 1 | grep -qE "ZZREADS-(FIRE|REFUSE|GIVEUP|STOP)" && { echo "READS MOVED"; echo "$o"; exit 0; }
  fi
  sleep 300
done
