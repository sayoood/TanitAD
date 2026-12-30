#!/bin/bash
# floor: 9 GB for the last round (all plans made), or MINF
# back_pics.sh PARTS: brings the pictures of these parts of the new moments (open/new_plans.sh gpu names K) back to the Thor, archive by archive, checks each by sha256, then says so with open/keep/PART_K.ok. Stops at 12 GB free on the Thor.
D=/f/TanitAD-scratch/hact_open_keep; R=/home/nvidia/hact/open/keep; T=tanitad-thor; cd "$D" || exit 1
for k in "$@"; do for n in $(timeout 60 ssh $T "bash /home/nvidia/hact/open/new_plans.sh gpu names $k" </dev/null | tr ',' ' '); do
    want=$(tr -d '\\' < $n.sha | awk '/pics.bin/ {print $1}'); [ ${#want} = 64 ] || { echo "ZZBACKPICS_FAIL $n has no sum"; exit 1; }
    for q in 1 2 3 4 5 6; do
      s=$(timeout 200 ssh -o ConnectTimeout=20 $T "cd $R && [ -s $n.pics.bin ] && sha256sum $n.pics.bin | cut -c1-64; df --output=avail -BG /home | tail -n 1 | tr -dc 0-9" </dev/null) || { sleep 60; continue; }
      [ "$(head -n 1 <<< "$s")" = "$want" ] && break
      [ "$(tail -n 1 <<< "$s")" -ge ${MINF:-9} ] || { echo "$(date -u +%FT%TZ) ZZBACKPICS_FULL at $n"; exit 2; }
      timeout 1500 ssh -o ServerAliveInterval=10 $T "cat > $R/$n.pics.bin.part && mv $R/$n.pics.bin.part $R/$n.pics.bin" < $n.pics.bin || sleep 60
    done; [ $q = 6 ] && { echo "ZZBACKPICS_FAIL $n"; exit 1; }; done
  timeout 60 ssh $T "touch $R/PART_$k.ok" </dev/null; echo "$(date -u +%FT%TZ) ZZBACKPICS_PART $k"; done; echo ZZBACKPICS_END
