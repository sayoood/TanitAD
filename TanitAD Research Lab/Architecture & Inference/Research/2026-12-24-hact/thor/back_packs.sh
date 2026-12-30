#!/bin/bash
# brings the label packs (no pictures) of the new moments back to the Thor, into open/packs, and checks each by sha256
D=/f/TanitAD-scratch/hact_open_keep; R=/home/nvidia/hact/open/packs; T=tanitad-thor
cd "$D" || exit 1
timeout 60 ssh -o ConnectTimeout=20 $T "mkdir -p $R" </dev/null
for k in 1 2 3 4 5; do
  have=$(timeout 60 ssh $T "cd $R && ls" </dev/null)
  need=$(ls cam_*.pack.npz | grep -vxF -f <(echo "$have"; echo none)); [ -z "$need" ] && break
  echo "$need" | split -l 20 - /tmp/bp_$$.
  for b in /tmp/bp_$$.*; do tar cf - $(cat $b) | timeout 900 ssh -o ServerAliveInterval=10 $T "mkdir -p $R.part && tar xf - -C $R.part && mv $R.part/*.npz $R/" || echo "again $b"; rm -f "$b"; done
done
cat cam_*.sha | tr -d '\\' | grep 'pack.npz' | sed 's/ \*/  /' | timeout 300 ssh $T "cd $R && sha256sum -c --quiet - && echo ZZBACK_OK \$(ls | wc -l)" || echo ZZBACK_BAD
