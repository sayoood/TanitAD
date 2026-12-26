#!/bin/bash
# Detached, once: chain_h2f.sh finishes Ea0 and reads it (PREREG_HACT2F.md). At its line ZZHACT2G_READ the full run it would start next is held back (YIELD; a run that has started saves and stops), then chain_h2g.sh (PREREG_HACT2G.md) takes the machine with the commit named here.
# If that read adopts D or E, nothing is started: the new card has to be written anew on that recipe. switch_h2g.sh COMMIT
. /home/nvidia/hact/env.sh; NEW=$1; N12=${NEW:0:12}; L=$H/chain_h2f.out; say() { echo "$(date -u +%FT%TZ) $*"; }
[ -d $H/tree_$N12 ] || { say "ZZSWITCH_FAIL no tree $N12"; exit 2; }
until grep -qE "ZZHACT2G_READ|ZZHACT2G_FAIL" $L; do sleep 1; done
touch $YF; say "held back: $(grep -E 'ZZHACT2G_READ|ZZHACT2G_FAIL' $L | tail -n 1 | cut -c1-700)"
for i in $(seq 1 600); do pgrep -f "[c]hain_h2f.sh" >/dev/null || break; sleep 1; done
pgrep -f "[c]hain_h2f.sh" >/dev/null && { rm -f $YF; say "ZZSWITCH_FAIL chain_h2f.sh is still there"; exit 1; }
rm -f $YF; grep -q "ZZHACT2G_READ M" $L || { say "ZZSWITCH_HAND the read did not leave the parent as the recipe"; exit 3; }
echo $NEW > $H/COMMIT.tmp && mv $H/COMMIT.tmp $H/COMMIT
say "ZZSWITCH_DONE commit $N12"; exec bash $H/chain_h2g.sh
