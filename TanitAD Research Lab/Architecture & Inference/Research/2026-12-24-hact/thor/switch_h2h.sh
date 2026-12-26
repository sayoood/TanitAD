#!/bin/bash
# Detached, once: the full run of the parent (Mf0, chain_h2g.sh) saves itself and stops (YIELD), then chain_h2h.sh (PREREG_HACT2H.md) takes the machine with the commit named here. Mf0 has not been read. switch_h2h.sh COMMIT
. /home/nvidia/hact/env.sh; NEW=$1; N12=${NEW:0:12}; say() { echo "$(date -u +%FT%TZ) $*"; }
[ -d $H/tree_$N12 ] && [ ! -e $H/runs2/Mf0/final.pt ] || { say "ZZSWITCH_FAIL no tree $N12, or Mf0 is finished"; exit 2; }
until grep -q '"status": "PASS"' $H/gate/G-SUITE_$N12.json 2>/dev/null; do grep -qs "ZZHACT_SUITE_END rc [^0]" $H/suite_h2.out && { say "ZZSWITCH_FAIL suite"; exit 1; }; sleep 5; done
touch $YF; say "asked Mf0 to save and stop"
for i in $(seq 1 600); do pgrep -f "[c]hain_h2g.sh" >/dev/null || break; sleep 1; done
rm -f $YF; pgrep -f "[c]hain_h2g.sh" >/dev/null && { say "ZZSWITCH_FAIL chain_h2g.sh is still there"; exit 1; }
say "$(tail -n 1 $H/runs2/Mf0/train.log)"; tail -n 1 $H/runs2/Mf0/train.log | grep -q ZZHACT_YIELD || { say "ZZSWITCH_FAIL Mf0 did not save"; exit 1; }
echo $NEW > $H/COMMIT.tmp && mv $H/COMMIT.tmp $H/COMMIT; echo o > $H/VIEWS_H2
say "ZZSWITCH_DONE commit $N12"; exec bash $H/chain_h2h.sh
