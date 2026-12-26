#!/bin/bash
# Detached, once: when the full run Mf0 (chain_h2h.sh) has finished training, its picks and its read go on, Mf1 does not start (YIELD), and chain_h2i.sh (PREREG_HACT2I.md) takes the machine with the commit named here. switch_h2i.sh COMMIT
. /home/nvidia/hact/env.sh; NEW=$1; N12=${NEW:0:12}; O=$H/switch_h2h.out; say() { echo "$(date -u +%FT%TZ) $*"; }
[ -d $H/tree_$N12 ] || { say "ZZSWITCH_FAIL no tree $N12"; exit 2; }
until [ -e $H/runs2/Mf0/final.pt ]; do pgrep -f "[c]hain_h2h.sh" >/dev/null || { say "ZZSWITCH_FAIL chain_h2h.sh ended before Mf0"; exit 1; }; sleep 5; done
touch $YF; say "Mf0 has finished; its read goes on, Mf1 is held back"
for i in $(seq 1 3600); do pgrep -f "[c]hain_h2h.sh" >/dev/null || break; sleep 1; done
rm -f $YF; pgrep -f "[c]hain_h2h.sh" >/dev/null && { say "ZZSWITCH_FAIL chain_h2h.sh is still there"; exit 1; }
grep -q "ZZHACT2I_FULL0 Mf0 is read" $O && [ -s $H/work2/infer/Mf0_r1s0.npz ] || { tail -n 2 $O; say "ZZSWITCH_FAIL Mf0 was not read"; exit 1; }
until grep -q '"status": "PASS"' $H/gate/G-SUITE_$N12.json 2>/dev/null; do grep -qs "ZZHACT_SUITE_END rc [^0]" $H/suite_h2.out && { say "ZZSWITCH_FAIL suite"; exit 1; }; sleep 5; done
echo $NEW > $H/COMMIT.tmp && mv $H/COMMIT.tmp $H/COMMIT; echo o > $H/VIEWS_H2
say "ZZSWITCH_DONE commit $N12"; exec bash $H/chain_h2i.sh
