#!/bin/bash
# Detached, once: when the suite of the new commit has passed, the full run of the old recipe is paused at a checkpoint (YIELD) and chain_h2f.sh takes the machine. If the suite fails nothing is paused.
. /home/nvidia/hact/env.sh; C12=$(cut -c1-12 $H/COMMIT); say() { echo "$(date -u +%FT%TZ) $*"; }
until [ -s $H/gate/G-SUITE_$C12.json ]; do grep -qs "ZZHACT_SUITE_END rc [^0]" $H/suite_h2.out && { say "ZZSWITCH_FAIL suite"; exit 1; }; sleep 5; done
grep -q '"status": "PASS"' $H/gate/G-SUITE_$C12.json || { say "ZZSWITCH_FAIL suite record"; exit 1; }
say "suite passed for $C12; pausing Mf0"; touch $YF
for i in $(seq 1 360); do pgrep -f "[h]act2_train.py .*runs2/Mf0" >/dev/null || break; sleep 5; done
pgrep -f "[h]act2_train.py .*runs2/Mf0" >/dev/null && { rm -f $YF; say "ZZSWITCH_FAIL Mf0 did not pause"; exit 1; }
for i in $(seq 1 60); do pgrep -f "[c]hain_full.sh Mf0" >/dev/null || break; sleep 2; done
rm -f $YF; [ -s $H/runs2/Mf0/ckpt.pt ] || { say "ZZSWITCH_FAIL no checkpoint of Mf0"; exit 1; }
say "ZZSWITCH_DONE Mf0 paused: $(tail -n 1 $H/runs2/Mf0/train.log | cut -c1-160)"; exec bash $H/chain_h2f.sh
