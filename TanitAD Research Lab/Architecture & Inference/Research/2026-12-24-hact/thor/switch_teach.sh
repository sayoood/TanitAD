#!/bin/bash
# Once, detached (PI, 2026-12-27: "Yes, teacher first"): when the suite of the teacher arm's commit has passed, the second training seed Tf1 is laid aside at a saved step, my chain_sim.sh is stopped while it only waits for scenes, and the teacher arm runs (chain_teach.sh under the name chain_dose.sh), then chain_sim.sh, third version, which waits for it. If the suite fails nothing is touched.
H=/home/nvidia/hact; C12=$1; YF=$H/YIELD; say() { echo "$(date -u +%FT%TZ) $*"; }; no() { rm -f $YF; say "ZZFIX_FAIL $*"; exit 1; }
[ "$(cut -c1-12 $H/COMMIT.teach)" = "$C12" ] && [ -s $H/sim/chain_sim.v3.sh ] && [ -s $H/chain_teach.sh ] || no start
until grep -qs ZZHACT_SUITE_END $H/suite_teach.out; do sleep 10; done
grep -q '"status": "PASS"' $H/gate/G-SUITE_$C12.json 2>/dev/null || no "suite $(tail -n 1 $H/suite_teach.out)"
[ ! -e $H/runs2/Zf0/ckpt.pt ] && ! pgrep -f "[h]act2_train.py.*runs2/Zf0" > /dev/null || no "the long run has started"
p=$(pgrep -o -f "^bash $H/chain_sim.sh"); [ -n "$p" ] || no "no chain"; say "suite passed; laying Tf1 aside (chain $p)"
if pgrep -f "[h]act2_train.py.*runs2/Tf1" > /dev/null; then touch $YF; for k in $(seq 90); do grep -q "ZZSIMRUN_ASIDE Tf1" $H/chain_sim.out && break; sleep 5; done; grep -q "ZZSIMRUN_ASIDE Tf1" $H/chain_sim.out || no "Tf1 did not stop"; fi
rm -f $YF; [ -s $H/runs2/Tf1/ckpt.pt ] || no "no saved step"
if grep -q ZZSIM_CHAIN_DONE $H/sim/chain0.out; then no "all scenes are ready, the chain is past its wait"; fi
kill $p; for k in $(seq 24); do pgrep -f "^bash $H/chain_sim.sh" > /dev/null || break; sleep 5; done; pgrep -f "^bash $H/chain_sim.sh" > /dev/null && no "the chain did not stop"
say "aside: $(tail -n 1 $H/runs2/Tf1/metrics.jsonl | cut -c1-60)"
mv $H/chain_sim.out $H/chain_sim.2.out; mv $H/chain_dose.out $H/chain_dose.2.out; mv $H/chain_dose.sh $H/sim/chain_dose.v1.sh; cp $H/chain_teach.sh $H/chain_dose.sh; cp $H/sim/chain_sim.v3.sh $H/chain_sim.sh.tmp; mv $H/chain_sim.sh.tmp $H/chain_sim.sh
for k in $(seq 90); do [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')" = 0 ] && break; sleep 5; done
(setsid nohup bash $H/chain_dose.sh > $H/chain_dose.out 2>&1 < /dev/null &); sleep 3; (setsid nohup bash $H/chain_sim.sh > $H/chain_sim.out 2>&1 < /dev/null &); sleep 5; say "ZZFIX_STARTED $(pgrep -f "^bash $H/chain_(dose|sim).sh" | tr '\n' ' ')"
