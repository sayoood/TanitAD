#!/bin/bash
# Once, detached: the teacher arm again after the repair of its launch check. Starts chain_teach.sh (under the name chain_dose.sh) when the suite of COMMIT.teach has passed and the lever check has passed for a teacher and for the student on the real packs (dvb_real.sh). Else nothing is started.
H=/home/nvidia/hact; C12=$1; say() { echo "$(date -u +%FT%TZ) $*"; }; no() { say "ZZSTART_FAIL $*"; exit 1; }
[ "$(cut -c1-12 $H/COMMIT.teach)" = "$C12" ] || no commit
until grep -qs ZZHACT_SUITE_END $H/suite_teach.out && grep -qs "ZZDVB_END\|ZZDVB_FAIL" $H/sim/dvb.out; do sleep 5; done
grep -q '"status": "PASS"' $H/gate/G-SUITE_$C12.json 2>/dev/null || no "suite $(tail -n 1 $H/suite_teach.out)"
for n in Of0 If0; do grep "ZZDVB $n PASS" $H/sim/dvb.out | grep -q '"caught": true' || no "lever check $n: $(grep "ZZDVB $n" $H/sim/dvb.out | cut -c1-400)"; done
pgrep -f "^bash $H/chain_dose.sh" > /dev/null && no "a chain of this name runs"
mv $H/chain_dose.out $H/chain_dose.3.out; cp $H/chain_teach.sh $H/chain_dose.sh.tmp && mv $H/chain_dose.sh.tmp $H/chain_dose.sh
(setsid nohup bash $H/chain_dose.sh > $H/chain_dose.out 2>&1 < /dev/null &); sleep 2; say "ZZSTART_OK $(pgrep -f "^bash $H/chain_dose.sh" | tr '\n' ' ')"
