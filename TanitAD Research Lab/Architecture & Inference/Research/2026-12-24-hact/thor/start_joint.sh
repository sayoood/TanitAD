#!/bin/bash
# starts chain_joint.sh once the test record of its commit is there and passed, and its dry call names no refusal
H=/home/nvidia/hact; cd $H; C=$(cat COMMIT.joint); C12=${C:0:12}
until grep -q "ZZHACT_SUITE_END" gate/suite_joint.out; do sleep 10; done
grep -q "ZZHACT_SUITE_END rc 0" gate/suite_joint.out && grep -q '"status": "PASS"' gate/G-SUITE_$C12.json || { echo "ZZSTART_JOINT not started: the test record did not pass"; exit 1; }
DRY=1 bash chain_joint.sh > chain_joint.dry 2>&1; grep -q "^refusals \[\]" chain_joint.dry || { echo "ZZSTART_JOINT not started: $(tail -n 1 chain_joint.dry | cut -c1-300)"; exit 1; }
[ -e chain_joint.out ] && { echo "ZZSTART_JOINT it was started before"; exit 1; }
(setsid nohup bash $H/chain_joint.sh > chain_joint.out 2>&1 < /dev/null &); sleep 3; echo "ZZSTART_JOINT started: $(tail -n 1 chain_joint.out | cut -c1-200)"
