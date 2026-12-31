#!/bin/bash
# starts chain_own.sh once the test record of its commit is there and passed, and its dry call names no refusal
H=/home/nvidia/hact; cd $H; C=$(cat COMMIT.own); C12=${C:0:12}
until grep -q "ZZHACT_SUITE_END" gate/suite_own.out; do sleep 10; done
grep -q "ZZHACT_SUITE_END rc 0" gate/suite_own.out && grep -q '"status": "PASS"' gate/G-SUITE_$C12.json || { echo "ZZSTART_OWN not started: the test record did not pass"; exit 1; }
DRY=1 bash chain_own.sh > chain_own.dry 2>&1; [ "$(grep -c "^refusals F[jt]0 \[\]" chain_own.dry)" = 2 ] || { echo "ZZSTART_OWN not started: $(tail -n 1 chain_own.dry | cut -c1-300)"; exit 1; }
[ -e chain_own.out ] && { echo "ZZSTART_OWN it was started before"; exit 1; }
(setsid nohup bash $H/chain_own.sh > chain_own.out 2>&1 < /dev/null &); sleep 3; echo "ZZSTART_OWN started: $(tail -n 1 chain_own.out | cut -c1-200)"
