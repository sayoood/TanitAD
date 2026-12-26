#!/bin/bash
# chain.sh PID_OF_BUILD: waits for the build, packs, waits for the suite record, then runs the test (run.sh). Every wait has an end state.
H=/home/nvidia/hact; W=$H/work; say() { echo "$(date -u +%FT%TZ) $*"; }
until grep -qE "ZZHACT_BUILD_(DONE|FAIL|YIELD)" $W/build.out; do kill -0 "${1:?pid of build.sh}" 2>/dev/null || { sleep 5; grep -qE "ZZHACT_BUILD_(DONE|FAIL|YIELD)" $W/build.out || { say ZZHACT_CHAIN_STOP build died; exit 1; }; }; sleep 20; done
grep -q ZZHACT_BUILD_DONE $W/build.out || { say ZZHACT_CHAIN_STOP "$(tail -n 1 $W/build.out)"; exit 1; }
say ZZHACT_CHAIN build done; bash $H/pack_all.sh > $W/log/pack.log 2>&1; grep -q ZZHACT_PACK_DONE $W/log/pack.log || { tail -n 4 $W/log/pack.log; say ZZHACT_CHAIN_STOP pack; exit 1; }
say ZZHACT_CHAIN packed; C=$(cat $H/COMMIT)
until [ -s $H/gate/G-SUITE_${C:0:12}.json ]; do grep -qs "ZZHACT_SUITE_END rc [^0]" $H/suite.out && { say ZZHACT_CHAIN_STOP suite; exit 1; }; sleep 20; done
say ZZHACT_CHAIN suite passed; bash $H/run.sh
say ZZHACT_CHAIN_END rc $?
