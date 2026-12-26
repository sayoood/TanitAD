#!/usr/bin/env bash
# watch_t6_chain.sh -- exits when the T6 train chain ends (t6_chain.rc) or the bank/identity chain ends (db_chain.rc); polls every 120 s, at most 30 h.
R=C:/Users/Admin/deepbank
for i in $(seq 1 900); do
  if [ -f "$R/t6_chain.rc" ]; then echo "T6 CHAIN ENDED $(cat $R/t6_chain.rc) $(date -u +%FT%TZ)"; tail -6 "$R/t6_chain.out"; exit 0; fi
  if [ -f "$R/db_chain.rc" ]; then echo "DB CHAIN ENDED $(cat $R/db_chain.rc) $(date -u +%FT%TZ)"; tail -5 "$R/db_chain.out"; exit 0; fi
  sleep 120
done
echo "WATCH TIMEOUT"
