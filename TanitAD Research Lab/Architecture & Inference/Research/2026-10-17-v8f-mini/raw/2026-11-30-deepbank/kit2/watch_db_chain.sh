#!/usr/bin/env bash
# watch_db_chain.sh -- exits when the DEEPBANK chain reaches repro_s1 (both banks checked) or ends (db_chain.rc), polling every 120 s, at most 40 h.
R=C:/Users/Admin/deepbank
for i in $(seq 1 1200); do
  if [ -f "$R/done_db/repro_s1.done" ]; then echo "MILESTONE banks+repro done $(date -u +%FT%TZ)"; exit 0; fi
  if [ -f "$R/db_chain.rc" ]; then echo "CHAIN ENDED $(cat $R/db_chain.rc) $(date -u +%FT%TZ)"; tail -5 "$R/db_chain.out"; exit 0; fi
  sleep 120
done
echo "WATCH TIMEOUT"
