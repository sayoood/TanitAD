#!/bin/bash
# MM 2026-12-02 ~16:30Z. Wakes the MM on: any Level 2 *.FAILED (REPRO/PASS_CTRL FAILED = a RESULT; PRE/CHAIN FAILED = a crash) | REPRO.DONE (precision chosen) | CHAIN.DONE
#   | chain A (cmd 17728) gone without PRE.DONE | chain B (cmd 59416) gone without CHAIN.DONE | B's MINT.DONE.
alive() { tasklist //FI "PID eq $1" 2>/dev/null | grep -qw "$1"; }
M=/f/l2_run/markers; L=/f/l2_run/CHAIN.log
while true; do
  for f in $M/*.FAILED; do [ -e "$f" ] && { echo "EVENT L2 $(basename $f): $(head -c 300 $f)"; tail -3 $L; exit 0; }; done
  [ -f $M/CHAIN.DONE ] && { echo "EVENT L2 CHAIN.DONE"; tail -3 $L; exit 0; }
  [ -f $M/REPRO.DONE ] && [ ! -f /e/Projects/TanitAD-artifacts/mm/seq/l2_repro.seen ] && { echo "EVENT L2 REPRO.DONE: $(cat F:/l2_run/inputs/PRECISION.json 2>/dev/null | tr -d '\n' | cut -c1-200)"; date -u +%FT%TZ > /e/Projects/TanitAD-artifacts/mm/seq/l2_repro.seen; tail -2 $L; exit 0; }
  alive 17728 || [ -f $M/PRE.DONE ] || { echo "EVENT L2 chain A cmd 17728 gone without PRE.DONE"; tail -3 $L; exit 0; }
  alive 59416 || [ -f $M/CHAIN.DONE ] || { echo "EVENT L2 chain B cmd 59416 gone without CHAIN.DONE"; tail -3 $L; exit 0; }
  sleep 300
done
