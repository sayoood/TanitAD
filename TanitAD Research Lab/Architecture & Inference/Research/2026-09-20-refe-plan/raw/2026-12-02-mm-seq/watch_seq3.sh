#!/bin/bash
# MM 2026-12-02 ~21:57Z (replaces watch_seq2.sh, which fired on the HC40 MemoryError). Wakes the MM on: the VDAC provisional read done |
# POST.FAILED / VDAC CHAIN|DUMP.FAILED / VAGT DUMP_*|CHAIN.FAILED | a HC40_*.FAILED that is NOT a MemoryError (MemoryError ones are retried by
# vdac_hc40_retry.sh) | the retry driver (cmd 44328) gone without POST.DONE | the GPU sequencer (cmd 79912) gone without its DONE.
alive() { tasklist //FI "PID eq $1" 2>/dev/null | grep -qw "$1"; }
while true; do
  for f in /f/vdactrk_run/markers/CHAIN.FAILED /f/vdactrk_run/markers/DUMP.FAILED /f/vdactrk_run/markers/POST.FAILED \
           /f/vagt_run/markers/CHAIN.FAILED; do
    [ -f "$f" ] && { echo "EVENT $f: $(head -c 300 "$f")"; exit 0; }
  done
  for f in /f/vdactrk_run/markers/HC40_*.FAILED /f/vagt_run/markers/DUMP_*.FAILED; do
    [ -f "$f" ] && ! grep -q MemoryError "$f" && { echo "EVENT $f (not MemoryError): $(head -c 300 "$f")"; exit 0; }
  done
  [ -f /f/vdactrk_run/markers/POST_READPROV.DONE ] && { echo "EVENT VDAC provisional read done $(date -u +%T)Z"; tail -3 /f/vdactrk_run/POST.log; exit 0; }
  alive 44328 || [ -f /f/vdactrk_run/markers/POST.DONE ] || { echo "EVENT retry driver cmd 44328 gone without POST.DONE"; tail -4 /e/Projects/TanitAD-artifacts/mm/seq/vdac_hc40_retry.log; exit 0; }
  alive 36228 || [ -f /f/vagt_run/markers/DUMP_ALL.DONE ] || { echo "EVENT VAGT retry driver cmd 36228 gone without DUMP_ALL.DONE"; tail -4 /e/Projects/TanitAD-artifacts/mm/seq/vagt_dump_retry.log; exit 0; }
  sleep 120
done
