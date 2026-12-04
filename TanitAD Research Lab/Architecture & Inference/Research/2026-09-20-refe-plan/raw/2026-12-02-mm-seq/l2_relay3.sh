#!/bin/bash
# MM 2026-12-04: relay3 for the RELAUNCHED Level 2 chain B (the first TRAIN s0red was stopped by the MM at 04:59Z: WDDM spill, ~113 s/step).
# relay2 hands the window back when the window driver ends and launches nothing (chain B has no CHAIN.DONE then). This relay replaces its navtest step:
#   chain B CHAIN.DONE   -> launch level2/navtest/run_l2_navtest.cmd (it gates itself on cv_select_s0, PREREG_LEVEL2 sec 4.1/4.2), log its pid, exit 0
#   chain B CHAIN.FAILED -> log, exit 2 (the MM decides)
# Start it ONLY after the old CHAIN.FAILED / TRAIN_s0red.FAILED are set aside, or it fires at once.  Log: mm/seq/l2_window_relay.log, tag RELAY3.
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
SEQ=/e/Projects/TanitAD-artifacts/mm/seq; LOG=$SEQ/l2_window_relay.log
BM=/f/l2_run/markers; NM=/f/l2_run/navtest/markers
say() { echo "[$(date -u +%FT%TZ)] RELAY3 $*" >> $LOG; }
[ -f $BM/CHAIN.FAILED ] && { say "REFUSED at start: $BM/CHAIN.FAILED present (set it aside first)"; exit 3; }
say "start pid $$; waiting for chain B CHAIN.DONE | CHAIN.FAILED"
until [ -f $BM/CHAIN.DONE ] || [ -f $BM/CHAIN.FAILED ]; do sleep 120; done
[ -f $BM/CHAIN.FAILED ] && { say "chain B CHAIN.FAILED: $(head -c 200 $BM/CHAIN.FAILED); no navtest (MM decides)"; say "EVENT relay3 stopped"; exit 2; }
if [ -f $NM/CHAIN.DONE ] || [ -f $NM/NULL_CV.DONE ] || [ -f $NM/SEAM.DONE ]; then say "navtest markers already past the GPU stage: nothing to launch"; say "EVENT relay3 done"; exit 0; fi
R=$(CMDFILE='E:\Projects\TanitAD-artifacts\level2\navtest\run_l2_navtest.cmd' powershell -NoProfile -Command - < /e/Projects/TanitAD-artifacts/ttcveto/hist/launch_chain.ps1.txt 2>&1 | tr -d '\r')
say "navtest chain launched: $R"
say "EVENT relay3 done"
