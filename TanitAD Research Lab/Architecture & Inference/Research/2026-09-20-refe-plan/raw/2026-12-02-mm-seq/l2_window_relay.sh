#!/bin/bash
# MM 2026-12-03 ~13:10Z. Hands the dev-box window back to the v8proof fork (local_d1b9de00): touches mm/seq/V8PROOF_TRAIN_WINDOW_DONE when the
# window driver (l2_window_driver.sh, WMI cmd 67548) logs 'EVENT window driver done'. If the driver dies WITHOUT that line, it does NOT touch
# (chain B is detached and may still hold the GPU): it logs and exits, and the MM decides.  Log: mm/seq/l2_window_relay.log (UTC).
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
SEQ=/e/Projects/TanitAD-artifacts/mm/seq; LOG=$SEQ/l2_window_relay.log; DL=$SEQ/l2_window_driver.log
say() { echo "[$(date -u +%FT%TZ)] RELAY $*" >> $LOG; }
alive() { powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter 'ProcessId=67548') { exit 0 } else { exit 1 }" > /dev/null 2>&1; }
say "start pid $$; waiting for 'EVENT window driver done' in $DL"
until grep -q 'EVENT window driver done' $DL 2>/dev/null; do
  alive || { sleep 30; grep -q 'EVENT window driver done' $DL 2>/dev/null && break; say "driver cmd 67548 gone WITHOUT 'EVENT window driver done': NOT touching V8PROOF_TRAIN_WINDOW_DONE (MM decides)"; exit 2; }
  sleep 120
done
touch $SEQ/V8PROOF_TRAIN_WINDOW_DONE && say "V8PROOF_TRAIN_WINDOW_DONE touched"
