#!/usr/bin/env bash
# run_a157_reads.sh -- THE ONE COMMAND that starts the ADD157 reads, after pull_a157.sh finished (log next_arms/pull_a157.log ends with PULL_BANK_DONE):
#   bash F:/TanitAD-scratch/v8proof/next_arms/run_a157_reads.sh
# Launches two detached jobs (WMI, CreateFlags 0x08000200), pids in next_arms/a157_reads.pids:
#   reads : ac_reads_driver_a157.py (cfg check -> extract -> plain imag -> r1 per arm; r3; A3/A4 on pseudo seeds 9019..9028)   marker C:/Users/Admin/v8proof_reads_a157/A157_READS_DONE.txt
#   fam   : run_drive_a157.cmd -> drive_a157.sh (box 2, queued behind C:/Users/Admin/box2_ship/BOX2_BUSY.txt, 15 free minutes first)   ZZA157-DONE in anticopy/b2fam/drive_a157.out
# No head read for this card. Refuses to launch twice (pid file present). Never touches the pod or the GPU; never writes an address into any file.
N=/f/TanitAD-scratch/v8proof/next_arms; NW='F:\TanitAD-scratch\v8proof'
PIDS=$N/a157_reads.pids
[ -e $PIDS ] && { echo "REFUSED: $PIDS exists (reads already launched)"; exit 6; }
tail -c 300 $N/pull_a157.log | grep -aq PULL_BANK_DONE || { echo "pull/bank not done, see $N/pull_a157.log"; exit 2; }
mkdir -p /c/Users/Admin/v8proof_reads_a157
wmi() { CL="$1" powershell -NoProfile -Command '$su = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{CreateFlags=[uint32]0x08000200}; $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$env:CL; ProcessStartupInformation=$su}; if ($r.ReturnValue -eq 0) { $r.ProcessId } else { "FAIL" + $r.ReturnValue }' | tr -d '\r' | tail -n 1; }
alive() { powershell -NoProfile -Command "if (Get-Process -Id $1 -ErrorAction SilentlyContinue) {'Y'} else {'N'}" 2>/dev/null | tr -d '\r'; }
p1=$(wmi "cmd /c $NW\next_arms\run_reads_a157.cmd")
p3=$(wmi "cmd /c $NW\anticopy\b2fam\run_drive_a157.cmd")
printf 'reads=%s\nfam=%s\n' "$p1" "$p3" > $PIDS
sleep 30
for p in $p1 $p3; do [ "$(alive $p)" = Y ] || echo "WARNING pid $p not alive after 30 s"; done
echo "ZZA157-LAUNCHED $(date -u +%FT%TZ) reads=$p1 fam=$p3 (pids in $PIDS)"
