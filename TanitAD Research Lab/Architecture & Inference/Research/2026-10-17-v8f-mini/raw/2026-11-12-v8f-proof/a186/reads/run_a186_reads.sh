#!/usr/bin/env bash
# run_a186_reads.sh -- THE ONE COMMAND that starts the ADD186 reads, after pull_a186.sh finished (all FOUR runs hold PULLED.txt and BANKED.txt under C:/Users/Admin/v8proof_runs/A186_<RUN>):
#   bash $A186_KIT/next_arms/run_a186_reads.sh      (A186_KIT defaults to F:/TanitAD-scratch/v8proof)
# Launches two detached jobs (WMI, CreateFlags 0x08000200), pids in next_arms/a186_reads.pids:
#   reads : ac_reads_driver_a186.py (cfg check -> extract -> plain imag -> r1 -> reader ceiling at level 2 per run; r3; reused POD-control ceiling at L2; A3/A4 on pseudo seeds 9050 9051 9052 9053)   marker C:/Users/Admin/v8proof_reads_a186/A186_READS_DONE.txt
#   fam   : run_drive_a186_fam.cmd -> drive_a186_fam.sh (box 2, queued behind C:/Users/Admin/box2_ship/BOX2_BUSY.txt, 15 free minutes first; the checkpoints are already there, none is shipped)   ZZA186-DONE in anticopy/b2fam/drive_a186_fam.out
# Step 0: mk_a186_sha.py --write, then the table is asserted present and verified (exit 4 otherwise). The CONTROLS are ADD185's finished outputs and are read, never written: its RESULT_A185B2.json, the imag and ceiling files of C0R0B_s0 / C0R0Bb_s0 / V2DB_s0,
# and the pulled dump folders AC_C0R0B_s0 / AC_C0R0Bb_s0 must exist (exit 3). Refuses to launch twice (pid file present). Never touches box 2's GPU or any pod; never writes an address into any file.
V=${A186_KIT:-/f/TanitAD-scratch/v8proof}; N=$V/next_arms; NW=${A186_KIT_WIN:-'F:\TanitAD-scratch\v8proof'}
PIDS=$N/a186_reads.pids
[ -e $PIDS ] && { echo "REFUSED: $PIDS exists (reads already launched)"; exit 6; }
for r in V2E_s0 V2Eb_s0 V2F_s0 V2Fb_s0; do [ -e /c/Users/Admin/v8proof_runs/A186_$r/PULLED.txt ] && [ -e /c/Users/Admin/v8proof_runs/A186_$r/BANKED.txt ] || { echo "pull/bank not done for A186_$r (PULLED.txt and BANKED.txt required)"; exit 2; }; done
[ -d /c/Users/Admin/v8proof_reads_a157/anticopy/A157_C0R0_s0/ext ] || { echo "REFUSED: ADD157 reads folder (reader controls) missing"; exit 3; }
A185=/c/Users/Admin/v8proof_reads_a185b2
for d in $A185/RESULT_A185B2.json $A185/anticopy/A185B2_C0R0B_s0/imag $A185/anticopy/A185B2_C0R0Bb_s0/imag $A185/anticopy/A185B2_V2DB_s0/imag $A185/ceiling/A185B2_C0R0B_s0/READER_CEILING_L2.json $A185/ceiling/A185B2_C0R0Bb_s0/READER_CEILING_L2.json $A185/fam/pull/AC_C0R0B_s0 $A185/fam/pull/AC_C0R0Bb_s0 $A185/fam/pull/AC_C0R0B_s0.box2sha.txt $A185/fam/pull/AC_C0R0Bb_s0.box2sha.txt; do [ -e $d ] || { echo "REFUSED: ADD185 output (reused control) missing: $d"; exit 3; }; done
# ADD181 lesson: a box-2 driver stalled 1.5 h on NO-TABLE because the sha table was never written after the pull. Write it HERE (idempotent, refuses to overwrite a differing table), then assert it exists and verifies.
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; MK=$V/anticopy/b2fam/mk_a186_sha.py
$PY -I -B $MK --write < /dev/null || { echo "REFUSED: mk_a186_sha.py --write failed"; exit 4; }
[ -s $V/anticopy/b2fam/A186_SHA.json ] || { echo "REFUSED: A186_SHA.json absent after --write"; exit 4; }
$PY -I -B $MK < /dev/null || { echo "REFUSED: A186_SHA.json does not verify against the pulled checkpoints"; exit 4; }
mkdir -p /c/Users/Admin/v8proof_reads_a186
wmi() { CL="$1" powershell -NoProfile -Command '$su = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{CreateFlags=[uint32]0x08000200}; $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$env:CL; ProcessStartupInformation=$su}; if ($r.ReturnValue -eq 0) { $r.ProcessId } else { "FAIL" + $r.ReturnValue }' | tr -d '\r' | tail -n 1; }
alive() { powershell -NoProfile -Command "if (Get-Process -Id $1 -ErrorAction SilentlyContinue) {'Y'} else {'N'}" 2>/dev/null | tr -d '\r'; }
p1=$(wmi "cmd /c $NW\next_arms\run_reads_a186.cmd")
p3=$(wmi "cmd /c $NW\anticopy\b2fam\run_drive_a186_fam.cmd")
printf 'reads=%s\nfam=%s\n' "$p1" "$p3" > $PIDS
sleep 30
for p in $p1 $p3; do [ "$(alive $p)" = Y ] || echo "WARNING pid $p not alive after 30 s"; done
echo "ZZA186-LAUNCHED $(date -u +%FT%TZ) reads=$p1 fam=$p3 (pids in $PIDS)"
