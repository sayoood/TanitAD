#!/usr/bin/env bash
# run_a187_reads.sh -- THE ONE COMMAND that starts the ADD187 reads, after pull_a187.sh finished (both runs hold PULLED.txt and BANKED.txt under C:/Users/Admin/v8proof_runs/A187_<RUN>):
#   bash $A187_KIT/next_arms/run_a187_reads.sh      (A187_KIT defaults to F:/TanitAD-scratch/v8proof)
# Launches two detached jobs (WMI, CreateFlags 0x08000200), pids in next_arms/a187_reads.pids:
#   reads : ac_reads_driver_a187.py (cfg check -> extract -> plain imag -> r1 -> reader ceiling at level 2, per run; pseudo seeds 9054 V2Fc_s0 and 9055 C0R0Bc_s0)   marker C:/Users/Admin/v8proof_reads_a187/A187_READS_DONE.txt
#   fam   : run_drive_a187_fam.cmd -> drive_a187_fam.sh (box 2, queued behind C:/Users/Admin/box2_ship/BOX2_BUSY.txt, 15 free minutes first; the checkpoints are already there, none is shipped)   ZZA187-DONE in anticopy/b2fam/drive_a187_fam.out
# Step 0: the activation guard of the card (section 0: ADD186's assembler must name ACTCONS-V2EF-THIRD-SEED with candidate dose F; guard_a187.py reads RESULT_A186.json, exit 5 otherwise), then mk_a187_sha.py --write, then the table is asserted present and verified (exit 4 otherwise).
# The parents are ADD186's and ADD185's finished outputs and are read, never written: RESULT_A186.json, the imag files and ceilings of V2F_s0 / V2Fb_s0 (ADD186) and of C0R0B_s0 / C0R0Bb_s0 (ADD185), and the dump folders AC_V2F_s0, AC_V2Fb_s0, AC_C0R0B_s0, AC_C0R0Bb_s0 of ADD186's pull folder
# must exist (exit 3). NO ADD157 extraction is needed (those files are gone: the parents' ceiling files are read). Refuses to launch twice (pid file present). Never touches box 2's GPU or any pod; never writes an address into any file.
V=${A187_KIT:-/f/TanitAD-scratch/v8proof}; N=$V/next_arms; NW=${A187_KIT_WIN:-'F:\TanitAD-scratch\v8proof'}
PIDS=$N/a187_reads.pids
[ -e $PIDS ] && { echo "REFUSED: $PIDS exists (reads already launched)"; exit 6; }
for r in C0R0Bc_s0 V2Fc_s0; do [ -e /c/Users/Admin/v8proof_runs/A187_$r/PULLED.txt ] && [ -e /c/Users/Admin/v8proof_runs/A187_$r/BANKED.txt ] || { echo "pull/bank not done for A187_$r (PULLED.txt and BANKED.txt required)"; exit 2; }; done
A186=/c/Users/Admin/v8proof_reads_a186; A185=/c/Users/Admin/v8proof_reads_a185b2
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
$PY -I -B $V/anticopy/read2/guard_a187.py $A186/RESULT_A186.json < /dev/null || { echo "REFUSED: the card is not activated (guard_a187.py)"; exit 5; }
for d in $A186/RESULT_A186.json $A186/anticopy/A186_V2F_s0/imag $A186/anticopy/A186_V2Fb_s0/imag $A186/ceiling/A186_V2F_s0/READER_CEILING_L2.json $A186/ceiling/A186_V2Fb_s0/READER_CEILING_L2.json $A185/anticopy/A185B2_C0R0B_s0/imag $A185/anticopy/A185B2_C0R0Bb_s0/imag $A185/ceiling/A185B2_C0R0B_s0/READER_CEILING_L2.json $A185/ceiling/A185B2_C0R0Bb_s0/READER_CEILING_L2.json $A186/fam/pull/AC_C0R0B_s0 $A186/fam/pull/AC_C0R0Bb_s0 $A186/fam/pull/AC_V2F_s0 $A186/fam/pull/AC_V2Fb_s0 $A186/fam/pull/AC_C0R0B_s0.box2sha.txt $A186/fam/pull/AC_C0R0Bb_s0.box2sha.txt $A186/fam/pull/AC_V2F_s0.box2sha.txt $A186/fam/pull/AC_V2Fb_s0.box2sha.txt; do [ -e $d ] || { echo "REFUSED: parent output (reused) missing: $d"; exit 3; }; done
# ADD181 lesson: a box-2 driver stalled 1.5 h on NO-TABLE because the sha table was never written after the pull. Write it HERE (idempotent, refuses to overwrite a differing table), then assert it exists and verifies.
MK=$V/anticopy/b2fam/mk_a187_sha.py
$PY -I -B $MK --write < /dev/null || { echo "REFUSED: mk_a187_sha.py --write failed"; exit 4; }
[ -s $V/anticopy/b2fam/A187_SHA.json ] || { echo "REFUSED: A187_SHA.json absent after --write"; exit 4; }
$PY -I -B $MK < /dev/null || { echo "REFUSED: A187_SHA.json does not verify against the pulled checkpoints"; exit 4; }
mkdir -p /c/Users/Admin/v8proof_reads_a187
wmi() { CL="$1" powershell -NoProfile -Command '$su = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{CreateFlags=[uint32]0x08000200}; $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$env:CL; ProcessStartupInformation=$su}; if ($r.ReturnValue -eq 0) { $r.ProcessId } else { "FAIL" + $r.ReturnValue }' | tr -d '\r' | tail -n 1; }
alive() { powershell -NoProfile -Command "if (Get-Process -Id $1 -ErrorAction SilentlyContinue) {'Y'} else {'N'}" 2>/dev/null | tr -d '\r'; }
p1=$(wmi "cmd /c $NW\next_arms\run_reads_a187.cmd")
p3=$(wmi "cmd /c $NW\anticopy\b2fam\run_drive_a187_fam.cmd")
printf 'reads=%s\nfam=%s\n' "$p1" "$p3" > $PIDS
sleep 30
for p in $p1 $p3; do [ "$(alive $p)" = Y ] || echo "WARNING pid $p not alive after 30 s"; done
echo "ZZA187-LAUNCHED $(date -u +%FT%TZ) reads=$p1 fam=$p3 (pids in $PIDS)"
