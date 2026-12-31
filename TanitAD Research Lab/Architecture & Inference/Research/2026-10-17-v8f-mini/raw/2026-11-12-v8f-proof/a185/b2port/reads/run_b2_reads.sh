#!/usr/bin/env bash
# run_b2_reads.sh -- THE ONE COMMAND that starts the ADD185 AM2 reads, after pull_b2.sh finished (all FIVE runs hold PULLED.txt and BANKED.txt under C:/Users/Admin/v8proof_runs/A185B2_<RUN>):
#   bash F:/TanitAD-scratch/v8proof/next_arms/run_b2_reads.sh
# Launches two detached jobs (WMI, CreateFlags 0x08000200), pids in next_arms/b2_reads.pids:
#   reads : ac_reads_driver_b2.py (cfg check -> extract -> plain imag -> r1 -> reader ceiling at level 2 per run; r3; reused POD-control ceiling at L2; A3/A4 on pseudo seeds 9047 9042 9048 9043 9049; own-probe readings beside)   marker C:/Users/Admin/v8proof_reads_a185b2/A185B2_READS_DONE.txt
#   fam   : run_drive_b2.cmd -> drive_b2.sh (box 2, queued behind C:/Users/Admin/box2_ship/BOX2_BUSY.txt, 15 free minutes first; the checkpoints are already there, none is shipped)   ZZA185B2-DONE in anticopy/b2fam/drive_b2.out
# Step 0: mk_b2_sha.py --write, then the table is asserted present and verified (exit 4 otherwise); reused reads folders of ADD157, ADD180, ADD181, ADD182 and ADD184 must exist (exit 3).
# One base (RH_s0), five box-2 runs, level 2 only. Refuses to launch twice (pid file present). Never touches box 2's GPU or any pod; never writes an address into any file.
N=/f/TanitAD-scratch/v8proof/next_arms; NW='F:\TanitAD-scratch\v8proof'
PIDS=$N/b2_reads.pids
[ -e $PIDS ] && { echo "REFUSED: $PIDS exists (reads already launched)"; exit 6; }
for r in C0R0B_s0 V2DB_s0 C0R0Bb_s0 V2DBb_s0 V2TB_s0; do [ -e /c/Users/Admin/v8proof_runs/A185B2_$r/PULLED.txt ] && [ -e /c/Users/Admin/v8proof_runs/A185B2_$r/BANKED.txt ] || { echo "pull/bank not done for A185B2_$r (PULLED.txt and BANKED.txt required)"; exit 2; }; done
[ -d /c/Users/Admin/v8proof_reads_a157/anticopy/A157_C0R0_s0/ext ] || { echo "REFUSED: ADD157 reads folder (reused controls) missing"; exit 3; }
for d in /c/Users/Admin/v8proof_reads_a180/anticopy/A180_U2_s0/ext /c/Users/Admin/v8proof_reads_a181/anticopy/A181_U2M77_s0/imag /c/Users/Admin/v8proof_reads_a181/anticopy/A181_U2D3_s0/imag /c/Users/Admin/v8proof_reads_a184/anticopy/A184_V2T_s0/imag /c/Users/Admin/v8proof_reads_a182/anticopy/A182_U2D10_s0/imag; do [ -d $d ] || { echo "REFUSED: reused reads folder missing: $d"; exit 3; }; done
# ADD181 lesson: its box-2 driver stalled 1.5 h on NO-TABLE because the sha table was never written after the pull. Write it HERE (idempotent, refuses to overwrite a differing table), then assert it exists and verifies.
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; MK=/f/TanitAD-scratch/v8proof/anticopy/b2fam/mk_b2_sha.py
$PY -I -B $MK --write < /dev/null || { echo "REFUSED: mk_b2_sha.py --write failed"; exit 4; }
[ -s /f/TanitAD-scratch/v8proof/anticopy/b2fam/A185B2_SHA.json ] || { echo "REFUSED: A185B2_SHA.json absent after --write"; exit 4; }
$PY -I -B $MK < /dev/null || { echo "REFUSED: A185B2_SHA.json does not verify against the pulled checkpoints"; exit 4; }
mkdir -p /c/Users/Admin/v8proof_reads_a185b2
wmi() { CL="$1" powershell -NoProfile -Command '$su = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{CreateFlags=[uint32]0x08000200}; $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$env:CL; ProcessStartupInformation=$su}; if ($r.ReturnValue -eq 0) { $r.ProcessId } else { "FAIL" + $r.ReturnValue }' | tr -d '\r' | tail -n 1; }
alive() { powershell -NoProfile -Command "if (Get-Process -Id $1 -ErrorAction SilentlyContinue) {'Y'} else {'N'}" 2>/dev/null | tr -d '\r'; }
p1=$(wmi "cmd /c $NW\next_arms\run_reads_b2.cmd")
p3=$(wmi "cmd /c $NW\anticopy\b2fam\run_drive_b2.cmd")
printf 'reads=%s\nfam=%s\n' "$p1" "$p3" > $PIDS
sleep 30
for p in $p1 $p3; do [ "$(alive $p)" = Y ] || echo "WARNING pid $p not alive after 30 s"; done
echo "ZZA185B2-LAUNCHED $(date -u +%FT%TZ) reads=$p1 fam=$p3 (pids in $PIDS)"
