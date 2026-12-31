#!/usr/bin/env bash
# run_axc1d_reads.sh -- THE ONE COMMAND that starts every AXC1D read (ADD178), after AXC1D_CHAIN.DONE exists on the pod:
#   bash F:/TanitAD-scratch/v8proof/next_arms/run_axc1d_reads.sh [--wait]
#   1. pull_axc1d.sh   pod -> dev box by hash (read-only on the pod), writes PULLED.txt and anticopy/b2fam/AXC1D_SHA.json, banks auximag/AXC1D_s{0,1}/ on the private HF repo (XET off, hub sha256 verified, token never printed).
#                     Without --wait it exits 2 when AXC1D_CHAIN.DONE is absent; with --wait it polls the marker (script polling) before pulling.
#   2. launches three detached jobs (WMI, CreateFlags 0x08000200), pids in next_arms/axc1d_reads.pids:
#        reads   : ac_reads_driver_axc1d.py  (i1_local -> extract -> plain imag -> near imag; A3/A4 on pseudo seeds 9017/9018)  marker C:/Users/Admin/v8proof_reads/AXC1D_READS_DONE.txt
#        headread: run_headread_axc1d.sh     (headread.py at context 1, then beside the ctx-3 read)                                marker next_arms/headread/HEADREAD_AXC1D.done (+ _CTX3.done)
#        fam     : run_drive_axc1d.cmd -> drive_axc1d.sh (box 2, queued behind C:/Users/Admin/box2_ship/BOX2_BUSY.txt, 15 free minutes first)  ZZAXC1D-DONE in anticopy/b2fam/drive_axc1d.out
#   3. watch with next_arms/watch_axc1d_reads.sh; when all are done: bash next_arms/run_assemble_axc1d.sh
# Refuses to launch twice (pid file present). Never touches the pod's run folder processes or the GPU; never writes an address into any file.
N=/f/TanitAD-scratch/v8proof/next_arms; B=/f/TanitAD-scratch/v8proof/anticopy/b2fam
NW='F:\TanitAD-scratch\v8proof'
PIDS=$N/axc1d_reads.pids
[ -e $PIDS ] && { echo "REFUSED: $PIDS exists (reads already launched)"; exit 6; }
bash $N/pull_axc1d.sh "$@" > $N/pull_axc1d.log 2>&1; rc=$?
tail -n 1 $N/pull_axc1d.log | grep -q PULL_BANK_DONE && [ $rc = 0 ] || { echo "pull/bank not done (rc $rc), see $N/pull_axc1d.log: $(tail -n 2 $N/pull_axc1d.log | tr '\n' ' ')"; exit $rc; }
wmi() { CL="$1" powershell -NoProfile -Command '$su = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{CreateFlags=[uint32]0x08000200}; $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$env:CL; ProcessStartupInformation=$su}; if ($r.ReturnValue -eq 0) { $r.ProcessId } else { "FAIL" + $r.ReturnValue }' | tr -d '\r' | tail -n 1; }
alive() { powershell -NoProfile -Command "if (Get-Process -Id $1 -ErrorAction SilentlyContinue) {'Y'} else {'N'}" 2>/dev/null | tr -d '\r'; }
p1=$(wmi "cmd /c $NW\next_arms\run_reads_axc1d.cmd")
p2=$(wmi "cmd /c $NW\next_arms\run_headread_axc1d.cmd")
p3=$(wmi "cmd /c $NW\anticopy\b2fam\run_drive_axc1d.cmd")
printf 'reads=%s\nheadread=%s\nfam=%s\n' "$p1" "$p2" "$p3" > $PIDS
sleep 30
for p in $p1 $p2 $p3; do [ "$(alive $p)" = Y ] || echo "WARNING pid $p not alive after 30 s"; done
echo "ZZAXC1D-LAUNCHED $(date -u +%FT%TZ) reads=$p1 headread=$p2 fam=$p3 (pids in $PIDS)"
