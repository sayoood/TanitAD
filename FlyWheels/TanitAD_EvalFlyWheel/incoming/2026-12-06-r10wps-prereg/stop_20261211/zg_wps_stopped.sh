#!/bin/bash
# MM 2026-12-11: post-training zerograd gate on the STOPPED R10-WPS run (PI "1 stop"; no supervisor will run it). Same call as
# sup_refcv7.sh zerograd_check (allow / control / exclude patterns from the run's own manifest, now .env.stopped_20261211), on ckpt.pt,
# outputs under _stopped names (not the supervisor's zerograd_gate.json). CPU only. Ends with ZZZGSTOP-DONE rc=<rc>.
set -u
R=/home/nvidia/r8ns/nt/runs/nt-r10wps-s0; L=/home/nvidia/r8ns/nt/launch_tree_r10wps_36e701cab852
ZEROGRAD_ALLOW=(); ZEROGRAD_CONTROL=(); ZEROGRAD_EXCLUDE=()
. /home/nvidia/r8ns/nt/runs.d/nt-r10wps-s0.env.stopped_20261211
A=()
for p in ${ZEROGRAD_ALLOW[@]+"${ZEROGRAD_ALLOW[@]}"}; do A+=(--allow "$p"); done
for p in ${ZEROGRAD_CONTROL[@]+"${ZEROGRAD_CONTROL[@]}"}; do A+=(--control "$p"); done
for p in ${ZEROGRAD_EXCLUDE[@]+"${ZEROGRAD_EXCLUDE[@]}"}; do A+=(--exclude-entry "$p"); done
echo "patterns: ${#A[@]} args" > $R/zerograd_gate_stopped.txt
cd $L && PYTHONPATH=$L/stack nice -n 10 /home/nvidia/venvs/tanitad-train/bin/python $L/stack/scripts/zerograd_gate.py --ckpt $R/ckpt.pt --json-out $R/zerograd_gate_stopped.json --sha256 "${A[@]}" >> $R/zerograd_gate_stopped.txt 2>&1
rc=$?
echo "ZZZGSTOP-DONE rc=$rc" >> $R/zerograd_gate_stopped.txt
