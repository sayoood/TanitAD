#!/bin/bash
# MM 2026-12-04: on the pod, detached.  Mint refe_level3_s0red (CPU) -> verify -> launch the Level 3 chain (detached, its own units under flock gpu.lock)
# -> mint refe_level3_s1 (CPU, while seed 0 trains; s1 itself trains only after the MM writes markers/S1_GO, Amendment 1 sec 3).
# Status lines go to /workspace/refe/gate_l3/mint_and_launch.status (no secret is printed by any step; the key file is never read here).
set -u
R=/workspace/refe; G=$R/gate_l3; ST=$G/mint_and_launch.status; mkdir -p $G
say() { echo "$(date -u +%FT%TZ) $*" >> $ST; }
export OMP_NUM_THREADS=6 PKG=$R/l3/pkg_l3 REPO_URL=https://github.com/sayoood/TanitAD.git
cd $R/gateprep
say "mint s0red start (OMP_NUM_THREADS=6, PKG=$PKG)"
CONFIRM_MINT=yes ./pod_mint.sh mint s0red > $G/mint_s0red.out 2>&1; rc=$?
say "mint s0red rc $rc: $(grep -a -o 'ZZGATE[-A-Z0-9a-z]*' $G/mint_s0red.out | tail -n 1)"
[ $rc -eq 0 ] && [ -f $R/run/LAUNCH_TOKEN.json ] || { say "STOP: no seed-0 token"; exit 1; }
./pod_mint.sh verify s0red > $G/verify_s0red.out 2>&1; rc=$?
say "verify s0red rc $rc: $(grep -a -o 'ZZGATE[-A-Z0-9a-z]*' $G/verify_s0red.out | tail -n 1)"
grep -aq 'ZZGATE-MATCHZZ' $G/verify_s0red.out || { say "STOP: verify did not MATCH"; exit 1; }
mkdir -p $R/logs
cd $R/run && setsid nohup ./l3_chain.sh > $R/logs/l3_chain.nohup 2>&1 < /dev/null &
say "chain launched pid $!"
cd $R/gateprep
CONFIRM_MINT=yes ./pod_mint.sh mint s1 > $G/mint_s1.out 2>&1; rc=$?
say "mint s1 rc $rc: $(grep -a -o 'ZZGATE[-A-Z0-9a-z]*' $G/mint_s1.out | tail -n 1)"
./pod_mint.sh verify s1 > $G/verify_s1.out 2>&1
say "verify s1: $(grep -a -o 'ZZGATE[-A-Z0-9a-z]*' $G/verify_s1.out | tail -n 1)"
say "ALL DONE"
