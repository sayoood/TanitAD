#!/bin/bash
# HAct 2, first comparison, detached: waits for the data (stage2) and PL's picks on D, takes the GPU lock, then both small arms and the read on D
. /home/nvidia/hact/env.sh; W2=$H/work2
say() { echo "$(date -u +%FT%TZ) $*"; }
until grep -q ZZH2_STAGE2_DONE $H/stage2.out && grep -q ZZPL_ON_D_DONE $H/pl_on_d.out; do grep -qs "ZZH2_FAIL" $H/stage2.out $H/stage1.out && { say "ZZH2_FAIL chain: data"; exit 1; }; sleep 20; done
gpu_take; say "ZZHACT2_CHAIN data ready, lock held"
$PY $H/pl_on_d.py 96 r2 2>&1 | grep ZZPL_CHECK
bash $H/run_h2.sh Wa0 Ca0 9>&- || exit 1
bash $H/read_s1.sh 9>&-; say ZZHACT2_STAGE1_READ
