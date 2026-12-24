#!/bin/bash
# after the build: pack the four sets and repeat K2 on the packed data (CPU only)
. /home/nvidia/hact/env.sh
for s in r1s0 r1s1 r2 train; do [ -s $W/pack_$s.json ] || pack $s || { echo ZZHACT_PACK_FAILED $s; exit 1; }; done
for i in 0 1; do $PY $H/stack/scripts/hact_data.py check --work $W --set r1s$i --dump $NTT/r10rl_kit/b941030da7dc/stage2/dumps/sample_rl_s$i || { echo ZZHACT_CHECK_FAILED; exit 1; }; done
echo ZZHACT_PACK_DONE
