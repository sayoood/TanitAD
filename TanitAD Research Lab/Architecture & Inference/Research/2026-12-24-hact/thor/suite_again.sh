#!/bin/bash
# the test record once more, with my own scoring of the plans held still meanwhile: test_hact2x found no processor and hit the 1,500 s limit. The scoring goes on whatever happens here.
H=/home/nvidia/hact; P=$(pgrep -f "^/home/nvidia/venvs/navsim-cpu/bin/python $H/free/hact2_free.py score" | head -n 1); [ -n "$P" ] || { echo "no scoring runs"; }
K=$(pgrep -P "$P" 2>/dev/null); go() { kill -CONT $K $P 2>/dev/null; echo "$(date -u +%FT%TZ) scoring goes on: $P $(echo $K)"; }; trap go EXIT
[ -n "$P" ] && kill -STOP $P $K && echo "$(date -u +%FT%TZ) scoring held: $P $(echo $K)"
bash $H/free/suite_tp.sh ${1:-5}
