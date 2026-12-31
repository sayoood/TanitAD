#!/bin/bash
# pauses only my own data jobs (fans_x, enc_feats) while the step is timed, and lets them go on whatever happens
cd /home/nvidia/hact; rm -f bench3.ready bench3.go; own="$(pgrep -f 'work2/fan_sh') $(pgrep -f enc_feats.py)"; own=$(for p in $own; do tr '\0' ' ' < /proc/$p/cmdline | grep -qE "^/home/nvidia/venvs/tanitad-train/bin/python .*(hact_fan.py|enc_feats.py)" && echo $p; done)
trap 'kill -CONT $own 2>/dev/null; rm -f bench3.ready bench3.go' EXIT
timeout 100 /home/nvidia/venvs/tanitad-train/bin/python bench3.py $1 > bench3_${1:-imagined}.out 2>&1 & b=$!
until [ -e bench3.ready ] || ! kill -0 $b 2>/dev/null; do sleep .3; done; kill -STOP $own; touch bench3.go; wait $b; echo "paused $(echo $own | wc -w) processes" >> bench3_${1:-imagined}.out
