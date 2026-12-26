#!/bin/bash
# gives the machine back: the approved veto-RL seed-1 chain writes "gate starts" when its evidence is complete; then HAct stops at its next save.
L=$(ls /home/nvidia/r8ns/nt/r10rl_kit/4ff8cc83c383/*.log /home/nvidia/r8ns/nt/r10rl_kit/4ff8cc83c383/*.out /home/nvidia/r8ns/nt/r10rl_kit/*4ff8cc83c383*.log /home/nvidia/r8ns/nt/r10rl_kit/*4ff8cc83c383*.out 2>/dev/null | sort -u)
while [ ! -e /home/nvidia/hact/WATCH_STOP ]; do
  if grep -qs "gate starts" $L; then touch /home/nvidia/hact/YIELD; echo "$(date -u +%FT%TZ) YIELD: the veto-RL chain needs the machine"; exit 0; fi
  sleep 20
done
