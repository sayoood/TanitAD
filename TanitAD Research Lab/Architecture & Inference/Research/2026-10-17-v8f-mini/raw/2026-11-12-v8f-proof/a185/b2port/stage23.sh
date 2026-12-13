#!/bin/bash
# stage23.sh -- stage 2 (copy, link, preflight), then the chain driver only if the preflight passed
D=/f/TanitAD-scratch/v8proof/a185/b2port
bash $D/stage2_copy.sh > $D/stage2.out 2>&1
if grep -q "^ZZSTAGE2 DONE .* preflight rc 0$" $D/stage2.out; then sleep 5; bash $D/code/drive_b2port.sh > $D/drive_b2port.out 2>&1; echo "driver ended: $(tail -1 $D/drive_b2port.out)"; else echo "NOT LAUNCHED: $(grep -v '^\*\*' $D/stage2.out | tail -3)"; exit 5; fi
