#!/bin/bash
# feed2.sh: the pictures of parts 6 and 7 at once (there is room now), then as many of the first parts as leave 18 GB for the plan maker's and the scoring's own files; all_pics.sh brings and checks the rest once all plans are made
B=F:/TanitAD-scratch/mm_1229/home/back_pics.sh
for k in 6 7; do until MINF=12 bash $B $k; do [ $? = 1 ] && { echo "$(date -u +%FT%TZ) ZZFEED_FAIL part $k"; exit 1; }; sleep 180; done; echo "$(date -u +%FT%TZ) ZZFEED_THERE part $k"; done
for k in 0 1 2; do MINF=18 bash $B $k || break; done; echo "$(date -u +%FT%TZ) ZZFEED_END"
