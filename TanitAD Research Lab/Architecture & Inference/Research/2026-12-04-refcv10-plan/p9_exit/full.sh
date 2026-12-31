#!/bin/bash
cd /workspace/p9vlm
for A in main shuffle noq; do code/pod_chunk.sh /workspace/p9vlm/out/events_vlm_LOCAL_ONLY.npz /workspace/p9vlm/frames /workspace/p9vlm/out/full $A; done
echo ZZFULL_ALLDONE > /workspace/p9vlm/out/full/STATUS_FULL.txt
