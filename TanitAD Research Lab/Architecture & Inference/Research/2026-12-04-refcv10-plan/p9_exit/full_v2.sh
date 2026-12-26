#!/bin/bash
# P9-VLM v2 full run (launched on the pod AFTER the seal). Arms: main (2112 x 4), shuffle (300 x 4); resumable 15-min chunks under the flock.
cd /workspace/p9vlm
for A in main shuffle; do code/pod_chunk.sh /workspace/p9vlm/out/events_vlm_LOCAL_ONLY.npz /workspace/p9vlm/frames /workspace/p9vlm/out/full_v2 $A --design v2; done
echo ZZFULLV2_ALLDONE > /workspace/p9vlm/out/full_v2/STATUS_FULL.txt
