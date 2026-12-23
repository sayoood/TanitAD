#!/bin/bash
# after_score.sh -- waits for the scoring of nt-r10rl-veto-s0 (run_s3v.sh ends), then the verdict read and the four families, CPU only.  MM 4a3d05, 2026-12-23.
set -u; K=/home/nvidia/r8ns/nt/r10rl_kit/s3read_01ea14c6; L=/home/nvidia/r8ns/nt/r10rl_kit/s3prep/s3v_live.out
for i in $(seq 1 300); do grep -qE '^ZZS3V_(END|STOP)' $L && break; sleep 30; done
grep -q '^ZZS3V_END' $L || { echo "ZZAFTER_STOP $(grep -E '^ZZ' $L | tail -n 1)"; exit 1; }
cd $K
bash run_read_v.sh families
bash run_read_v.sh read
bash run_read_v.sh navfam
echo "ZZAFTER_END $(date -u +%FT%TZ)"
