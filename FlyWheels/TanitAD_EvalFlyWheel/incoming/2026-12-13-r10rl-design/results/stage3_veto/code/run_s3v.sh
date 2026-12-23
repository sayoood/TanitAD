#!/bin/bash
# run_s3v.sh -- stage 3 (navtest) of nt-r10rl-veto-s0 on Thor: eq, smoke, "the plans moved" check, roll, score. Stops at the first refusal. MM 4a3d05, 2026-12-23.
set -u
D=/home/nvidia/r8ns/nt/r10rl_kit/s3prep; GOF=/home/nvidia/r8ns/nt/GO_R10RLV_S3_20261223.txt; O=/home/nvidia/r8ns/nt/thor_read/r10rlv_s0; A=/home/nvidia/r8ns/nt/thor_read/a1xc/navtest
S=$D/thor_r10rlv_s3.sh
step() { bash $S "$1" --go-file $GOF; local rc=$?; [ $rc = 0 ] || { echo "ZZS3V_STOP stage=$1 rc=$rc $(date -u +%FT%TZ)"; exit $rc; }; echo "ZZS3V_STAGE_OK $1 $(date -u +%FT%TZ)"; }
step eq
step smoke
/usr/bin/python3 -I $D/plan_moved.py $A/xc_SMOKE20/bridge_navtest $O/navtest/rrv_SMOKE20/bridge_navtest $O/PLAN_MOVED.json
grep -q '"verdict": "PASS"' $O/PLAN_MOVED.json 2>/dev/null || { echo "ZZS3V_STOP stage=plan_moved rc=1"; exit 1; }
echo "ZZS3V_STAGE_OK plan_moved $(date -u +%FT%TZ)"
step roll
step score
echo "ZZS3V_END $(date -u +%FT%TZ)"
