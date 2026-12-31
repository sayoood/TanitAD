#!/bin/bash
# usage: run_smoke.sh <plan>   (taken under the shared GPU lock, 600 s wait)
rm -f /workspace/refe/smoke/SMOKE.DONE
exec flock -w 600 /workspace/locks/gpu.lock /workspace/refe/venv/bin/python /workspace/refe/smoke/run_smoke.py "$1"
