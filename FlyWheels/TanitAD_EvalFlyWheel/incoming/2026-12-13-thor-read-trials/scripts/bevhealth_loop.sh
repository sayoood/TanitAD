#!/bin/bash
# bevhealth_loop.sh -- MM 2026-12-13. Same status lines as bevhealth.py's own loop, but no resident python: thor_navtest_read.sh refuses (ZZREFUSE_python_busy) while any python of this user lives.
S=/home/nvidia/r8ns/podxfer/bevhealth.status
while :; do
  l=$(nice -n 19 /home/nvidia/venvs/tanitad-train/bin/python /home/nvidia/r8ns/podxfer/bevhealth.py --once 2>/dev/null | tail -n 1)
  case "$l" in "{"*) echo "$l" >> "$S";; *) echo "{\"utc\": \"$(date -u +%FT%TZ)\", \"flag\": \"READ-ERROR\"}" >> "$S";; esac
  case "$l" in *'"flag": "DONE"'*|*'"flag": "DEAD"'*) exit 0;; esac
  sleep 600
done
