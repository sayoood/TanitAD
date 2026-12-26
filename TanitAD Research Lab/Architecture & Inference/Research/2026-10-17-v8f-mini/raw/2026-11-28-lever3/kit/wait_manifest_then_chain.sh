#!/usr/bin/env bash
# Waits for build/l3_manifest.py to end; launches the lever-3 chain (run_chain.cmd, WMI detached) only on PASS.
LOG=F:/TanitAD-scratch/rollhist/lever3/build/manifest.log
REC=F:/TanitAD-scratch/rollhist/lever3/build/MANIFEST_RECORD.json
while ! grep -q "^MANIFEST RC" "$LOG" 2>/dev/null; do sleep 30; done
RC=$(grep "^MANIFEST RC" "$LOG" | tail -1 | awk '{print $3}')
if [ "$RC" != "0" ] || ! grep -q "^PASS" "$LOG" || [ ! -f E:/TanitAD-scratch/lever3/cache_union/train/manifest.jsonl ]; then
  echo "MANIFEST NOT PASS (rc=$RC): chain not launched"; tail -3 "$LOG"; exit 1
fi
C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -c "import json,sys;r=json.load(open(sys.argv[1]));print(r['n_written'],r['n_bad'],r['n_frames_mismatch']);sys.exit(0 if (r['n_written'],r['n_bad'],r['n_frames_mismatch'])==(14512,0,0) else 1)" "$REC" || { echo "RECORD NOT CLEAN: chain not launched"; exit 1; }
C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I F:/TanitAD-scratch/rollhist/lever3/kit/launch_chain_wmi.py || { echo "WMI LAUNCH FAILED"; exit 1; }
echo "CHAIN LAUNCHED $(date -u +%FT%TZ)"
