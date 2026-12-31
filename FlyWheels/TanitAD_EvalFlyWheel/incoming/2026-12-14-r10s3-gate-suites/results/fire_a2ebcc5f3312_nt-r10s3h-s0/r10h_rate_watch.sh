#!/bin/bash
# MM 4a3d05 2026-12-19: wait until R10-H (nt-r10s3h-s0) has >= 3 train rows in metrics.jsonl after the 12478 resume, then print s/step between
# consecutive train rows (elapsed_s differences, same launch) and the approval bar (10.5 s/step, D-S3-FINAL-1). Polls every 5 min, <= 4 h.
H=tanitad-thor-wifi
for i in $(seq 1 48); do
  out="$(ssh -n -o BatchMode=yes -o ConnectTimeout=20 $H '/home/nvidia/venvs/tanitad-train/bin/python -c "
import json,math
rows=[json.loads(l) for l in open(\"/home/nvidia/r8ns/nt/runs/nt-r10s3h-s0/metrics.jsonl\") if l.strip()]
tr=[r for r in rows if \"loss\" in r and \"step\" in r and r[\"step\"]>=12478]
print(\"ROWS\",len(tr))
for a,b in zip(tr,tr[1:]):
    ds=b[\"step\"]-a[\"step\"]; de=b[\"elapsed_s\"]-a[\"elapsed_s\"]
    print(\"STEP\",a[\"step\"],\"->\",b[\"step\"],\"s_per_step\",round(de/ds,3) if ds>0 else None,\"finite\",all(math.isfinite(v) for v in b.values() if isinstance(v,float)))
"' 2>&1 | tr -d '\r')"
  n="$(echo "$out" | grep -oE '^ROWS [0-9]+' | cut -d' ' -f2)"
  if [ "${n:-0}" -ge 3 ]; then echo "$out"; echo "bar 10.5 s/step"; echo ZZR10HRATE-DONE; exit 0; fi
  sleep 300
done
echo "$out"; echo ZZR10HRATE-TIMEOUT
