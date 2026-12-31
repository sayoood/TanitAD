#!/bin/bash
# v3 gated, chunked, resumable per-frame dump for ep60 and ep103. Sentinel: work/dump.done (ALL done) ; per-chunk sentinel = chunk's heads npz. Log: work/pipeline.log
V=C:/Users/Admin/e3video_work/v3; PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe; BASH="C:/Program Files/Git/bin/bash.exe"
cd $V; mkdir -p work/chunks
log(){ echo "[$(date +%T)] $*" >> work/pipeline.log; }
GATE_TIMEOUT=${GATE_TIMEOUT:-1800}
# 1) smoke (2 windows) -> measured peak
if ! grep -q '"killed_by_floor": false' work/smoke_peak.json 2>/dev/null; then
  $PY -I analysis/gate.py ${SMOKE_GATE_GB:-7} $GATE_TIMEOUT >> work/pipeline.log 2>&1 || { log "SMOKE GATE NOT MET"; exit 3; }
  rm -rf work/smoke_ep60
  $PY -I analysis/memwatch.py work/smoke_peak.json 0.8 -- "$BASH" code/runners/run_dump3.sh $V/work/smoke_ep60 60 --all-rows --max-windows 2 > work/smoke.log 2>&1
  log "smoke rc=$? $(tr -d '\n ' < work/smoke_peak.json)"
  grep -q '"killed_by_floor": false' work/smoke_peak.json && grep -q '"rc": 0' work/smoke_peak.json || { log "SMOKE FAILED/KILLED"; exit 4; }
fi
PEAK=$($PY -I -c "import json;print(json.load(open('work/smoke_peak.json'))['peak_commit_gb'])")
NEED=$($PY -I -c "print(round($PEAK+3,2))")
log "smoke peak commit $PEAK GB -> chunk gate $NEED GB"
run_chunk(){ # ep tag lo hi
  local ep=$1 tag=$2 lo=$3 hi=$4 out=$V/work/chunks/ep$1_$2
  [ -f $out/heads_ep$(printf %03d $ep).npz ] && { log "skip ep$ep $tag"; return 0; }
  $PY -I analysis/gate.py $NEED $GATE_TIMEOUT >> work/pipeline.log 2>&1 || { log "CHUNK GATE NOT MET ep$ep $tag"; return 3; }
  rm -rf $out
  $PY -I analysis/memwatch.py work/peak_ep${ep}_$tag.json 0.6 -- "$BASH" code/runners/run_dump3.sh $out $ep --all-rows --ws-range $lo:$hi > work/dump_ep${ep}_$tag.log 2>&1
  local rc=$?; log "ep$ep $tag [$lo:$hi] rc=$rc $(tr -d '\n ' < work/peak_ep${ep}_$tag.json)"
  [ $rc -eq 0 ] || return $rc
}
for spec in "60 c0 7 49" "60 c1 50 92" "60 c2 93 135" "60 c3 136 177" "103 c0 8 49" "103 c1 50 91" "103 c2 92 133" "103 c3 134 173"; do
  set -- $spec; run_chunk $1 $2 $3 $4 || { log "STOP at $spec"; exit 5; }
done
for ep in 60 103; do $PY -I analysis/merge_chunks.py $ep >> work/pipeline.log 2>&1; done
echo DONE > work/dump.done; log "ALL DONE"
