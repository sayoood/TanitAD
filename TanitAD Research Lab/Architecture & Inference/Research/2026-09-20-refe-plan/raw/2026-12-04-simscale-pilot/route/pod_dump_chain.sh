#!/usr/bin/env bash
# SimScale pilot: C1 forward on the 20,000 pilot scenes (ss_dump.py, certified Level 2 path), pod A5000, MM 2026-12-04.
# GPU protocol (/workspace/SHARING.md), same helper as Level 3's l3_chain.sh: flock gpu.lock, refuse while PRIORITY_refcv9
# exists or another compute app runs (rc 75/76/77 -> wait 120 s, retry).  Blocks of <= ~45 min; 180 s pause between blocks so
# Level 3 (also REFe) gets its unit in.  Step 0: yaw-source check (fd vs canbus on the first 200 scenes).  Resumable (parts).
R=/workspace/refe; S=$R/simscale/route; LOCK=/workspace/locks/gpu.lock; PRIO=/workspace/locks/PRIORITY_refcv9
LOG=$S/dump_chain.log; ST=$S/dump_chain.status; N=20000
cd $S || exit 9
exec 9>$S/dump_chain.lock; flock -n 9 || { echo "another dump chain holds the lock"; exit 9; }
export REFE_BACKBONE_ROOT=$S/empty_backbone OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=$R/code:$S
PY=$R/venv/bin/python; C1=$R/ckpt/p5c/c1/model_final.pt; SHA=$(cut -d' ' -f1 $R/ckpt/p5c/c1/model_final_sha256_C1.txt)
COMMON="-W ignore ss_dump.py --index index_full/ss_index.csv --ckpt $C1 --ckpt-sha256 $SHA --calib-table calib_table_564.json --device cuda --batch 4 --tf32 on --part-size 200 --no-s"
log() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
status() { echo "$* $(date -u +%FT%TZ)" > $ST; }
gpu_run() {
  local lf=$1; shift
  flock -E 77 -w 600 $LOCK bash -c 'if [ -e "$1" ]; then exit 75; fi; if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then exit 76; fi; lf=$2; shift 2; exec "$@" >> "$lf" 2>&1' _ $PRIO "$lf" "$@"
}
gpu_retry() {
  local rc
  while :; do
    while [ -e $PRIO ]; do sleep 60; done
    gpu_run "$@"; rc=$?
    case $rc in 75|76|77) log "GPU protocol refusal rc $rc: wait 120 s"; sleep 120;; *) return $rc;; esac
  done
}
mkdir -p empty_backbone dump_fd dump_canbus
status "DUMP_RUNNING step0"
log "START sha=${SHA:0:12}"
t0=$(date +%s)
gpu_retry $S/dump_fd.log $PY $COMMON --out-dir dump_fd --limit 200 || { log "STOP fd block0 rc $?"; status "DUMP_STOPPED fd block0"; exit 1; }
t1=$(date +%s); per=$(( (t1 - t0) ))
log "block0 200 scenes in ${per}s (incl. load)"
gpu_retry $S/dump_canbus.log $PY $COMMON --out-dir dump_canbus --limit 200 --yaw-source canbus || { log "STOP canbus rc $?"; status "DUMP_STOPPED canbus"; exit 1; }
log "yaw check dump done"
# block size from block 0: aim at ~45 min per block, in whole parts of 200, within [1000, 6000]
B=$(( 2700 * 200 / (per > 1 ? per : 1) / 200 * 200 )); [ $B -lt 1000 ] && B=1000; [ $B -gt 6000 ] && B=6000
log "block size $B scenes"
lim=200
while [ $lim -lt $N ]; do
  lim=$(( lim + B )); [ $lim -gt $N ] && lim=$N
  status "DUMP_RUNNING limit=$lim"
  gpu_retry $S/dump_fd.log $PY $COMMON --out-dir dump_fd --limit $lim || { log "STOP fd limit $lim rc $?"; status "DUMP_STOPPED fd limit $lim"; exit 1; }
  log "block to $lim done; parts $(ls dump_fd/part_*.npz 2>/dev/null | wc -l)"
  [ $lim -lt $N ] && sleep 180
done
log "ALL DONE parts $(ls dump_fd/part_*.npz | wc -l)"
status "DUMP_DONE parts=$(ls dump_fd/part_*.npz | wc -l)"
