#!/usr/bin/env bash
# (public-repo copy: the local pod-access file path is redacted to $POD_ACCESS_FILE)
# MM 2026-12-06: PREREG_SSPOOL.md sec 8 rows 2-3 (frozen card).  Unattended, launched detached (WMI):
#   1 WAIT  until C:, E: or F: has >= 8.6 GB free (3.6 GB of inputs + the PI's 5 GB floor); poll every 15 min, cap 6 days.
#   2 PULL  (download only, pod -> dev box) the SimScale meta pkls (meta_x) and C1's dump parts (dump_fd), each verified by a pod-side sha256 manifest;
#           the label index must equal the dev-box copy (sha256 9c9920c3...).  3 attempts.
#   3 LABEL ss_label.py props, 2 single-thread workers (--shard 0/2, 1/2), behind cgate (commit memory), one persistent process per shard.
# Markers: $M/{WAIT,PULL,LABELS}.{DONE,FAILED}.  Log: $L.  It never deletes anything; it never pushes anything to the pod.
set -o pipefail
export HOME=/c/Users/Admin
export PATH="/usr/bin:/mingw64/bin:$PATH"
B=/e/Projects/TanitAD-artifacts/simscale/labelrun
M=$B/markers; L=$B/chain.log
mkdir -p "$M" "$B/logs"
say() { echo "[$(date -u +%FT%TZ)] $*" >> "$L"; }
mark() { : > "$M/$1"; say "MARK $1"; }
NEED_KB=$((8600 * 1024))
IDX_SHA=9c9920c3583512c24d223f50ff535c60adc1f7309086dfe4a3edb3b3d3ac269e
IDXW=E:/Projects/TanitAD-artifacts/simscale/route/pod_index/ss_index.csv
say "chain start pid $$"

# ---- 1 WAIT
if [ ! -f "$M/WAIT.DONE" ]; then
  cap=$(( $(date +%s) + 6 * 86400 )); D=""
  while :; do
    for d in c e f; do
      av=$(df -k "/$d" | awk 'NR==2{print $4}')
      if [ "${av:-0}" -ge "$NEED_KB" ]; then D=$d; break 2; fi
    done
    if [ "$(date +%s)" -ge "$cap" ]; then say "no drive reached 8.6 GB free in 6 days"; mark WAIT.FAILED; exit 3; fi
    sleep 900
  done
  echo "$D" > "$M/drive.txt"
  say "drive $D chosen: $(df -h "/$D" | awk 'NR==2{print $4}') free"
  mark WAIT.DONE
fi
D=$(cat "$M/drive.txt"); R=/$D/ss_label; RW=${D^^}:/ss_label
if [ "$D" = c ]; then R=/c/Users/Admin/ss_label; RW=C:/Users/Admin/ss_label; fi   # 12-06 07:50Z: after the reboot C: has 24 GB free; never a top-level C: folder
mkdir -p "$R"

# ---- 2 PULL
. <(sed 's/^/P_/' "$POD_ACCESS_FILE" | grep -E '^P_(host|port|user)=')
SSH=(ssh -o ConnectTimeout=30 -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -i /c/Users/Admin/.ssh/tanitad_pod -p "$P_port" "$P_user@$P_host")
if [ ! -f "$M/PULL.DONE" ]; then
  ok=0
  for att in 1 2 3; do
    say "pull attempt $att"
    pidx=$("${SSH[@]}" 'sha256sum /workspace/refe/simscale/route/index_full/ss_index.csv' 2>/dev/null | cut -c1-64)
    if [ "$pidx" != "$IDX_SHA" ]; then say "pod index sha256 '${pidx:0:12}' != dev-box copy ${IDX_SHA:0:12}: STOP (the MM decides)"; mark PULL.FAILED; exit 4; fi
    "${SSH[@]}" 'cd /workspace/refe/simscale && find meta_x -name "*.pkl" -print0 | sort -z | xargs -0 nice -n 19 sha256sum' > "$R/manifest_meta.sha256" 2>> "$B/logs/pull.err" \
      && "${SSH[@]}" 'cd /workspace/refe/simscale/route && nice -n 19 sha256sum dump_fd/part_*.npz' > "$R/manifest_dump.sha256" 2>> "$B/logs/pull.err" \
      && "${SSH[@]}" 'cd /workspace/refe/simscale && nice -n 19 tar -cf - meta_x' 2>> "$B/logs/pull.err" | tar -C "$R" -xf - \
      && "${SSH[@]}" 'cd /workspace/refe/simscale/route && nice -n 19 tar -cf - dump_fd' 2>> "$B/logs/pull.err" | tar -C "$R" -xf - \
      && (cd "$R" && sha256sum -c --quiet manifest_meta.sha256 manifest_dump.sha256 >> "$B/logs/pull_verify.log" 2>&1)
    rc=$?
    nm=$(wc -l < "$R/manifest_meta.sha256"); nd=$(wc -l < "$R/manifest_dump.sha256")
    say "pull attempt $att rc $rc: meta pkls $nm, dump parts $nd, $(du -sh "$R" | cut -f1) on $D:"
    if [ "$rc" = 0 ] && [ "$nm" -gt 0 ] && [ "$nd" -gt 0 ]; then ok=1; break; fi
    sleep 600
  done
  [ "$ok" = 1 ] || { mark PULL.FAILED; exit 5; }
  mark PULL.DONE
fi

# ---- 3 LABEL
if [ ! -f "$M/LABELS.DONE" ]; then
  PKW="F:/TanitAD_p5cread_tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
  NAV=F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896
  export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$NAV;$PKW/refe;$PKW/eval/instruments"
  export TANITAD_NAVSIM_ROOT=F:/Archive/devbox-C/navsim NUPLAN_MAPS_ROOT=F:/Archive/devbox-C/navsim/data/maps
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
  PY=C:/Users/Admin/navsim-crun/venv/Scripts/python.exe
  TPY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
  CG=E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py
  mkdir -p "$R/lab" "$R/work0" "$R/work1"
  for i in 0 1; do
    "$TPY" -I "$CG" 4000 7200 -- "$PY" E:/Projects/TanitAD-artifacts/simscale/route/ss_label.py props \
      --pkl-dir "$RW/meta_x" --index "$IDXW" --dump-glob "$RW/dump_fd/part_*.npz" --work "$RW/work$i" --out-dir "$RW/lab" --shard "$i/2" \
      > "$B/logs/label_$i.log" 2>&1 < /dev/null &
    eval "P$i=\$!"
    sleep 60
  done
  wait "$P0"; r0=$?; wait "$P1"; r1=$?
  nd=$(wc -l < "$R/manifest_dump.sha256")
  nl=$(ls "$R/lab" | grep -c '^lab_part_.*\.npz$')
  say "labels: worker rc $r0 / $r1; $nl lab_part npz for $nd dump parts"
  if [ "$r0" = 0 ] && [ "$r1" = 0 ] && [ "$nl" = "$(wc -l < "$R/manifest_dump.sha256")" ]; then mark LABELS.DONE; else mark LABELS.FAILED; exit 6; fi
fi
say "chain end"
