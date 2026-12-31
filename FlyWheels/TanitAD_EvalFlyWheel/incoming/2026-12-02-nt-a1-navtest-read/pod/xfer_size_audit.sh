#!/bin/bash
# xfer_size_audit.sh -- dev box, MM 2026-12-03: compare every transferred FILE (path + size) between Thor (source) and the pod (copy).
# The transfer chain only md5-checked .pt files; a navtest metric-cache pickle was found truncated on the pod (32,768 of 212,184 B,
# mtime 1970) although the item reported rsync rc 0. Metadata only on Thor (find -printf; no compute while E3 trains).
# Output: $O/<n>.thor / <n>.pod listings, $O/MISMATCH.tsv (path, thor size, pod size|MISSING). exit 0 = no mismatch | 1 = mismatches
set -u
O=E:/Projects/TanitAD-artifacts/mm/x2pod/xfer_audit; mkdir -p "$O"
POD="ssh -n -o ConnectTimeout=20 -i $HOME/.ssh/tanitad_pod -p 22056 root@69.30.85.198"
TH="ssh -n -o ConnectTimeout=20 tanitad-thor-wifi"
DIRS="${*:-/home/nvidia/r8ns/navtest/inputs /home/nvidia/r8ns/navtest/navsim_logs /home/nvidia/r8ns/navtest/nsexp /home/nvidia/r8ns/navtest/nsdata /home/nvidia/r8ns/navtest/frame_bank /home/nvidia/r8ns/navtrain/inputs /home/nvidia/r8ns/navtrain/_meta_x /home/nvidia/r8ns/navtrain/nsexp /home/nvidia/r8ns/navtrain/nsdata /home/nvidia/r8ns/navtrain/navsim_logs /home/nvidia/r8ns/navtrain/frame_bank /home/nvidia/r8ns/code /home/nvidia/navsim-thor /home/nvidia/r8ns/overlay_scipy /home/nvidia/r8ns/navtest_read/prep /home/nvidia/r8ns/navtest_read/controls /home/nvidia/r8ns/navtest_read/smoke20 /home/nvidia/r8ns/nt/launch_tree}"
: > "$O/MISMATCH.tsv"; tot=0
for d in $DIRS; do
  n=$(echo "$d" | tr '/' '_')
  timeout 900 $TH "cd '$d' && find . -type f -printf '%P\t%s\n' | LC_ALL=C sort" > "$O/$n.thor" 2>/dev/null
  timeout 900 $POD "cd '$d' && find . -type f -printf '%P\t%s\n' | LC_ALL=C sort" > "$O/$n.pod" 2>/dev/null
  tr -d '\r' < "$O/$n.pod" > "$O/$n.pod2"; mv "$O/$n.pod2" "$O/$n.pod"
  # every Thor file must exist on the pod with the same size (the pod may hold extra files, e.g. our outputs)
  awk -F'\t' -v D="$d" 'NR==FNR{p[$1]=$2; next} { if (!($1 in p)) print D"/"$1"\t"$2"\tMISSING"; else if (p[$1]!=$2) print D"/"$1"\t"$2"\t"p[$1] }' "$O/$n.pod" "$O/$n.thor" >> "$O/MISMATCH.tsv"
  c=$(wc -l < "$O/$n.thor"); tot=$((tot+c))
  echo "$(date -u +%FT%TZ) $d thor_files=$c pod_files=$(wc -l < "$O/$n.pod") mismatches_so_far=$(wc -l < "$O/MISMATCH.tsv")"
done
echo "TOTAL thor_files=$tot mismatches=$(wc -l < "$O/MISMATCH.tsv")"
[ -s "$O/MISMATCH.tsv" ] && exit 1 || exit 0
