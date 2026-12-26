#!/bin/bash
# scr_pull.sh <A|C> -- dev box: pull SCR-REWEIGHT's pod outputs, md5-checked per file (modelled on fanhead/pod/fanhead_pull.sh; no host, key or port in this file).
#   needs in the environment:  POD_SSH="ssh -n -o ConnectTimeout=20 -i <key> -p <port> root@<host>"   SCR_OUT=<an existing local folder with >= 3 GB free>
#   A = stage A (navtrain sample): the two fan dumps, the two seams, the per-token score dirs, the smoke identity records, the runner log.
#   C = stage C (navtest confirm): the two own + two pick seam score sets (CSV + counts), the dump record, the runner log. (The 12,146-token fan dumps stay on the pod.)
# No process substitution (it orphans in git bash); no deletes.
set -u -o pipefail
: "${POD_SSH:?POD_SSH is not set}"; : "${SCR_OUT:?SCR_OUT is not set}"
MODE=${1:?A or C}
D=workspace/r8ns/nt/r10read/scr_reweight
case "$MODE" in
  A) L="$D/dump/roll_sr21837/bridge/fan_R8_LEGAL.npz $D/dump/roll_sr21837/bridge/fan_R8_LEGAL_s1.npz $D/dump/roll_sr21837/bridge/seam_R8_LEGAL.npz $D/dump/roll_sr21837/bridge/seam_R8_LEGAL_s1.npz"
     L="$L $D/dump/roll_sr21837/bridge/seam_R8_LEGAL.manifest.json $D/dump/roll_sr21837/bridge/seam_R8_LEGAL_s1.manifest.json $D/dump/roll_sr21837/bridge/fan_dump_record.json"
     L="$L $D/dump/scores_s0 $D/dump/scores_s1 $D/dump/score_s0.out $D/dump/score_s1.out $D/dump/SCRID.json $D/dump/SCRID.log $D/dump/SCRID_MUTATE.json $D/dump/SCRID_mutate.log $D/dump/dump_check20.out"
     L="$L $D/pod_scr_dump.out";;
  C) L="$D/navtest/scrnt/scores_navtest $D/navtest/sc/bridge_navtest/fan_dump_record.json $D/navtest/sc/bridge_navtest/seam_R8_LEGAL.manifest.json $D/navtest/sc/bridge_navtest/seam_R8_LEGAL_s1.manifest.json"
     L="$L $D/pick_s0.out $D/pick_s1.out $D/pod_scr_confirm.out";;
  *) echo "usage: scr_pull.sh A|C"; exit 2;;
esac
mkdir -p "$SCR_OUT"
timeout 1800 $POD_SSH "cd / && tar cf - $L" | tar xf - --no-same-owner -C "$SCR_OUT" || { echo "tar pull failed"; exit 6; }
timeout 600 $POD_SSH "cd / && find $L -type f -exec md5sum {} +" | tr -d '\r' | sort -k2 > "$SCR_OUT/md5_pod_$MODE.txt" || { echo "pod md5 failed"; exit 6; }
( cd "$SCR_OUT" && find $L -type f -exec md5sum {} + | sed 's# \*# #' | sort -k2 ) > "$SCR_OUT/md5_local_$MODE.txt"
awk '{print $1, $2}' "$SCR_OUT/md5_pod_$MODE.txt" > "$SCR_OUT/md5_pod_$MODE.cmp"
awk '{print $1, $2}' "$SCR_OUT/md5_local_$MODE.txt" > "$SCR_OUT/md5_local_$MODE.cmp"
n=$(wc -l < "$SCR_OUT/md5_local_$MODE.txt")
if [ "$n" -gt 0 ] && cmp -s "$SCR_OUT/md5_pod_$MODE.cmp" "$SCR_OUT/md5_local_$MODE.cmp"; then echo "pulled $n files, md5 equal"; else echo "MD5 MISMATCH or empty ($n)"; exit 6; fi
exit 0
