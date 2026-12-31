#!/bin/bash
# fanhead_pull.sh -- dev box, MM 2026-12-03: pull E-NS-HEAD's outputs from the pod after ZZFHCHAIN_END rc=0, md5-checked per file.
#   verdict/ (FANHEAD_VERDICT.json, read.out, oracle seams, families), the run's own seams + manifests + fan_dump_record, the per-token
#   score records, the SMOKE identity records, pod_fanhead.out / fanhead_chain.out.  The per-token score npz dirs are tarred whole.
set -u -o pipefail
W=E:/Projects/TanitAD-artifacts/mm/x2pod
POD="ssh -n -o ConnectTimeout=20 -i $HOME/.ssh/tanitad_pod -p 22056 root@69.30.85.198"
O=$W/fanhead_out
LOG=$W/fanhead_pull.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
mkdir -p "$O"
B=workspace/r8ns/nt/x2x3/fanhead
L="$B/verdict $B/roll_fh12478/bridge/seam_R8_LEGAL.npz $B/roll_fh12478/bridge/seam_R8_LEGAL_s1.npz"
L="$L $B/roll_fh12478/bridge/seam_R8_LEGAL.manifest.json $B/roll_fh12478/bridge/seam_R8_LEGAL_s1.manifest.json $B/roll_fh12478/bridge/fan_dump_record.json"
L="$L $B/roll_fh12478/bridge/fan_R8_LEGAL.npz $B/roll_fh12478/bridge/fan_R8_LEGAL_s1.npz $B/scores_s0 $B/scores_s1"
L="$L $B/FANID.json $B/FANID.log $B/FANID_MUTATE.json $B/FANID_mutate.log $B/smoke_score.out $B/score_s0.out $B/score_s1.out"
L="$L workspace/r8ns/nt/x2x3/pod_fanhead.out workspace/r8ns/nt/x2x3/pod_fanhead_r2.out workspace/r8ns/nt/x2x3/fanhead_chain.out"
timeout 1800 $POD "cd / && tar cf - $L" | tar xf - --no-same-owner -C "$O" || { say "tar pull failed"; exit 6; }
timeout 600 $POD "cd / && find $L -type f -exec md5sum {} +" | tr -d '\r' | sort -k2 > "$O/md5_pod.txt" || { say "pod md5 failed"; exit 6; }
( cd "$O" && find $L -type f -exec md5sum {} + | sed 's# \*# #' | sort -k2 ) > "$O/md5_local.txt"
n=$(wc -l < "$O/md5_local.txt")
if [ "$n" -gt 0 ] && diff -q <(awk '{print $1, $2}' "$O/md5_pod.txt") <(awk '{print $1, $2}' "$O/md5_local.txt") > /dev/null; then
  say "pulled $n files, md5 equal"; else say "MD5 MISMATCH or empty ($n)"; exit 6; fi
grep -h ZZFANHEAD "$O/$B/verdict/read.out" | tee -a "$LOG"
exit 0
