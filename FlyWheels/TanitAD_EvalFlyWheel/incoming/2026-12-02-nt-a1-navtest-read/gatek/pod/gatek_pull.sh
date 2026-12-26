#!/bin/bash
# gatek_pull.sh -- dev box, MM 2026-12-03: after ZZGKCHAIN_END rc=0, run the E-GATE-K families on the pod (gatek_fam.sh, CPU, ~1 min),
#   then pull E-GATE-K's outputs md5-checked per file: $X23/gatek (verdict, SMOKE/G1 records, roll + score logs, families), the
#   gk0p5 / gk2 / gk4 roll bridges (seams + gatek_record.json), the SMOKE roll dirs, the six r8sel_gk* score dirs, the chain logs.
set -u -o pipefail
W=E:/Projects/TanitAD-artifacts/mm/x2pod
POD="ssh -n -o ConnectTimeout=20 -i $HOME/.ssh/tanitad_pod -p 22056 root@69.30.85.198"
O=$W/gatek_out
LOG=$W/gatek_pull.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
mkdir -p "$O"
X=workspace/r8ns/nt/x2x3
timeout 900 $POD "bash /workspace/r8ns/x2x3kit/gatek/gatek_fam.sh > /$X/gatek/gatek_fam.out 2>&1; tail -8 /$X/gatek/gatek_fam.out" | tee -a "$LOG"
L="$X/gatek $X/sample/gk0p5 $X/sample/gk2 $X/sample/gk4 $X/sample/gkplain20 $X/sample/gk1x20 $X/sample/gk2x20"
for k in 0p5 2 4; do L="$L $X/sample/scores/r8sel_gk${k}_R8_LEGAL $X/sample/scores/r8sel_gk${k}_R8_LEGAL_s1"; done
L="$L $X/pod_gatek.out $X/gatek_chain.out"
timeout 1800 $POD "cd / && tar cf - $L" | tar xf - --no-same-owner -C "$O" || { say "tar pull failed"; exit 6; }
timeout 600 $POD "cd / && find $L -type f -exec md5sum {} +" | tr -d '\r' | sort -k2 > "$O/md5_pod.txt" || { say "pod md5 failed"; exit 6; }
( cd "$O" && find $L -type f -exec md5sum {} + | sed 's# \*# #' | sort -k2 ) > "$O/md5_local.txt"
n=$(wc -l < "$O/md5_local.txt")
if [ "$n" -gt 0 ] && diff -q <(awk '{print $1, $2}' "$O/md5_pod.txt") <(awk '{print $1, $2}' "$O/md5_local.txt") > /dev/null; then
  say "pulled $n files, md5 equal"; else say "MD5 MISMATCH or empty ($n)"; exit 6; fi
grep -h ZZGATEK "$O/$X/gatek/verdict/read.out" | tee -a "$LOG"
exit 0
