#!/bin/bash
# x3_pull_read.sh pull|read -- dev box, MM 2026-12-03: X3 (PREREG_X3 sha 147f8abf) after ZZX3_ALL_DONE on the pod.
#   pull : tar the pod's X3 outputs (r8off / r8knock / a1knock scores + counts, seams + manifests, knockout records, identity, pod_x3.out)
#          into $NV (the X2 pull root; the a1 = A1-off arm is already there from X2) and compare md5 file by file.
#   read : x3_read.py (banked 02f8139f) + the four families, knock minus off, per checkpoint and seed (paired_families_navsim, seams).
set -u -o pipefail
PH=${1:-}
W=E:/Projects/TanitAD-artifacts/mm/x2pod
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
POD="ssh -n -o ConnectTimeout=20 -i $HOME/.ssh/tanitad_pod -p 22056 root@69.30.85.198"
KIT=FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-02-nt-a1-navtest-read
B8=FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-19-refcv8-navsim/code/navsim_bars8.py
LOG=$W/x3_pull_read.log
say() { echo "$(date -u +%FT%TZ) [$PH] $*" | tee -a "$LOG"; }
RK=$(ls -d $W/readkit/* 2>/dev/null | tail -1)
NV=$W/navtest
X=$NV/workspace/r8ns/nt/x2x3; S=$X/navtest; O=$W/X3
c() { echo "$S/$1/scores_navtest/r8nt_$1_$2/r8nt_$1_$2.csv"; }

case $PH in
pull)
  L=""
  for t in r8off r8knock a1knock; do
    for a in R8_LEGAL R8_LEGAL_s1; do
      L="$L workspace/r8ns/nt/x2x3/navtest/$t/scores_navtest/r8nt_${t}_$a workspace/r8ns/nt/x2x3/navtest/$t/bridge_navtest/seam_$a.npz workspace/r8ns/nt/x2x3/navtest/$t/bridge_navtest/seam_$a.manifest.json"
    done
    L="$L workspace/r8ns/nt/x2x3/navtest/$t/bridge_navtest/x3_knockout_record.json workspace/r8ns/nt/x2x3/navtest/$t/post_gate.log workspace/r8ns/nt/x2x3/navtest/$t/cuda_controls.json"
  done
  for f in X3_identity.json X3_identity.log X3_identity_MUTATE.json X3_identity_mutate.log pod_x3.out pod_pipe.out; do L="$L workspace/r8ns/nt/x2x3/$f"; done
  timeout 1200 $POD "cd / && tar cf - $L" | tar xf - -C "$NV" || { say "tar pull failed"; exit 6; }
  timeout 300 $POD "cd / && find $L -type f -exec md5sum {} +" | tr -d '\r' | sort -k2 > "$NV/md5_pod_x3.txt" || { say "pod md5 failed"; exit 6; }
  ( cd "$NV" && find $L -type f -exec md5sum {} + | sed 's# \*# #' | sort -k2 ) > "$NV/md5_local_x3.txt"
  n=$(wc -l < "$NV/md5_local_x3.txt")
  if [ "$n" -gt 0 ] && diff -q <(awk '{print $1, $2}' "$NV/md5_pod_x3.txt") <(awk '{print $1, $2}' "$NV/md5_local_x3.txt") > /dev/null; then
    say "pulled $n files, md5 equal"; else say "MD5 MISMATCH or empty ($n)"; exit 6; fi
  exit 0 ;;
read)
  [ -n "$RK" ] || { say "no readkit"; exit 2; }
  mkdir -p "$O"
  "$PY" "$W/x3_read.py" --x2read "$RK/$KIT/code/x2_read.py" --inputs "$NV/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz" \
    --r8off-s0 "$(c r8off R8_LEGAL)" --r8off-s1 "$(c r8off R8_LEGAL_s1)" --r8knock-s0 "$(c r8knock R8_LEGAL)" --r8knock-s1 "$(c r8knock R8_LEGAL_s1)" \
    --a1off-s0 "$(c a1 R8_LEGAL)" --a1off-s1 "$(c a1 R8_LEGAL_s1)" --a1knock-s0 "$(c a1knock R8_LEGAL)" --a1knock-s1 "$(c a1knock R8_LEGAL_s1)" \
    --rec-r8off "$S/r8off/bridge_navtest/x3_knockout_record.json" --rec-r8knock "$S/r8knock/bridge_navtest/x3_knockout_record.json" \
    --rec-a1knock "$S/a1knock/bridge_navtest/x3_knockout_record.json" \
    --bars8-path "$RK/$B8" --ci-path "$RK/taniteval/adapters/navsim_ci.py" --out "$O/X3_VERDICT.json" > "$O/x3_read.out" 2> "$O/x3_read.err"
  rc=$?; say "x3_read rc=$rc $(tail -n 1 "$O/x3_read.out")"
  for s in R8_LEGAL R8_LEGAL_s1; do
    for p in "r8off r8knock refcv8" "a1 a1knock A1"; do
      set -- $p
      "$PY" "$RK/paired_families_navsim.readkit.py" --inputs "$NV/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz" \
        --seam-a "$S/$1/bridge_navtest/seam_$s.npz" --seam-b "$S/$2/bridge_navtest/seam_$s.npz" --name-a "${3}_off_$s" --name-b "${3}_knock_$s" \
        --label "X3 $3 knock minus off navtest $s (B_POD)" --out "$O/families_${3}_knock_minus_off_$s.json" > "$O/families_${3}_knock_minus_off_$s.log" 2>&1
      say "families $3 knock-off $s rc=$?"
    done
  done
  exit $rc ;;
*) echo "phase pull|read"; exit 2 ;;
esac
