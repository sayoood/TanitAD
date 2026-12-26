#!/bin/bash
# pod_a1xc_sel.sh -- A1X-C selection rolls on B_POD (Amendment 2 "Selection and plateau"). Derived in structure from A1's pod_sel.sh.
# The 4 EMA snapshots first (priority order), scored on the pod CPU, then the 4 RAW (reported beside, never chosen).
#   nohup setsid bash /workspace/r8ns/x2x3kit/a1xc/pod_a1xc_sel.sh > /workspace/r8ns/nt/x4c/pod_a1xc_sel.out 2>&1 < /dev/null &
# Markers: ZZREFUSE_<why> | ZZWROLLED_* ZZSCORED_* | ZZSEL_ema_DONE | ZZSEL_raw_DONE | ZZSEL_ALL_DONE.   Add --dry to print the gates only.
set -u
DRYRUN=0; [ "${1:-}" = --dry ] && DRYRUN=1
K=/workspace/r8ns/x2x3kit/a1xc
. $K/a1xc_env.sh
export PATH=/workspace/r8ns/syspy/bin:$PATH
ref() { echo "$1 $2"; [ $DRYRUN = 1 ] && return 0; exit "${3:-9}"; }
[ "$(command -v python3)" = /workspace/r8ns/syspy/bin/python3 ] || ref ZZREFUSE_syspy_shim_not_first "$(command -v python3)"
python3 /workspace/r8ns/syspy/verify.py | grep -q "^VERS 1.26.4 2.1.4 " || ref ZZREFUSE_syspy_versions ""
grep -q "ZZK0POD_DONE" $A1_X23/pod_k0.out 2>/dev/null || ref ZZREFUSE_no_k0pod "$A1_X23/pod_k0.out (backend admission, A1's K0-POD PASS)"
[ -s $K/a1xc_md5.txt ] || ref ZZREFUSE_no_md5_list "$K/a1xc_md5.txt (dev/mk_a1xc_md5.sh --write)" 10
( cd / && md5sum -c --quiet $K/a1xc_md5.txt ) || ref ZZREFUSE_ckpt_md5 "" 12
for s in $A1X_STEPS; do for kind in $KINDS; do
  [ $kind = ema ] && f=$A1XRUN/ckpt_ema_$s.pt || f=$A1XRUN/ckpt_$s.pt
  [ -s $f ] || ref ZZREFUSE_missing_ckpt "$f" 10
done; done
[ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 15 ] || ref ZZREFUSE_disk_lt15G ""
[ $DRYRUN = 1 ] && { echo "ZZDRY_END (gates printed above; nothing rolled)"; exit 0; }
echo "pod_a1xc_sel start $(date -u +%FT%TZ)"
cd $X23
PRI=/workspace/locks/PRIORITY_refcv9      # SHARING.md protocol; held only during each kind's GPU rolls
trap 'rm -f /workspace/locks/PRIORITY_refcv9' EXIT
for kind in $KINDS; do
  echo "refcv10 A1X-C pod_a1xc_sel $kind rolls (~1.0 h GPU ESTIMATED) waiting since $(date -u +%FT%TZ)" > $PRI
  for i in $(seq 1 90); do [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && break; sleep 20; done
  for s in $A1X_STEPS; do
    if [ $kind = ema ]; then ck=$A1XRUN/ckpt_ema_$s.pt; else ck=$A1XRUN/ckpt_$s.pt; fi
    bash $K/a1xc_roll_sample.sh $kind$s $ck R8_LEGAL,R8_LEGAL_s1
    for a in R8_LEGAL R8_LEGAL_s1; do [ -e $X23/sample/$kind$s/bridge/READY_$a ] || { echo "ZZREFUSE_roll_${kind}${s}_$a"; exit 16; }; done
  done
  rm -f $PRI
  for s in $A1X_STEPS; do for a in R8_LEGAL R8_LEGAL_s1; do bash $K/a1xc_score_sample.sh $kind$s $a; done; done
  echo "ZZSEL_${kind}_DONE $(date -u +%FT%TZ)"
done
echo "ZZSEL_ALL_DONE $(date -u +%FT%TZ)"
