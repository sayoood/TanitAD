#!/bin/bash
# pod_sel.sh -- X2 RUNBOOK_X2X3 steps 3-4 on backend B_POD (AMENDMENT_ACK_X2X3_ADDENDUM2_POD, landed 11b0ba9c): selection rolls of A1's
# five EMA snapshots on the registered navtrain sample (2,089 tokens, seeds R8_LEGAL / R8_LEGAL_s1), score them (CPU), then the same for
# the five RAW snapshots (reported beside, never chosen; PREREG sec. 5).  UNCHANGED kit scripts; run ONLY after K0-POD PASS.
#   nohup setsid bash /workspace/r8ns/x2x3kit/pod_sel.sh > /workspace/r8ns/nt/x2x3/pod_sel.out 2>&1 < /dev/null &
# Markers: ZZREFUSE_<why> | kit markers ZZWROLLED_* ZZSCORED_* ZZSCOREFAIL_* | ZZSEL_ema_DONE | ZZSEL_raw_DONE | ZZSEL_ALL_DONE
set -u
K=/workspace/r8ns/x2x3kit/x2x3
. $K/x2x3_env.sh
export PATH=/workspace/r8ns/syspy/bin:$PATH
[ "$(command -v python3)" = /workspace/r8ns/syspy/bin/python3 ] || { echo ZZREFUSE_syspy_shim_not_first; exit 9; }
python3 /workspace/r8ns/syspy/verify.py | grep -q "^VERS 1.26.4 2.1.4 " || { echo ZZREFUSE_syspy_versions; exit 9; }
grep -q "ZZK0POD_DONE" $X23/pod_k0.out 2>/dev/null || { echo ZZREFUSE_no_k0pod; exit 9; }
[ -s /workspace/r8ns/x2x3kit/a1_md5.txt ] || { echo ZZREFUSE_no_md5_list; exit 10; }
( cd / && md5sum -c --quiet /workspace/r8ns/x2x3kit/a1_md5.txt ) || { echo ZZREFUSE_ckpt_md5; exit 12; }
echo "pod_sel start $(date -u +%FT%TZ); A1 checkpoints md5 OK vs Thor"
cd $X23
PRI=/workspace/locks/PRIORITY_refcv9   # sharing protocol (see pod_k0.sh): held only during each kind's GPU rolls
trap 'rm -f /workspace/locks/PRIORITY_refcv9' EXIT
STEPS="1560 3120 6239 9359 12478"
for kind in ema raw; do
  echo "refcv9 pod_sel $kind rolls (~1-1.5 h GPU) waiting since $(date -u +%FT%TZ)" > $PRI
  for i in $(seq 1 90); do [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && break; sleep 20; done
  for s in $STEPS; do
    if [ $kind = ema ]; then ck=$A1RUN/ckpt_ema_$s.pt; else ck=$A1RUN/ckpt_$s.pt; fi
    bash $K/x2x3_roll_sample.sh $kind$s $ck R8_LEGAL,R8_LEGAL_s1
    for a in R8_LEGAL R8_LEGAL_s1; do
      [ -e $X23/sample/$kind$s/bridge/READY_$a ] || { echo "ZZREFUSE_roll_${kind}${s}_$a"; exit 16; }
    done
  done
  rm -f $PRI   # GPU stage of this kind done; scoring is CPU
  for s in $STEPS; do
    for a in R8_LEGAL R8_LEGAL_s1; do bash $K/x2x3_score_sample.sh $kind$s $a; done
  done
  echo "ZZSEL_${kind}_DONE $(date -u +%FT%TZ)"
done
echo "ZZSEL_ALL_DONE $(date -u +%FT%TZ)"
