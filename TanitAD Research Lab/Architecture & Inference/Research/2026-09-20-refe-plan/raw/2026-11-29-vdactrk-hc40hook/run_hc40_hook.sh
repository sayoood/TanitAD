#!/bin/bash
# VDAC-TRK HC40 hook (build 2026-11-29): waits for the main chain, builds the HC40 job, dumps the three trained heads on the 40 HC40 logs, assembles, scores IoU, calibrates m*.
# Markers (F:/vdactrk_run/markers): HC40_JOB.DONE | HC40_DUMP.DONE/.FAILED | HC40_ASSEMBLE.DONE/.FAILED | HC40_IOU.DONE/.FAILED | HC40_CAL.DONE/.FAILED | HC40_ALL.DONE.  Log: F:/vdactrk_run/HC40.log (UTC).
# DRY=1: prints every command, builds ONLY the job (into hc40hook/dry/); writes nothing under F:/vdactrk_run.   DRY=2: DRY=1 plus the synthetic-field glue test (assemble, IoU, calibrate on noise fields) under hc40hook/dry/.
# Exit codes: 0 done, 3 CHAIN.FAILED seen, 4 CTRL-PLAN (dump != B6 forward) not bit-identical, 1 any other step failure.
H=E:/Projects/TanitAD-artifacts/vdactrk/hc40hook
CHD=E:/Projects/TanitAD-artifacts/vdactrk/chain
DRY=${DRY:-0}
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
if [ "$DRY" = 0 ]; then
  source $CHD/vdt_env.sh                       # RUN, PKG, PYD, memgate, ...; mkdir -p only inside F:/vdactrk_run
  say() { echo "[$(date -u +%FT%TZ)] HC40 $*" >> "$RUN/HC40.log"; echo "[$(date -u +%FT%TZ)] HC40 $*"; }
  run() { "$@"; }
else
  eval "$(grep -E '^(RUN|PKR|TIP|PKG|PYD|CH|C1|C1SHA)=' $CHD/vdt_env.sh | sed 's/[[:space:]]*#.*$//')"
  export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
  mkdir -p $H/dry
  say() { echo "[$(date -u +%FT%TZ)] HC40-DRY $*" | tee -a $H/dry/dry_run.log; }
  run() { echo "WOULD RUN: $*" | tee -a $H/dry/dry_run.log; }
  memgate() { echo "WOULD memgate $1 (commit free >= 6000 MB x3)" | tee -a $H/dry/dry_run.log; }
fi
M=$RUN/markers; LG=$RUN/logs
VD="$PKG/raw/2026-11-28-vdactrk"
PLAN=$RUN/plan
[ "$DRY" = 0 ] || { PLAN=$H/dry; M=$H/dry/markers; LG=$H/dry/logs; mkdir -p $M $LG; }
fail() { echo "$1 $(date -u +%FT%TZ)" > $M/HC40_$2.FAILED; say "FAILED $2: $1"; exit "${3:-1}"; }
say "start pid $$ DRY=$DRY"
# ---- 0. wait for the main chain (CHAIN.DONE = navtest dump assembled); refuse on CHAIN.FAILED
if [ "$DRY" = 0 ]; then
  until [ -f $M/CHAIN.DONE ]; do
    [ -f $M/CHAIN.FAILED ] && { say "CHAIN.FAILED present: $(cat $M/CHAIN.FAILED); refusing"; exit 3; }
    sleep 120
  done
  [ -f $M/CHAIN.FAILED ] && { say "CHAIN.FAILED present alongside CHAIN.DONE; refusing"; exit 3; }
  for a in s0 s1 shuf; do [ -f $RUN/train_$a/aux_drv.pt ] || fail "missing $RUN/train_$a/aux_drv.pt" JOB; done
  say "CHAIN.DONE seen; heads present"
else
  say "WOULD wait for $M/CHAIN.DONE (refuse on CHAIN.FAILED, exit 3) and require $RUN/train_{s0,s1,shuf}/aux_drv.pt"
fi
# ---- 1. job (tokens = B6 hc40_dump.npz: 3,482 / 40 logs, asserted inside)
if [ ! -f $M/HC40_JOB.DONE ] || [ "$DRY" != 0 ]; then
  say "JOB build into $PLAN"
  $PYD $H/hc40_job.py --out-dir $PLAN >> "$LG/hc40_job.log" 2>&1 || fail "hc40_job failed: $(tail -1 $LG/hc40_job.log | cut -c1-300)" JOB
  [ "$DRY" = 0 ] && date -u +%FT%TZ > $M/HC40_JOB.DONE
fi
# ---- 2. dump the three heads on HC40 (hc40_heads_dump.py: metadata route + vdt_dump's tap/heads; per-log GPU lock inside, ENS has priority via the chain_active mark; resumable per log)
if [ ! -f $M/HC40_DUMP.DONE ]; then
  [ -f $M/HC40_DUMP.FAILED ] && { say "HC40_DUMP.FAILED present from an earlier run: inspect, delete it, relaunch"; exit 1; }
  memgate hc40dump
  say "DUMP start"
  unset CUDA_VISIBLE_DEVICES
  run $PYD $H/hc40_heads_dump.py --job $PLAN/job_hc40.json --head s0=$RUN/train_s0/aux_drv.pt --head s1=$RUN/train_s1/aux_drv.pt --head shuf=$RUN/train_shuf/aux_drv.pt \
      --out-dir $RUN/dump_hc40 --require-bit-identical --jobname vdactrk-hc40-dump >> $LG/dump_hc40.log 2>&1
  rc=$?
  if [ "$DRY" = 0 ]; then
    [ $rc -eq 0 ] || fail "DUMP rc $rc (4 = CTRL-PLAN not bit-identical to the B6 forward): $(tail -2 $LG/dump_hc40.log | tr '\n' ' ' | cut -c1-300)" DUMP $rc
    n=$(ls $RUN/dump_hc40/*.npz 2>/dev/null | wc -l)
    [ "$n" = 40 ] || fail "dump has $n per-log npz, expected 40" DUMP
    date -u +%FT%TZ > $M/HC40_DUMP.DONE; say "DUMP DONE (40 logs)"
  fi
fi
# ---- 3. assemble -> hc40.npz (the reader's HC40 dump: dk_HT_s0/s1/SHUF + dk_HT_s0_flip + props8 + log).  d_k uses the SAME package as the navtest assemble ($PKG field_loss), as the chain does.
if [ ! -f $M/HC40_ASSEMBLE.DONE ]; then
  say "ASSEMBLE"
  export TANITAD_REFE_PKG="$PKG"
  run $PYD "$VD/vdt_dump.py" --assemble $RUN/dump_hc40 --trk-glob "F:/vdactrk_trk_hc40/trk/*/trk_*of*_part*.npz" --assemble-out $RUN/hc40.npz --hc40 > $LG/hc40_assemble.log 2>&1 \
    || fail "assemble failed: $(tail -1 $LG/hc40_assemble.log | cut -c1-300)" ASSEMBLE
  if [ "$DRY" = 0 ]; then
    $PYD -c "
import numpy as np, sys
z=np.load('$RUN/hc40.npz'); r=np.load('F:/vdactrk_hc40_c1/hc40_dump.npz')
ok = len(z['token'])==3482 and set(z['token'])==set(r['token']) and all(k in z.files for k in ('dk_HT_s0','dk_HT_s1','dk_HT_SHUF','dk_HT_s0_flip','props8','log'))
print('hc40.npz rows',len(z['token']),'keys',sorted(z.files),'ok',ok); sys.exit(0 if ok else 1)" >> $LG/hc40_assemble.log 2>&1 || fail "hc40.npz check failed: $(tail -1 $LG/hc40_assemble.log | cut -c1-300)" ASSEMBLE
    date -u +%FT%TZ > $M/HC40_ASSEMBLE.DONE; say "ASSEMBLE DONE: $(tail -1 $LG/hc40_assemble.log | cut -c1-120)"
  fi
fi
# ---- 4. IoU per head on HC40 (C-SHUF input)
if [ ! -f $M/HC40_IOU.DONE ]; then
  say "IOU"
  export VDT_PK="$PKG"
  run $PYD $H/hc40_iou.py --dump-dir $RUN/dump_hc40 --out $RUN/hc40_iou.json > $LG/hc40_iou.log 2>&1 || fail "iou failed: $(tail -1 $LG/hc40_iou.log | cut -c1-300)" IOU
  [ "$DRY" = 0 ] && { date -u +%FT%TZ > $M/HC40_IOU.DONE; say "IOU DONE: $(tail -1 $LG/hc40_iou.log | cut -c1-300)"; }
fi
# ---- 5. calibration (vdt_read.py calibrate, HC40 only; navtest is never read for m*)
if [ ! -f $M/HC40_CAL.DONE ]; then
  say "CALIBRATE"
  [ "$DRY" = 0 ] && $PYD -c "
import json
j=json.load(open('$RUN/plan/job_navtest.json'))
open('$RUN/plan/navtest_logs.txt','w').write('\n'.join(e['log'] for e in j['logs'])+'\n')"
  run $PYD "$VD/vdt_read.py" calibrate --pk "$PKG" --dump $RUN/hc40.npz --lab-glob "F:/vdactrk_trk_hc40/lab/*.lab.npz" --out $RUN/hc40_cal.json \
      --hc40-list $RUN/inputs/HC40.txt --iou-json $RUN/hc40_iou.json --navtest-logs $RUN/plan/navtest_logs.txt > $LG/hc40_cal.log 2>&1 \
    || fail "calibrate failed: $(tail -2 $LG/hc40_cal.log | tr '\n' ' ' | cut -c1-300)" CAL
  if [ "$DRY" = 0 ]; then
    grep -aq ZZVDT_CAL_DONE $LG/hc40_cal.log || fail "calibrate printed no ZZVDT_CAL_DONE" CAL
    date -u +%FT%TZ > $M/HC40_CAL.DONE; say "CAL DONE: $(grep -a 'm\*' $LG/hc40_cal.log | tr '\n' ';' | cut -c1-400) $(grep -a '^controls' $LG/hc40_cal.log)"
  fi
fi
# ---- DRY=2: the glue test on synthetic noise fields, all under hc40hook/dry (no head, no GPU, nothing under F:/vdactrk_run)
if [ "$DRY" = 2 ]; then
  export VDT_DUMP="$VD/vdt_dump.py" TANITAD_REFE_PKG="$PKG" VDT_PK="$PKG" CUDA_VISIBLE_DEVICES=-1
  D=$H/dry
  $PYD -c "import json; open('$D/navtest_logs.txt','w').write(chr(10).join(e['log'] for e in json.load(open('F:/vdactrk_run/plan/job_navtest.json'))['logs'])+chr(10))"
  rm -rf $D/dump_hc40 && $PYD $H/dry_synth_dump.py $D/dump_hc40 > $D/glue.log 2>&1 \
  && $PYD "$VD/vdt_dump.py" --assemble $D/dump_hc40 --trk-glob "F:/vdactrk_trk_hc40/trk/*/trk_*of*_part*.npz" --assemble-out $D/hc40.npz --hc40 >> $D/glue.log 2>&1 \
  && $PYD $H/hc40_iou.py --dump-dir $D/dump_hc40 --out $D/iou.json >> $D/glue.log 2>&1 \
  && $PYD "$VD/vdt_read.py" calibrate --pk "$PKG" --dump $D/hc40.npz --lab-glob "F:/vdactrk_trk_hc40/lab/*.lab.npz" --out $D/cal.json --hc40-list $RUN/inputs/HC40.txt --iou-json $D/iou.json --navtest-logs $D/navtest_logs.txt >> $D/glue.log 2>&1
  rc=$?; say "DRY=2 synthetic glue rc $rc; log $D/glue.log: $(tail -4 $D/glue.log | tr '\n' ' ' | cut -c1-300)"
fi
if [ "$DRY" = 0 ]; then date -u +%FT%TZ > $M/HC40_ALL.DONE; fi
say "HC40 hook finished"
