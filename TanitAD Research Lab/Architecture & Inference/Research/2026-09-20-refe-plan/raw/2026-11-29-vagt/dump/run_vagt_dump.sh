#!/bin/bash
# VAGT-TRK B2 runner: waits for the training chain, then dumps the three trained heads (s0, s1, shuf) on HC40 and then navtest, one C1 pass per token (vagt_dump.py).
# Resumable by markers in $RUN/markers (F:/vagt_run); log $RUN/DUMP.log (UTC).  NOT launched by its author: the MM launches it (run_vagt_dump.cmd, WMI detached).
# Markers: DUMP_HC40_JOB.DONE | DUMP_HC40.DONE/.FAILED | DUMP_HC40_ASM.DONE/.FAILED | DUMP_NT.DONE/.FAILED | DUMP_NT_ASM.DONE/.FAILED | DUMP_NT_DET.DONE/.FAILED | DUMP_ALL.DONE
# Exit codes: 0 done, 3 CHAIN.FAILED seen, 4 CTRL-PLAN (dump != the banked C1 outputs) not bit-identical, 5 a precondition failed, 1 any other step failure.
# DRY=1: prints every state-changing command, runs only `vagt_dump.py --help` and the bash parse; writes ONLY under vagt/dump/dry/ (RUN = dump/dry/run).
H=E:/Projects/TanitAD-artifacts/vagt/dump
DRY=${DRY:-0}
if [ "$DRY" = 1 ]; then export VAGT_RUN=$H/dry/run; fi
source E:/Projects/TanitAD-artifacts/vagt/chain/vagt_env.sh      # RUN PKG TIP PYD C1 C1SHA memgate vagt_env ... (DRY there = ours); mkdir only inside $RUN
C1SHA=f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4     # = chain/argv_tool.py SHA["ckpt"]; vagt_env.sh does not define it
set -u
M=$RUN/markers; LG=$RUN/logs
VAGT_DUMP=$H/vagt_dump.py
HC40_LIST=$ART/vagt/card/HC40_VAGT_TOKENS.txt
HC40_LIST_SHA=c952d509cd2d1644c85dcbc8ceebb46bacd8eeb588cd2ee749c85229a0b97d50     # card section 16
NT_REF_PROPS=E:/Projects/TanitAD/data/refe_navtest/seams/stage2_p5c_c1.proposals.npz   # the banked C1 navtest seam: CTRL-PLAN reference AND the expected navtest token set
VDAC_PLAN=F:/vdactrk_run/plan                                       # READ ONLY: the VDAC-TRK navtest job (commands + job json)
PLAN=$RUN/plan; DD=$RUN/dumps
say() { echo "[$(date -u +%FT%TZ)] DUMP $*" >> "$RUN/DUMP.log"; echo "[$(date -u +%FT%TZ)] DUMP $*"; }
run() { if [ "$DRY" = 1 ]; then echo "DRY WOULD RUN: $*"; else "$@"; fi; }
fail() { echo "$1 $(date -u +%FT%TZ)" > $M/DUMP_$2.FAILED; say "FAILED $2: $1"; exit "${3:-1}"; }
say "start pid $$ DRY=$DRY RUN=$RUN"
if [ "$DRY" = 1 ]; then
  mkdir -p $H/dry $M $LG
  say "WOULD wait for $M/CHAIN.DONE (refuse with exit 3 on $M/CHAIN.FAILED); require train_{s0,s1,shuf}/{vagt_head.pt,done.json}, ZG_<arm>.DONE"
  CUDA_VISIBLE_DEVICES=-1 C:/Users/Admin/venvs/tanitad/Scripts/python.exe $VAGT_DUMP --help > $H/dry/help.txt 2>&1 && say "vagt_dump.py --help ok" || say "vagt_dump.py --help FAILED"
  for s in dump assemble expect; do CUDA_VISIBLE_DEVICES=-1 C:/Users/Admin/venvs/tanitad/Scripts/python.exe $VAGT_DUMP $s --help > /dev/null 2>&1 && say "sub-command $s ok" || say "sub-command $s FAILED"; done
fi
# ---- single instance
if [ "$DRY" != 1 ]; then
  ( set -o noclobber; echo $$ > "$RUN/dump.running" ) 2> /dev/null || { echo "another dump runner is running or died without cleanup ($RUN/dump.running = $(cat $RUN/dump.running 2>/dev/null)); verify the process, then delete it"; exit 1; }
  trap 'rm -f "$RUN/dump.running"' EXIT
fi
# ---- 0. wait for the training chain; refuse on CHAIN.FAILED
if [ "$DRY" != 1 ]; then
  [ -f $M/DUMP_ALL.DONE ] && { say "DUMP_ALL.DONE present: nothing to do"; exit 0; }
  until [ -f $M/CHAIN.DONE ]; do
    [ -f $M/CHAIN.FAILED ] && { say "CHAIN.FAILED present: $(cat $M/CHAIN.FAILED); refusing"; exit 3; }
    sleep 120
  done
  [ -f $M/CHAIN.FAILED ] && { say "CHAIN.FAILED present alongside CHAIN.DONE; refusing"; exit 3; }
  for a in $ARMS; do
    [ -f $RUN/train_$a/vagt_head.pt ] && [ -f $RUN/train_$a/done.json ] && [ -f $M/ZG_$a.DONE ] || fail "train_$a incomplete (vagt_head.pt, done.json, ZG_$a.DONE)" PRE 5
  done
  for f in DUMP_CTRLCTX DUMP_HC40 DUMP_HC40_ASM DUMP_NT DUMP_NT_ASM DUMP_NT_DET; do
    [ -f $M/$f.FAILED ] && { say "$f.FAILED present from an earlier run: inspect, delete it, relaunch"; exit 1; }
  done
  say "CHAIN.DONE seen; heads present"
fi
# ---- the expectation of each arm: the registered argv (head config, seed, label_derange, trunk sha, update count) + done.json (file sha256, trunk unchanged, not synthetic)
EXP=$RUN/expect; mkdir -p $EXP $DD $PLAN
HEADS=""; EXPS=""
for a in $ARMS; do
  if [ "$DRY" = 1 ]; then run $PYD $VAGT_DUMP expect --arm $a --train-dir $RUN/train_$a --out $EXP/expect_$a.json
  else vagt_env; CUDA_VISIBLE_DEVICES=-1 $PYD $VAGT_DUMP expect --arm $a --train-dir $RUN/train_$a --out $EXP/expect_$a.json >> $LG/expect.log 2>&1 || fail "expect $a: $(tail -1 $LG/expect.log | cut -c1-300)" PRE 5; fi
  HEADS="$HEADS --head $a=$RUN/train_$a/vagt_head.pt"; EXPS="$EXPS --expect $a=$EXP/expect_$a.json"
done
# ---- 0b. CTRL-CTX (pre-registered tolerances in vagt_dump.py's docstring): on the 8 fixed TRAINING-pool tokens the trainer's ctx path vs the dump's tap, through every head.  FIRST step; FAIL = no dump (rc 5).
#      Inputs the MM supplies: $RUN/inputs/CTRLCTX_JOB.json = a job (route per $RUN/inputs/CTRLCTX_SET, default hc40 = metadata route) holding exactly the tokens in $RUN/ctrlctx_tokens.txt (made below).
CCT=$RUN/ctrlctx_tokens.txt; CCR=$RUN/ctrlctx.json
if [ ! -f $M/DUMP_CTRLCTX.DONE ]; then
  CCSET=hc40; [ -f $RUN/inputs/CTRLCTX_SET ] && CCSET=$(cat $RUN/inputs/CTRLCTX_SET)
  if [ "$DRY" != 1 ] && [ ! -s $CCT ]; then
    # hc40 (default, 2026-11-30): the 8 smallest sha256 over the card's HC40 token list (sha-checked inside); pool: the original POOL50 rule
    if [ "$CCSET" = hc40 ]; then CCARGS="--set hc40 --hc40-list $HC40_LIST --hc40-sha256 $HC40_LIST_SHA"; else CCARGS="--set pool --pool-logs $RUN/inputs/POOL50_logs.txt --pool-sha256 $POOL_SHA"; fi
    vagt_env; CUDA_VISIBLE_DEVICES=-1 $PYD $VAGT_DUMP ctrlctx-tokens $CCARGS --out $CCT >> $LG/ctrlctx.log 2>&1 || fail "ctrlctx-tokens: $(tail -1 $LG/ctrlctx.log | cut -c1-300)" CTRLCTX 5
  fi
  [ "$DRY" = 1 ] || [ -f $RUN/inputs/CTRLCTX_JOB.json ] || fail "$RUN/inputs/CTRLCTX_JOB.json missing: build a job for the tokens in $CCT (MM) and relaunch" CTRLCTX 5
  memgate vagt_ctrlctx
  say "CTRL-CTX start (set $CCSET)"
  vagt_env; unset CUDA_VISIBLE_DEVICES
  run $PYD $VAGT_DUMP ctrlctx --set $CCSET --ctx-job $RUN/inputs/CTRLCTX_JOB.json --tokens $CCT $HEADS $EXPS --ckpt $C1 --c1-sha256 $C1SHA --backbone vitl16 --frames F:/vdactrk_frames       --frame-index $FIDX --frame-index-sha256 eddf32845a6136abb7628e3d65ca6fb673933f13be11c797074ddf9c9b73d674 --calib F:/vdactrk_meta/calib_table_564.json --out $CCR >> $LG/ctrlctx.log 2>&1
  rc=$?
  if [ "$DRY" != 1 ]; then
    [ $rc -eq 0 ] || fail "CTRL-CTX rc $rc (5 = FAIL or a precondition): $(tail -2 $LG/ctrlctx.log | tr '
' ' ' | cut -c1-300)" CTRLCTX 5
    date -u +%FT%TZ > $M/DUMP_CTRLCTX.DONE; say "CTRL-CTX PASS: $(grep -a ZZCTRLCTX $LG/ctrlctx.log | tail -1 | cut -c1-300)"
  fi
fi
# ---- 1. HC40: the metadata-route job (VDAC-TRK's hc40_job.py: tokens = the B6 C1 forward, 3,482 / 40 logs), then the dump of the three heads, then the assemble against the CARD token list
if [ ! -f $M/DUMP_HC40_JOB.DONE ]; then
  say "HC40 job build into $PLAN"
  run $PYD $ART/vdactrk/hc40hook/hc40_job.py --out-dir $PLAN >> "$LG/hc40_job.log" 2>&1 || fail "hc40_job failed: $(tail -1 $LG/hc40_job.log | cut -c1-300)" HC40_JOB
  [ "$DRY" = 1 ] || date -u +%FT%TZ > $M/DUMP_HC40_JOB.DONE
fi
if [ ! -f $M/DUMP_HC40.DONE ]; then
  memgate vagt_hc40
  say "HC40 DUMP start"
  vagt_env; unset CUDA_VISIBLE_DEVICES
  run $PYD $VAGT_DUMP dump --set hc40 --job $PLAN/job_hc40.json --c1-sha256 $C1SHA $HEADS $EXPS --out-dir $RUN/dump_hc40 --require-bit-identical --ctrlctx-report $CCR --jobname vagt-hc40-dump >> $LG/dump_hc40.log 2>&1
  rc=$?
  if [ "$DRY" != 1 ]; then
    [ $rc -eq 0 ] || fail "HC40 DUMP rc $rc (2 refused, 4 CTRL-PLAN not bit-identical): $(tail -2 $LG/dump_hc40.log | tr '\n' ' ' | cut -c1-300)" HC40 $rc
    n=$(ls $RUN/dump_hc40/*.npz 2>/dev/null | wc -l)
    [ "$n" = 40 ] || fail "HC40 dump has $n per-log npz, expected 40" HC40
    date -u +%FT%TZ > $M/DUMP_HC40.DONE; say "HC40 DUMP DONE (40 logs)"
  fi
fi
if [ ! -f $M/DUMP_HC40_ASM.DONE ]; then
  vagt_env
  run $PYD $VAGT_DUMP assemble --dump-dir $RUN/dump_hc40 --set hc40 --out-dir $DD --expect-tokens $HC40_LIST --expect-tokens-sha256 $HC40_LIST_SHA > $LG/asm_hc40.log 2>&1 || fail "HC40 assemble: $(tail -1 $LG/asm_hc40.log | cut -c1-300)" HC40_ASM
  [ "$DRY" = 1 ] || { date -u +%FT%TZ > $M/DUMP_HC40_ASM.DONE; say "HC40 ASSEMBLE DONE: $(tail -1 $LG/asm_hc40.log | cut -c1-200)"; }
fi
# ---- 2. navtest (nuPlan-DB route; the environment is the VDAC-TRK chain's, run_vdt_chain.sh:71-75)
NTJOB=$VDAC_PLAN/job_navtest.json
if [ "$DRY" != 1 ]; then [ -f $NTJOB ] || fail "$NTJOB missing (VDAC-TRK's navtest job, read only)" PRE 5; fi
DZ=C:/Users/Admin/dz/DriveZero/DriveRL
export DZ_ROOT=$DZ NUPLAN_DATA_ROOT=E:/Projects/TanitAD/data/nuplan NUPLAN_MAPS_ROOT=E:/Projects/TanitAD/data/nuplan-maps/nuplan-maps-v1.0 DRIVERL_EVAL_ROOT=$DZ DRIVERL_EVAL_NUPLAN_ROOT=$DZ/nuplan-devkit \
       DRIVERL_EVAL_CONFIG_PATH=$DZ/release/configs/driverl_teacher.yaml DRIVERL_EVAL_CHECKPOINT_PATH=$DZ/release/checkpoints/checkpoint_2400.pt \
       "PYTHONPATH=$DZ/nuplan-devkit;$DZ/src" REFE_SIM_HZ=10 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TANITAD_NAVSIM_ROOT=F:/Archive/devbox-C/navsim
if [ ! -f $M/DUMP_NT.DONE ]; then
  memgate vagt_nt
  say "NAVTEST DUMP start"
  vagt_env; unset CUDA_VISIBLE_DEVICES
  run $PYD $VAGT_DUMP dump --set navtest --job $NTJOB --ckpt $C1 --c1-sha256 $C1SHA $HEADS $EXPS --out-dir $RUN/dump_nt --require-bit-identical --ctrlctx-report $CCR --jobname vagt-nt-dump >> $LG/dump_nt.log 2>&1
  rc=$?
  if [ "$DRY" != 1 ]; then
    [ $rc -eq 0 ] || fail "NAVTEST DUMP rc $rc (2 refused, 3 C1 sha, 4 CTRL-PLAN not bit-identical): $(tail -2 $LG/dump_nt.log | tr '\n' ' ' | cut -c1-300)" NT $rc
    date -u +%FT%TZ > $M/DUMP_NT.DONE; say "NAVTEST DUMP DONE"
  fi
fi
if [ ! -f $M/DUMP_NT_ASM.DONE ]; then
  vagt_env
  run $PYD $VAGT_DUMP assemble --dump-dir $RUN/dump_nt --set navtest --out-dir $DD --expect-tokens $NT_REF_PROPS > $LG/asm_nt.log 2>&1 || fail "navtest assemble: $(tail -1 $LG/asm_nt.log | cut -c1-300)" NT_ASM
  [ "$DRY" = 1 ] || { date -u +%FT%TZ > $M/DUMP_NT_ASM.DONE; say "NAVTEST ASSEMBLE DONE: $(tail -1 $LG/asm_nt.log | cut -c1-200)"; }
fi
# ---- 3. CTRL-DET (card section 5): a second dump pass of the first 100 sorted navtest tokens -> $DD/navtest_det__<head>.npz; vagt_check_run.py `controls` compares it with the full dump
if [ ! -f $M/DUMP_NT_DET.DONE ]; then
  memgate vagt_det
  say "CTRL-DET pass (first 100 sorted navtest tokens)"
  vagt_env; unset CUDA_VISIBLE_DEVICES
  run $PYD $VAGT_DUMP dump --set navtest --job $NTJOB --ckpt $C1 --c1-sha256 $C1SHA $HEADS $EXPS --out-dir $RUN/dump_nt_det --first-sorted 100 --require-bit-identical --ctrlctx-report $CCR --jobname vagt-det-dump >> $LG/dump_det.log 2>&1
  rc=$?
  if [ "$DRY" != 1 ]; then
    [ $rc -eq 0 ] || fail "CTRL-DET DUMP rc $rc: $(tail -2 $LG/dump_det.log | tr '\n' ' ' | cut -c1-300)" NT_DET $rc
    vagt_env
    $PYD $VAGT_DUMP assemble --dump-dir $RUN/dump_nt_det --set navtest_det --out-dir $DD > $LG/asm_det.log 2>&1 || fail "det assemble: $(tail -1 $LG/asm_det.log | cut -c1-300)" NT_DET
    date -u +%FT%TZ > $M/DUMP_NT_DET.DONE; say "CTRL-DET DONE"
  fi
fi
[ "$DRY" = 1 ] || { date -u +%FT%TZ > $M/DUMP_ALL.DONE; }
say "VAGT dump runner finished (dumps: $DD/{hc40,navtest,navtest_det}__{s0,s1,shuf}.npz)"
