#!/bin/bash
# VAGT-FORECAST B-F4 runner: after the VAGT dump (HA-s0 parent files) and the three forecast heads (f0, f1, frep) exist, dumps them on HC40 then navtest (one C1 pass per token serves every head of a set),
# builds the fallback-merged files, VA-TRK3, and the CTRL-DET re-run.  NOT launched by its author: the MM launches it (WMI detached, like run_vagt_dump.cmd).
# Resumable by markers in $FRUN/markers (default F:/vagt_forecast_run, a NEW dir: nothing here writes under F:/vagt_run); log $FRUN/FDUMP.log (UTC).
# Markers: FDUMP_PARTNER.DONE | FDUMP_HC40.DONE | FDUMP_HC40_ASM.DONE | FDUMP_TRK3.DONE | FDUMP_NT.DONE | FDUMP_NT_ASM.DONE | FDUMP_NT_DET.DONE | FDUMP_ALL.DONE   (+ <step>.FAILED)
# Exit codes: 0 done, 3 a precondition marker missing/FAILED, 4 CTRL-PLAN not bit-identical, 5 a precondition / population count / control failed, 1 any other step failure.
# DRY=1: prints every state-changing command, runs only --help / bash parse / the partner-map recomputation; writes ONLY under vagt/forecast/build/dump/dry/.
#
# INPUTS the MM / the other build agents must supply (named blockers if absent):
#   $FTRAIN/train_{f0,f1,frep}/{vagt_head.pt,done.json} + $FMARK/ZG_{f0,f1,frep}.DONE   (the forecast_train.py outputs; layout ASSUMED = the parent's: <arm>/vagt_head.pt, done.json)
#   $FARGV/{f0,f1,frep}.json                                                            (the registered argv of each arm: {"argv": [...]} incl. --vagt-hist-frames/-mode/-ego)
#   $RUN/ctrlctx.json (a PASSING parent CTRL-CTX report), $DD/{hc40,navtest}__s0.npz (the assembled parent HA-s0 dumps), $RUN/train_s0 + $RUN/expect/expect_s0.json (HA-s0's expectation)
#   $FRUN/inputs/TAU0.txt = HA-s0's tau*_0 (from the VAGT CALIB.json; needed ONLY for the VA-TRK3 step; the step refuses without it)
H=E:/Projects/TanitAD-artifacts/vagt/forecast/build/dump
DRY=${DRY:-0}
if [ "$DRY" = 1 ]; then export VAGT_RUN=$H/dry/run; fi
source E:/Projects/TanitAD-artifacts/vagt/chain/vagt_env.sh      # RUN PKG TIP PYD C1 C1SHA-less FIDX memgate vagt_env ART ...; DRY: RUN = $H/dry/run
C1SHA=f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4
set -u
if [ "$DRY" = 1 ]; then FRUN=$H/dry/frun; else FRUN=${FRUN:-F:/vagt_forecast_run}; fi
FMARK=$FRUN/markers; FLG=$FRUN/logs; FTRAIN=${FTRAIN:-$FRUN/train}; FARGV=${FARGV:-$ART/vagt/forecast/chain/argv}
FDD=$FRUN/dumps; mkdir -p $FMARK $FLG $FDD $FRUN/inputs $FRUN/expect
PYT=C:/Users/Admin/venvs/tanitad/Scripts/python.exe                  # CPU-only steps (partner map, assemble is torch-free but needs the parent's loaders -> PYD below)
CGATE=$ART/mm/commitlog/cgate.py
CG="$PYT $CGATE 6000 3600 --"                                       # the commit floor (memory: devbox-commit-limit-oom); the dump also gates per log (vdt_dump.memgate)
FD=$H/forecast_dump.py; TRK3=$H/trk3.py
DD=$RUN/dumps                                                       # the PARENT's assembled dumps (read only)
HC40_LIST=$ART/vagt/card/HC40_VAGT_TOKENS.txt; HC40_LIST_SHA=c952d509cd2d1644c85dcbc8ceebb46bacd8eeb588cd2ee749c85229a0b97d50
READY=$ART/vagt/forecast/build/HC40_F_READY.txt; READY_SHA=90cd479bf28811cb5264ff592d71cf1c5f56758f4c9b48a8ed29b43195d29ddf
PMAP=$H/SHIST_PARTNER_MAP.tsv; PMAP_SHA=17ab6b0984e710becd3e81fa1a1b04c4b955178a0746786c88de9103f390600f
NT_REF_PROPS=E:/Projects/TanitAD/data/refe_navtest/seams/stage2_p5c_c1.proposals.npz
NTJOB=F:/vdactrk_run/plan/job_navtest.json
PLAN=$RUN/plan
EXPECT_HC40_FALLBACK=1235; EXPECT_NT_FALLBACK=12                    # erratum 1 (3,482 - 2,247) and NTPREV10_RESULT.md
say() { echo "[$(date -u +%FT%TZ)] FDUMP $*" >> "$FRUN/FDUMP.log"; echo "[$(date -u +%FT%TZ)] FDUMP $*"; }
run() { if [ "$DRY" = 1 ]; then echo "DRY WOULD RUN: $*"; else "$@"; fi; }
fail() { echo "$1 $(date -u +%FT%TZ)" > $FMARK/$2.FAILED; say "FAILED $2: $1"; exit "${3:-1}"; }
say "start pid $$ DRY=$DRY FRUN=$FRUN RUN=$RUN"
# ---- single instance
if [ "$DRY" != 1 ]; then
  ( set -o noclobber; echo $$ > "$FRUN/fdump.running" ) 2> /dev/null || { echo "another forecast dump runner is running or died ($FRUN/fdump.running = $(cat $FRUN/fdump.running 2>/dev/null)); verify the process, then delete it"; exit 1; }
  trap 'rm -f "$FRUN/fdump.running"' EXIT
  [ -f $FMARK/FDUMP_ALL.DONE ] && { say "FDUMP_ALL.DONE present: nothing to do"; exit 0; }
  for f in FDUMP_HC40 FDUMP_HC40_ASM FDUMP_TRK3 FDUMP_NT FDUMP_NT_ASM FDUMP_NT_DET; do [ -f $FMARK/$f.FAILED ] && { say "$f.FAILED present from an earlier run: inspect, delete it, relaunch"; exit 1; }; done
fi
# ---- 0. preconditions (refuse, never wait: a dump started on a half-built input would be INVALID)
if [ "$DRY" != 1 ]; then
  [ -f $RUN/markers/DUMP_ALL.DONE ] || fail "the VAGT dump is not finished ($RUN/markers/DUMP_ALL.DONE)" PRE 3
  [ -f $RUN/ctrlctx.json ] || fail "no parent CTRL-CTX report $RUN/ctrlctx.json" PRE 5
  for s in hc40 navtest; do [ -f $DD/${s}__s0.npz ] || fail "the parent HA-s0 dump $DD/${s}__s0.npz is missing (the fallback source)" PRE 5; done
  for a in f0 f1 frep; do
    [ -f $FTRAIN/train_$a/vagt_head.pt ] && [ -f $FTRAIN/train_$a/done.json ] && [ -f $FMARK/ZG_$a.DONE ] || fail "forecast head $a incomplete ($FTRAIN/train_$a/{vagt_head.pt,done.json}, $FMARK/ZG_$a.DONE)" PRE 3
    [ -f $FARGV/$a.json ] || fail "the registered argv $FARGV/$a.json is missing" PRE 5
  done
  [ -f $RUN/expect/expect_s0.json ] || fail "HA-s0's expectation $RUN/expect/expect_s0.json is missing (the parent runner writes it)" PRE 5
  say "preconditions ok"
else
  say "WOULD require: $RUN/markers/DUMP_ALL.DONE, $RUN/ctrlctx.json, $DD/{hc40,navtest}__s0.npz, $FTRAIN/train_{f0,f1,frep}/{vagt_head.pt,done.json}, $FMARK/ZG_*.DONE, $FARGV/*.json"
  for s in dump partner-map assemble finalize det-compare expect; do CUDA_VISIBLE_DEVICES=-1 $PYT $FD $s --help > /dev/null 2>&1 && say "sub-command $s ok" || say "sub-command $s FAILED"; done
fi
# ---- 1. the partner map (a pure function of HC40_F_READY.txt and seed 20261201; the committed file's sha256 is pinned here)
if [ ! -f $FMARK/FDUMP_PARTNER.DONE ]; then
  CUDA_VISIBLE_DEVICES=-1 $PYT $FD partner-map --out $FRUN/partner_recomputed.tsv > $FLG/partner.log 2>&1 || fail "partner-map: $(tail -1 $FLG/partner.log | cut -c1-300)" PARTNER 5
  [ "$(sha256sum < $FRUN/partner_recomputed.tsv | cut -d' ' -f1)" = "$PMAP_SHA" ] && [ "$(sha256sum < $PMAP | cut -d' ' -f1)" = "$PMAP_SHA" ] || fail "the partner map sha256 is not $PMAP_SHA (committed file or recomputation)" PARTNER 5
  [ "$DRY" = 1 ] || date -u +%FT%TZ > $FMARK/FDUMP_PARTNER.DONE
  say "partner map ok (2,247 pairs, no fixed point, sha256 $PMAP_SHA)"
fi
# ---- the expectation of each arm (registered argv + done.json); HA-s0's comes from the parent runner
for a in f0 f1; do run $PYT $FD expect --argv-json $FARGV/$a.json --train-dir $FTRAIN/train_$a --hist-mode true --out $FRUN/expect/expect_$a.json >> $FLG/expect.log 2>&1 || fail "expect $a: $(tail -1 $FLG/expect.log | cut -c1-300)" PRE 5; done
run $PYT $FD expect --argv-json $FARGV/frep.json --train-dir $FTRAIN/train_frep --hist-mode repeat --out $FRUN/expect/expect_frep.json >> $FLG/expect.log 2>&1 || fail "expect frep: $(tail -1 $FLG/expect.log | cut -c1-300)" PRE 5
EXP=$FRUN/expect
HA0=$RUN/train_s0/vagt_head.pt; HA0EXP=$RUN/expect/expect_s0.json
# one C1 pass per token serves ALL of these virtual heads: f0/f1 (true), frep (repeat), f0s = f0's head on the shuffled history (HC40 only), ha0/ha1/ha2 = HA-s0 on one slot each (the three single-frame dumps VA-TRK3 reads; HC40 only)
HEADS_NT="--head f0=$FTRAIN/train_f0/vagt_head.pt@true --head f1=$FTRAIN/train_f1/vagt_head.pt@true --head frep=$FTRAIN/train_frep/vagt_head.pt@repeat"
EXPS_NT="--expect f0=$EXP/expect_f0.json --expect f1=$EXP/expect_f1.json --expect frep=$EXP/expect_frep.json"
HEADS_HC="$HEADS_NT --head f0s=$FTRAIN/train_f0/vagt_head.pt@shist --head ha0=$HA0@slot0 --head ha1=$HA0@slot1 --head ha2=$HA0@slot2"
EXPS_HC="$EXPS_NT --expect f0s=$EXP/expect_f0.json --expect ha0=$HA0EXP --expect ha1=$HA0EXP --expect ha2=$HA0EXP"
# ---- 2. HC40 dump (metadata route; job = the parent's $PLAN/job_hc40.json), then the assemble against the CARD token list with the parent's HA-s0 rows as the fallback
if [ ! -f $FMARK/FDUMP_HC40.DONE ]; then
  [ "$DRY" = 1 ] || [ -f $PLAN/job_hc40.json ] || fail "$PLAN/job_hc40.json missing (the parent runner builds it)" PRE 5
  memgate fdump_hc40; say "HC40 DUMP start"
  vagt_env; unset CUDA_VISIBLE_DEVICES
  run $CG $PYD $FD dump --set hc40 --job $PLAN/job_hc40.json --c1-sha256 $C1SHA $HEADS_HC $EXPS_HC --out-dir $FRUN/dump_hc40 --require-bit-identical --ctrlctx-report $RUN/ctrlctx.json \
      --ready-list $READY --ready-sha256 $READY_SHA --partner-map $PMAP --partner-map-sha256 $PMAP_SHA --frames F:/vdactrk_frames --frame-index $FIDX \
      --frame-index-sha256 eddf32845a6136abb7628e3d65ca6fb673933f13be11c797074ddf9c9b73d674 --jobname forecast-hc40-dump >> $FLG/dump_hc40.log 2>&1
  rc=$?
  if [ "$DRY" != 1 ]; then
    [ $rc -eq 0 ] || fail "HC40 DUMP rc $rc (2 refused, 4 CTRL-PLAN): $(tail -2 $FLG/dump_hc40.log | tr '\n' ' ' | cut -c1-300)" HC40 $rc
    date -u +%FT%TZ > $FMARK/FDUMP_HC40.DONE; say "HC40 DUMP DONE: $(grep -a '^partition' $FLG/dump_hc40.log | tail -1)"
  fi
fi
if [ ! -f $FMARK/FDUMP_HC40_ASM.DONE ]; then
  vagt_env
  run $PYD $FD assemble --dump-dir $FRUN/dump_hc40 --set hc40 --out-dir $FDD --parent-dump $DD/hc40__s0.npz --expect-tokens $HC40_LIST --expect-tokens-sha256 $HC40_LIST_SHA > $FLG/asm_hc40.log 2>&1 || fail "HC40 assemble: $(tail -1 $FLG/asm_hc40.log | cut -c1-300)" HC40_ASM
  if [ "$DRY" != 1 ]; then
    nfb=$($PYT -c "import json;print(json.load(open('$FDD/hc40__FALLBACK.json'))['n_fallback'])")
    [ "$nfb" = "$EXPECT_HC40_FALLBACK" ] || fail "HC40 fallback count $nfb != $EXPECT_HC40_FALLBACK (erratum 1: 3,482 - 2,247)" HC40_ASM 5
    date -u +%FT%TZ > $FMARK/FDUMP_HC40_ASM.DONE; say "HC40 ASSEMBLE DONE, fallback tokens (parent HA-s0 bits) = $nfb"
  fi
fi
# ---- 3. VA-TRK3 (training-free, CPU, HC40 only): needs HA-s0's tau*_0
if [ ! -f $FMARK/FDUMP_TRK3.DONE ]; then
  [ "$DRY" = 1 ] || [ -s $FRUN/inputs/TAU0.txt ] || fail "$FRUN/inputs/TAU0.txt (HA-s0's tau*_0 from the VAGT CALIB.json) is missing: VA-TRK3 cannot run before the calibration exists" TRK3 5
  TAU0=$( [ -s $FRUN/inputs/TAU0.txt ] && tr -d ' \r\n' < $FRUN/inputs/TAU0.txt || echo 0.5 )
  run $PYT $TRK3 --slot0 $FDD/hc40__ha0.npz --slot1 $FDD/hc40__ha1.npz --slot2 $FDD/hc40__ha2.npz --tau0 $TAU0 --out $FDD/hc40__trk3.npz > $FLG/trk3.log 2>&1 || fail "trk3: $(tail -1 $FLG/trk3.log | cut -c1-300)" TRK3
  [ "$DRY" = 1 ] || { date -u +%FT%TZ > $FMARK/FDUMP_TRK3.DONE; say "TRK3 DONE (tau0 $TAU0): $(tail -1 $FLG/trk3.log | cut -c1-200)"; }
fi
# ---- 4. navtest (nuPlan-DB route; the environment is the parent runner's)
if [ "$DRY" != 1 ]; then [ -f $NTJOB ] || fail "$NTJOB missing (VDAC-TRK's navtest job, read only)" PRE 5; fi
DZ=C:/Users/Admin/dz/DriveZero/DriveRL
export DZ_ROOT=$DZ NUPLAN_DATA_ROOT=E:/Projects/TanitAD/data/nuplan NUPLAN_MAPS_ROOT=E:/Projects/TanitAD/data/nuplan-maps/nuplan-maps-v1.0 DRIVERL_EVAL_ROOT=$DZ DRIVERL_EVAL_NUPLAN_ROOT=$DZ/nuplan-devkit \
       DRIVERL_EVAL_CONFIG_PATH=$DZ/release/configs/driverl_teacher.yaml DRIVERL_EVAL_CHECKPOINT_PATH=$DZ/release/checkpoints/checkpoint_2400.pt \
       "PYTHONPATH=$DZ/nuplan-devkit;$DZ/src" REFE_SIM_HZ=10 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TANITAD_NAVSIM_ROOT=F:/Archive/devbox-C/navsim
if [ ! -f $FMARK/FDUMP_NT.DONE ]; then
  memgate fdump_nt; say "NAVTEST DUMP start"
  vagt_env; unset CUDA_VISIBLE_DEVICES
  run $CG $PYD $FD dump --set navtest --job $NTJOB --ckpt $C1 --c1-sha256 $C1SHA $HEADS_NT $EXPS_NT --out-dir $FRUN/dump_nt --require-bit-identical --ctrlctx-report $RUN/ctrlctx.json --jobname forecast-nt-dump >> $FLG/dump_nt.log 2>&1
  rc=$?
  if [ "$DRY" != 1 ]; then
    [ $rc -eq 0 ] || fail "NAVTEST DUMP rc $rc (2 refused, 3 C1 sha, 4 CTRL-PLAN): $(tail -2 $FLG/dump_nt.log | tr '\n' ' ' | cut -c1-300)" NT $rc
    date -u +%FT%TZ > $FMARK/FDUMP_NT.DONE; say "NAVTEST DUMP DONE: $(grep -a '^partition' $FLG/dump_nt.log | tail -1)"
  fi
fi
if [ ! -f $FMARK/FDUMP_NT_ASM.DONE ]; then
  vagt_env
  run $PYD $FD assemble --dump-dir $FRUN/dump_nt --set navtest --out-dir $FDD --parent-dump $DD/navtest__s0.npz --expect-tokens $NT_REF_PROPS > $FLG/asm_nt.log 2>&1 || fail "navtest assemble: $(tail -1 $FLG/asm_nt.log | cut -c1-300)" NT_ASM
  if [ "$DRY" != 1 ]; then
    nfb=$($PYT -c "import json;print(json.load(open('$FDD/navtest__FALLBACK.json'))['n_fallback'])")
    [ "$nfb" = "$EXPECT_NT_FALLBACK" ] || fail "navtest fallback count $nfb != $EXPECT_NT_FALLBACK (NTPREV10_RESULT.md)" NT_ASM 5
    date -u +%FT%TZ > $FMARK/FDUMP_NT_ASM.DONE; say "NAVTEST ASSEMBLE DONE, fallback tokens = $nfb"
  fi
fi
# ---- 5. CTRL-DET on all three slots: the first 100 sorted READY navtest tokens re-dumped; every head field and the per-slot ctx digest must agree <= 1e-5 (det-compare)
if [ ! -f $FMARK/FDUMP_NT_DET.DONE ]; then
  memgate fdump_det; say "CTRL-DET pass (first 100 sorted ready navtest tokens)"
  vagt_env; unset CUDA_VISIBLE_DEVICES
  run $CG $PYD $FD dump --set navtest --job $NTJOB --ckpt $C1 --c1-sha256 $C1SHA $HEADS_NT $EXPS_NT --out-dir $FRUN/dump_nt_det --first-sorted 100 --require-bit-identical --ctrlctx-report $RUN/ctrlctx.json --jobname forecast-det-dump >> $FLG/dump_det.log 2>&1
  rc=$?
  if [ "$DRY" != 1 ]; then
    [ $rc -eq 0 ] || fail "CTRL-DET DUMP rc $rc: $(tail -2 $FLG/dump_det.log | tr '\n' ' ' | cut -c1-300)" NT_DET $rc
    vagt_env
    $PYD $FD assemble --dump-dir $FRUN/dump_nt_det --set navtest_det --out-dir $FDD --parent-dump $DD/navtest__s0.npz > $FLG/asm_det.log 2>&1 || fail "det assemble: $(tail -1 $FLG/asm_det.log | cut -c1-300)" NT_DET
    for h in f0 f1 frep; do
      $PYT $FD det-compare --a $FDD/navtest__$h.npz --b $FDD/navtest_det__$h.npz > $FLG/det_$h.log 2>&1 || fail "CTRL-DET $h: $(tail -1 $FLG/det_$h.log | cut -c1-300)" NT_DET 5
    done
    date -u +%FT%TZ > $FMARK/FDUMP_NT_DET.DONE; say "CTRL-DET PASS (f0, f1, frep, <= 1e-5)"
  fi
fi
[ "$DRY" = 1 ] || date -u +%FT%TZ > $FMARK/FDUMP_ALL.DONE
say "forecast dump runner finished.  Outputs in $FDD: {hc40,navtest}__{f0,f1,frep}.npz (+ hc40__f0s.npz = VA-F-SHIST, hc40__ha{0,1,2}.npz single-frame slots, hc40__trk3.npz = VA-TRK3, navtest_det__*.npz = CTRL-DET), {hc40,navtest}__FALLBACK.json"
say "NEXT (after calibration, MM): forecast_dump.py finalize --in <set>__<head>.npz --tau-fallback <tau*_0> --tau-head <tau*_F of that head> --out <...>  so the fallback rows act at tau*_0 under the reader's single tau"
