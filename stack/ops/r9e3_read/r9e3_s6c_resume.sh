#!/usr/bin/env bash
# r9e3_s6c_resume.sh -- DEV-BOX side of the refcv9 E3 final read: everything r9e3_roll.sh cannot do on Thor.  NEW (E3-READ, 2026-11-29); pairs with r9e3_roll.sh, which STOPS (exit 5,
# marker ZZR9E3ROLL-AWAIT-OFFTHORZZ, file $OUT/AWAIT_OFFTHOR) while these are missing.   CPU only; no GPU.
#
#   per seed S in {0, 1}:
#     S6c-HOLD of refcv9 and of refcv8:  s6c_hold3.py --subset hold   -> $RD/s6c/S6C_R9_s<S>.json (the judge's s6c_r9 shape), $RD/s6c/score_{R9,R8}_s<S>/ (+ compliance_vecs_hold.npz)
#     paired compliance (refcv9 - refcv8): r9e3_compliance.py          -> $RD/compliance_s<S>.json
#     W1 / W2:                             r9_e3_w12.py                -> $RD/w12_s<S>.json   (the baseline = refcv8 + H2cn, DEV-BOX ONLY: see R9E3_W12_B_DUMP_ROOT / R9E3_W12_B_PLAN_DIR)
#   K-BASE:                                r9e3_kbase.py               -> $RD/kbase.json      (R9E3_KBASE_REDERIVED optional: absent => K-BASE OPEN, INPUTS refuses unless R9E3_ALLOW_OPEN_KBASE=1)
#   then r9e3_inputs.py -> INPUTS.json, and the judge r9_e3_verdict.py -> E3_VERDICT.json / .md.
#   W1 / W2 CLOCK (H-R9-W12-CLOCK-1, DECISION_W12_GT_CLOCK_2026-11-30.md): refcv9's S6 dump is on the CORRECTED pose clock, the registered baseline (refcv8 EMA-48,852 + H2cn) on the UNSHIFTED one, so
#   E3's pairing is corrected-vs-unshifted by construction and the w12 step ALWAYS passes --b-gt-from-a (the baseline's GT / v0 come from the refcv9 dump, its plan stays the banked npz; the
#   w12 record then carries gt_source "a", the clock bias and ci_conservative, which the judge reads).  Dev-box values of the three read-time inputs (set them, the read cannot start without them):
#       R9E3_W12_B_DUMP_ROOT = C:/Users/Admin/refcv8_eval_archive/battery/step48852ema_pf          (holds s6_s0, s6_s1: the baseline GT / v0 / windows, UNSHIFTED clock)
#       R9E3_W12_B_PLAN_DIR  = <a tree holding FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv8-ship-r8-h2cn-factored>/out/arms/h2cn/H2CN_DEPLOY8   (e.g. C:/Users/Admin/w12b_tip/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv8-ship-r8-h2cn-factored/out/arms/h2cn/H2CN_DEPLOY8)
#       R9E3_BATTERY_CODE    = <a tree holding FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-15-refcv8-milestone-battery/code>   (e.g. C:/Users/Admin/w12b_tip/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-15-refcv8-milestone-battery/code); the default
#                              dir is absent from a stack / taniteval / tools export, so w12 would REFUSE without it
#   Why off Thor: s6c_hold -> mapsel_score.py opens the banked refcv8 eval artifacts through ABSOLUTE dev-box paths (r9e2_s6c_resume.sh header); W1/W2's baseline dump is dev-box only.
#
#   Pull first (from $R9E3_OUT on Thor):  read/ (whole)  ->  R9E3_RD ;  E3_{R9,R8}_mapsel/{trace_s0,trace_s1}.npz + rast_s0/ rast_s1/  ->  R9E3_MS_ROOT ;
#                                          E3_R9_pf/s6_s0 and s6_s1  ->  R9E3_R9_S6_ROOT/s6_s<S>  (the W1/W2 refcv9 a-dump) ;  the run's summary.json -> R9E3_RUN_SUMMARY
#   ENV (REQUIRED, exit 4 when unset): R9E3_RD R9E3_MS_ROOT R9E3_SPLIT R9E3_MAPSEL_CODE R9E3_TREE (a checkout / export holding stack/ + taniteval/ at the read commit) R9E3_RUN_SUMMARY
#                                      R9E3_R9_S6_ROOT R9E3_W12_B_DUMP_ROOT (dir holding s6_s0, s6_s1: the refcv8 baseline S6 dumps) R9E3_W12_B_PLAN_DIR (dir holding DEPLOY8_POS_step48852ema_pf_s<S>.npz)
#                                      R9E3_KBASE_REG R9E3_KBASE_BANKED
#   OPTIONAL: R9E3_L2_CODE R9E3_BATTERY_CODE (w12 --battery-code) R9E3_KBASE_REDERIVED R9E3_ALLOW_OPEN_KBASE=1 R9E3_PY R9E3_DRY=1 (print every command, touch nothing)
#   HOLD discipline: s6c_hold.py REFUSES a window in neither split, refuses --drop-zero-byte-rasters on HOLD, and the scorer's gating controls must pass; this script reads HOLD only for the judge.
#   EXIT: 0 PASS | 1 verdict not PASS | 2 REFUSED | 3 abort | 4 refused to start.
set -u
DRY="${R9E3_DRY:-0}"
PINS="R9E3_RD R9E3_MS_ROOT R9E3_SPLIT R9E3_MAPSEL_CODE R9E3_TREE R9E3_RUN_SUMMARY R9E3_R9_S6_ROOT R9E3_W12_B_DUMP_ROOT R9E3_W12_B_PLAN_DIR R9E3_KBASE_REG R9E3_KBASE_BANKED"
MISS=""
for _p in $PINS; do [ -n "${!_p:-}" ] || MISS="$MISS $_p"; done
if [ -n "$MISS" ]; then echo "[r9e3_s6c_resume] refusing: unset env pin(s):$MISS" >&2; exit 4; fi
RD="$R9E3_RD"; MS="$R9E3_MS_ROOT"; T="$R9E3_TREE"; PY="${R9E3_PY:-python}"; OPS="$T/stack/ops/r9e3_read"; S6D="$RD/s6c"
L2=(); [ -n "${R9E3_L2_CODE:-}" ] && L2=(--l2-code "$R9E3_L2_CODE")
BC=(); [ -n "${R9E3_BATTERY_CODE:-}" ] && BC=(--battery-code "$R9E3_BATTERY_CODE")
RED=(); [ -n "${R9E3_KBASE_REDERIVED:-}" ] && RED=(--rederived "$R9E3_KBASE_REDERIVED")
OPEN=(); [ "${R9E3_ALLOW_OPEN_KBASE:-0}" = 1 ] && OPEN=(--allow-open-kbase)
q() { printf '%q ' "$@"; }
X() { if [ "$DRY" = 1 ]; then echo "[dry] $(q "$@")"; return 0; fi; "$@"; }
ev() { echo "ZZR9E3S6CZZ-$1 $(date -u +%H:%M:%SZ) ${*:2}"; }
abort() { echo "ZZR9E3S6CZZ-ABORTED $1 -- ${2:-}" >&2; exit 3; }
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH="$T/stack${PATHSEP:-;}$T/stack/scripts${PATHSEP:-;}$T/taniteval"
[ "$DRY" = 1 ] || mkdir -p "$S6D" || exit 4
ev START "dry=$DRY rd=$RD ms=$MS tree=$T"
for S in 0 1; do
  for A in R9 R8; do
    TR="$MS/E3_${A}_mapsel/trace_s$S.npz"; RA="$MS/E3_${A}_mapsel/rast_s$S"; SD="$S6D/score_${A}_s$S"
    if [ "$DRY" != 1 ]; then
      [ -s "$TR" ] || abort NO-TRACE "$A seed $S: $TR is missing (pull E3_${A}_mapsel from Thor)"
      [ -d "$RA" ] || abort NO-RAST "$A seed $S: $RA is missing"
      "$PY" -X utf8 "$OPS/r9e3_tools.py" final "$TR" "$R9E3_SPLIT" > /dev/null 2>&1 || abort TRACE-NOT-FINAL "$A seed $S: $TR is not the final all-window trace"
    fi
    JO=(); [ "$A" = R9 ] && JO=(--judge-out "$S6D/S6C_R9_s$S.json")
    X env PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=4 "$PY" -X utf8 "$OPS/s6c_hold3.py" --mapsel-code "$R9E3_MAPSEL_CODE" ${L2[@]+"${L2[@]}"} --split "$R9E3_SPLIT" --subset hold --seed "$S" \
        --trace "$TR" --rast "$RA" --out "$SD" --read-out "$S6D/S6C_${A}_s${S}_flat.json" ${JO[@]+"${JO[@]}"}; rc=$?
    if [ "$DRY" != 1 ]; then [ "$rc" = 0 ] && [ -s "$SD/compliance_vecs_hold.npz" ] || abort S6C-FAILED "$A seed $S rc=$rc (s6c_hold refuses an empty set, a failing control, a window in neither split)"; fi
    ev S6C-DONE "$A seed $S $SD"
  done
  [ "$DRY" = 1 ] || [ -s "$S6D/S6C_R9_s$S.json" ] || abort NO-JUDGE-FILE "$S6D/S6C_R9_s$S.json"
  X "$PY" -X utf8 "$OPS/r9e3_compliance.py" --a "$S6D/score_R9_s$S" --b "$S6D/score_R8_s$S" --seed "$S" --out "$RD/compliance_s$S.json"; rc=$?
  if [ "$DRY" != 1 ]; then [ "$rc" = 0 ] && [ -s "$RD/compliance_s$S.json" ] || abort COMPLIANCE-FAILED "seed $S rc=$rc"; fi
  ev COMPLIANCE-DONE "seed $S $RD/compliance_s$S.json"
  X "$PY" -X utf8 "$T/stack/scripts/r9_e3_w12.py" --a-dump "$R9E3_R9_S6_ROOT/s6_s$S" --b-dump "$R9E3_W12_B_DUMP_ROOT/s6_s$S" \
      --b-plan-npz "$R9E3_W12_B_PLAN_DIR/DEPLOY8_POS_step48852ema_pf_s$S.npz" --seed "$S" --split all --b-gt-from-a ${BC[@]+"${BC[@]}"} --out "$RD/w12_s$S.json"; rc=$?
  if [ "$DRY" != 1 ]; then [ "$rc" = 0 ] && [ -s "$RD/w12_s$S.json" ] || abort W12-FAILED "seed $S rc=$rc (r9_e3_w12 REFUSES a DEV-half dump, a seed mismatch, unaligned windows)"; fi
  ev W12-DONE "seed $S $RD/w12_s$S.json"
done
X "$PY" -X utf8 "$OPS/r9e3_kbase.py" --registered-sha "$R9E3_KBASE_REG" --banked "$R9E3_KBASE_BANKED" ${RED[@]+"${RED[@]}"} --out "$RD/kbase.json"; rc=$?
if [ "$DRY" != 1 ]; then [ "$rc" = 0 ] && [ -s "$RD/kbase.json" ] || abort KBASE-FAILED "rc=$rc"; fi
ev KBASE-DONE "$RD/kbase.json"
X "$PY" -X utf8 "$OPS/r9e3_inputs.py" --rd "$RD" --run-summary "$R9E3_RUN_SUMMARY" --out "$RD/INPUTS.json" ${OPEN[@]+"${OPEN[@]}"}; rc=$?
if [ "$DRY" != 1 ]; then [ "$rc" = 0 ] && [ -s "$RD/INPUTS.json" ] || abort INPUTS-FAILED "rc=$rc (r9e3_inputs REFUSES a missing / DEV / mis-stamped file)"; fi
ev INPUTS-WRITTEN "$RD/INPUTS.json"
X "$PY" -X utf8 "$T/stack/scripts/r9_e3_verdict.py" --inputs "$RD/INPUTS.json" --out-dir "$RD"; VRC=$?
if [ "$DRY" = 1 ]; then ev DRY-DONE "nothing was run"; exit 0; fi
ev VERDICT-DONE "rc=$VRC $RD/E3_VERDICT.json (0 PASS / 1 FAIL|INCOMPLETE|VOID / 2 REFUSED)"
case "$VRC" in 0|1) exit "$VRC";; *) exit 2;; esac
