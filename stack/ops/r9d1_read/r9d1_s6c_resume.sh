#!/usr/bin/env bash
# r9d1_s6c_resume.sh -- DEV-BOX side of the refcv9 D1 early read: score the four MAPSEL traces (roll slot K2 = D1, slot K0 = K2, x inference seeds 0, 1) with s6c_dev.py, then
# r9d1_inputs.py -> r9_d1_verdict.py.  Twin of r9e2_s6c_resume.sh (same s6c_dev.py, same flat-JSON names S6C_<slot>_s<seed>.json); only the inputs writer and the judge differ.
#   Pull first: <R9E2_OUT>/read/ -> R9E2_RD (EVAL_K2/K0.json, families_s*.json, dump dirs not needed), <R9E2_OUT>/E2_{K2,K0}_mapsel/{trace_s0,trace_s1}.npz + rast_s0/ rast_s1/ -> R9E2_MS_ROOT,
#               and <R9E2_OUT>/D1_ROLE_MAP.json -> R9D1_ROLE_MAP (REQUIRED: the inputs writer refuses without it).
#   ENV (REQUIRED, exit 4 when unset): R9E2_RD R9E2_MS_ROOT R9E2_SPLIT R9E2_MAPSEL_CODE R9E2_OPS (the r9e2_read dir) R9D1_OPS (the r9d1_read dir) R9D1_VERDICT (stack/scripts/r9_d1_verdict.py) R9D1_ROLE_MAP
#   OPTIONAL: R9E2_L2_CODE, R9E2_PY, R9E2_DRY=1.   Output: $R9E2_RD/s6c/S6C_{K2,K0}_s{0,1}.json, $R9E2_RD/INPUTS.json, D1_VERDICT.json / .md.   EXIT: 0 CONTINUE | 1 STOP-DIAGNOSE | 2 REFUSED | 3 abort | 4 refused to start.
set -u
DRY="${R9E2_DRY:-0}"
PINS="R9E2_RD R9E2_MS_ROOT R9E2_SPLIT R9E2_MAPSEL_CODE R9E2_OPS R9D1_OPS R9D1_VERDICT R9D1_ROLE_MAP"
MISS=""
for _p in $PINS; do [ -n "${!_p:-}" ] || MISS="$MISS $_p"; done
if [ -n "$MISS" ]; then echo "[r9d1_s6c_resume] refusing: unset env pin(s):$MISS" >&2; exit 4; fi
RD="$R9E2_RD"; MS="$R9E2_MS_ROOT"; PY="${R9E2_PY:-python}"; S6D="$RD/s6c"
L2=(); [ -n "${R9E2_L2_CODE:-}" ] && L2=(--l2-code "$R9E2_L2_CODE")
q() { printf '%q ' "$@"; }
X() { if [ "$DRY" = 1 ]; then echo "[dry] $(q "$@")"; return 0; fi; "$@"; }
ev() { echo "ZZR9D1S6CZZ-$1 $(date -u +%H:%M:%SZ) ${*:2}"; }
abort() { echo "ZZR9D1S6CZZ-ABORTED $1 -- ${2:-}" >&2; exit 3; }
export CUDA_VISIBLE_DEVICES=
[ "$DRY" = 1 ] || mkdir -p "$S6D" || exit 4
ev START "dry=$DRY rd=$RD ms=$MS (slot K2 = D1, slot K0 = K2)"
for A in K2 K0; do
  for S in 0 1; do
    T="$MS/E2_${A}_mapsel/trace_s$S.npz"; RA="$MS/E2_${A}_mapsel/rast_s$S"; F="$S6D/S6C_${A}_s$S.json"
    if [ "$DRY" != 1 ]; then
      [ -s "$T" ] || abort NO-TRACE "slot $A seed $S: $T is missing (pull E2_${A}_mapsel from Thor)"
      [ -d "$RA" ] || abort NO-RAST "slot $A seed $S: $RA is missing"
    fi
    X env PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=4 "$PY" -X utf8 "$R9E2_OPS/s6c_dev.py" --mapsel-code "$R9E2_MAPSEL_CODE" ${L2[@]+"${L2[@]}"} --split "$R9E2_SPLIT" --seed "$S" \
        --trace "$T" --rast "$RA" --out "$S6D/score_${A}_s$S" --flat-out "$F"; rc=$?
    if [ "$DRY" != 1 ]; then [ "$rc" = 0 ] && [ -s "$F" ] || abort S6C-FAILED "slot $A seed $S rc=$rc: no $F (s6c_dev refuses an empty set, a failing control or a HOLD window)"; fi
    ev S6C-DONE "slot $A seed $S $F"
  done
done
X "$PY" -X utf8 "$R9D1_OPS/r9d1_inputs.py" --rd "$RD" --out "$RD/INPUTS.json" --s6c-dir "$S6D" --role-map "$R9D1_ROLE_MAP"; rc=$?
if [ "$DRY" != 1 ]; then [ "$rc" = 0 ] && [ -s "$RD/INPUTS.json" ] || abort INPUTS-FAILED "rc=$rc"; fi
ev INPUTS-WRITTEN "$RD/INPUTS.json"
X "$PY" -X utf8 "$R9D1_VERDICT" --inputs "$RD/INPUTS.json" --out-dir "$RD"; VRC=$?
if [ "$DRY" = 1 ]; then ev DRY-DONE "nothing was run"; exit 0; fi
ev VERDICT-DONE "rc=$VRC $RD/D1_VERDICT.json (0 CONTINUE / 1 STOP-DIAGNOSE / 2 REFUSED)"
case "$VRC" in 0|1) exit "$VRC";; *) exit 2;; esac
