#!/bin/bash
# r9_recqueue_fl.sh <REC SHA40> <fl1|fl2> -- MM 4a3d05, 2026-11-30 (Thor kit; derived from k2dc02/r9_recqueue28.sh). The launch-gate RECORDS of ONE FAM-1 lateral-lever arm (PREREG_FAM1 s3a): map-banded + box for arm
# K2DC02_<fl>_filled, the arm named by the LANDED FILLED argv (stack/ops/runs.d/r9e3_K2DC02_<fl>_filled.argv.json). G-MAP-OVERFIT / G-BOX-OVERFIT bind the WHOLE launch-argv sha256, and the FL arm's argv differs from E3's and D1's
# (--out, --wsd-branch-from, --steps 73280, --wsd-branch-decay 12780, the lever flags), so it needs its OWN records. They bind to the FILLED doc, so the filled doc must be LANDED (and present in the shipped rectree) first.
# Kind follows the argv (it carries --r9-map-banded): `map-banded <ARM>` + `box <ARM>`, both --argv-prefix r9e3 (root /home/nvidia/r8ns/r9e3, records land in $R3/ovf_<ARM>_<REC12>).
# NAMING (one rule, everywhere): ARM = K2DC02_<fl>_filled, because r9e1_bind.sh, r9gate3_thor_gate.sh, r9gate3_chain.sh and the supervisor all derive "<prefix>_<ARM>.argv.json" / ".pi_cost_approval.json" / "ovf_<ARM>_<REC12>" from the ARM.
# THE GPU LOCK: the queue WAITS for the Thor GPU lock (thor_gpu.lock) and never forces it (flock -n poll, 60 s apart): E3's chain, stage B and other records hold it. ~2 x 81 min of GPU per arm (MEASURED on D1, queue 28).
# Events: $R3/logs/recqfl_<c12>_<fl>.status. Ends ZZRECFL-DONEZZ / ZZRECFL-DRYONLYZZ (R9QFL_DRY=1: every dry-run, NO GPU step, no lock wait) / ZZRECFL-FAIL-<step>ZZ.
# Test hooks (never set on Thor): R9QFL_ROOT (default /home/nvidia/r8ns/r9e3), R9QFL_LOCKF, R9QFL_PY (default /usr/bin/python3).
X=${1:?usage: r9_recqueue_fl.sh <REC SHA40> <fl1|fl2>}; FL=${2:?usage: r9_recqueue_fl.sh <REC SHA40> <fl1|fl2>}; C12=${X:0:12}
case "$FL" in fl1|fl2) ;; *) echo "arm must be fl1 or fl2 (this kit binds only the FAM-1 FL arms)"; exit 2;; esac
[ ${#X} = 40 ] || { echo "REC must be a 40-char sha"; exit 2; }
V=K2DC02; ARM=${V}_${FL}_filled
R3=${R9QFL_ROOT:-/home/nvidia/r8ns/r9e3}; LT=$R3/rectree_$C12/launch_tree; BIND=$LT/stack/ops/r9e1_bind.sh; RD=$LT/stack/ops/runs.d
LOCKF=${R9QFL_LOCKF:-/home/nvidia/refcv7_post/thor_gpu.lock}; ST=$R3/logs/recqfl_${C12}_$FL.status; L=$R3/logs; PYX=${R9QFL_PY:-/usr/bin/python3}; GUARD=$R3/kit/fl_argv_guard.py
mkdir -p $L || exit 2
ev() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> $ST; }
fail() { ev "$1"; echo "ZZRECFL-FAIL-$2ZZ" >> $ST; exit "${3:-4}"; }
[ "$(cat $R3/rectree_$C12/launch_tree.commit 2>/dev/null)" = "$X" ] || fail "REFUSED $LT is not at $X" TREE 2
[ -f $RD/r9e3_$ARM.argv.json ] || fail "REFUSED no r9e3_$ARM.argv.json in $LT (the FILLED doc must be landed at REC)" NOARGV 2
[ -f $RD/r9e3_$ARM.pi_cost_approval.json ] || fail "REFUSED no r9e3_$ARM.pi_cost_approval.json in $LT (the gate derives it from the ARM name: a copy under the _filled name must be landed)" NOAPPROVAL 2
grep -q '"max_s_per_step": 10.5,' $RD/r9e3_$ARM.pi_cost_approval.json || fail "REFUSED r9e3_$ARM.pi_cost_approval.json carries no max_s_per_step 10.5" NOCAP 2
[ -f $GUARD ] || fail "REFUSED no $GUARD (prep_flrec.sh ships it beside the queue)" NOGUARD 2
$PYX -I $GUARD $RD/r9e3_$ARM.argv.json $FL ${R9QFL_SRC:-capture} > $L/recqfl_${C12}_$FL.argvguard 2>&1 || fail "REFUSED r9e3_$ARM.argv.json is not the filled FL arm: $(head -3 $L/recqfl_${C12}_$FL.argvguard | tr '\n' ' ' | cut -c1-300)" NOARM 2
ev "QUEUEFL-START $C12 code $LT arm $ARM mode ${R9QFL_DRY:+DRY}"
dry() {   # $1 tag, rest = bind args; any ZZR9E1BIND-DRY*OKZZ marker passes
  local tag=$1; shift
  bash $BIND --dry-run "$@" > $L/recqfl_${C12}_${FL}_${tag}.dry.out 2>&1 < /dev/null
  grep -qE 'ZZR9E1BIND-DRY[A-Za-z-]*OKZZ' $L/recqfl_${C12}_${FL}_${tag}.dry.out && { ev "$tag dry-run OK"; return 0; }
  fail "$tag dry-run FAILED: $(tail -2 $L/recqfl_${C12}_${FL}_${tag}.dry.out | tr '\n' ' ' | cut -c1-220)" "${tag}-DRY" 3
}
gpu() {   # $1 tag, rest = bind args; waits for the lock (never forces it); the step's own ZZR9E1BIND-<kind>-<arm>-OKZZ marker passes
  local tag=$1 i w M f; shift
  # Already bound at THIS REC (an earlier try's .out carries the step's own -OKZZ marker): skip it. The marker class includes `_` (the arm name has them: MEASURED 2026-11-24, queue 28).
  for f in $L/recqfl_${C12}_${FL}_${tag}.[0-9].out; do
    [ -f "$f" ] || continue
    M=$(grep -oE 'ZZR9E1BIND-[A-Za-z0-9_-]*ZZ' "$f" | tail -1)
    case "$M" in *-OKZZ) ev "$tag OK already ($M in $(basename "$f")): skipped"; return 0;; esac
  done
  for i in 1 2 3 4 5 6; do
    for w in $(seq 1 1440); do flock -n $LOCKF true && break; sleep 60; done
    ev "$tag try $i: lock free, calling bind"
    bash $BIND "$@" > $L/recqfl_${C12}_${FL}_${tag}.$i.out 2>&1 < /dev/null
    M=$(grep -oE 'ZZR9E1BIND-[A-Za-z0-9_-]*ZZ' $L/recqfl_${C12}_${FL}_${tag}.$i.out | tail -1)
    case "$M" in *-OKZZ) ev "$tag OK ($M)"; return 0;; esac
    grep -q "stayed held" $L/recqfl_${C12}_${FL}_${tag}.$i.out && { ev "$tag try $i lost the lock race; retry"; continue; }
    fail "$tag FAILED (${M:-no marker}): $(tail -3 $L/recqfl_${C12}_${FL}_${tag}.$i.out | tr '\n' ' ' | cut -c1-240)" "$tag"
  done
  fail "$tag: 6 lost races" "${tag}-RACES" 5
}
RE3="--argv-prefix r9e3"
dry mapb_$ARM map-banded $ARM $RE3 --commit $X --code $LT
dry box_$ARM box $ARM $RE3 --commit $X --code $LT
ev "dry-runs done"
if [ "${R9QFL_DRY:-}" = 1 ]; then
  ev "DRY ONLY (R9QFL_DRY=1): no GPU step"; echo "ZZRECFL-DRYONLYZZ" >> $ST; exit 0
fi
gpu mapb_$ARM map-banded $ARM $RE3 --commit $X --code $LT
gpu box_$ARM box $ARM $RE3 --commit $X --code $LT
ev "$ARM-RECORDS-READY at $C12 (map-banded + box own, FL argv)"
ev "QUEUEFL-DONE"; echo "ZZRECFL-DONEZZ" >> $ST
