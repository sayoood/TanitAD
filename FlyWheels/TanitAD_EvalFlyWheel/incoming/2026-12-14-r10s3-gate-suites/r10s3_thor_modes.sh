#!/bin/bash
# r10s3_thor_modes.sh -- THOR side of the S3 launch (RUNBOOK_R10S3_LAUNCH sec. 4 to 8): the env and arguments of r10s3_prelaunch.sh, one mode per call. MM 4a3d05, 2026-12-14.
# usage: bash r10s3_thor_modes.sh <C 40-hex> <nt-r10s3h-s0 | nt-r10s3f-s0> <queues|drybind|bind|drygate|gate|dryfire|fire>
#   queues = which armed read / label / probe queues are alive. The Thor suite must not run beside them: its tests really start files named like the trainer and its supervisor, and the queues refuse (skip a step) when they see one.
# Nothing is typed here that the launch tree already states: store md5s, the admitted levers and the cost cap are READ from its launch_gate.py.
# gate and fire need the PI's approval file for THIS arm; fire of R10-F needs the release file the MM writes after R10-H's mechanism read (S3 card sec. 2.3).
set -u
C="${1:?commit}"; ARM="${2:?arm}"; M="${3:?mode}"; C12="${C:0:12}"; NT="${R10S3_NT:-/home/nvidia/r8ns/nt}"
refuse() { echo "[r10s3-modes] REFUSED: $*"; echo "ZZNTPRELAUNCH-REFUSEDZZ"; exit 10; }
case "$ARM" in nt-r10s3h-s0|nt-r10s3f-s0) ;; *) refuse "arm $ARM";; esac
if [ "$M" = queues ]; then   # argv tokens compared by basename, so an ssh command that only mentions a name never matches
  hit=""; for d in "${R10S3_PROC:-/proc}"/[0-9]*; do [ -r "$d/cmdline" ] || continue
    while IFS= read -r -d '' tok; do case "${tok##*/}" in thor_start_reads.sh|thor_run_queue.sh|thor_run_queue2.sh|thor_r10rl_stage0.sh|r10s3_wp10_chain.sh|r10s3_hier_aux_chain.sh|r10s3_e5_chain.sh) hit="$hit ${tok##*/}"; break;; esac; done < "$d/cmdline" 2>/dev/null; done
  [ -z "$hit" ] && echo "ZZR10S3QUEUES-NONE" || echo "ZZR10S3QUEUES-ALIVE$(printf '%s\n' $hit | sort -u | tr '\n' ' ' | sed 's/^/ /; s/ $//')"; exit 0; fi
export CODE="$NT/launch_tree_r10s3_$C12" COMMIT="$C" OUT_ROOT="$NT" MIN_FREE_G=20 PYTHON="${R10S3_PYTHON:-/home/nvidia/venvs/tanitad-train/bin/python}"
export A1X_TOOLS="$NT/a1x_tools_bde8fb192c0c"       # the folder that EXISTS on Thor (2026-12-14); the runbooks' plain `a1x_tools` does not
for f in "$A1X_TOOLS/a1x_stage.sh" "$A1X_TOOLS/a1x_r2_check.py" "$CODE/stack/scripts/r10s3_prelaunch.sh"; do [ -s "$f" ] || refuse "missing $f"; done
read -r STR CONST BEVM ADM CAP <<< "$("$PYTHON" -c 'import sys; sys.path.insert(0, sys.argv[1] + "/stack/scripts"); import launch_gate as L; a = L.R10S3_ADMITTED_S2; print(L._R10S3_STR_LABELS_MD5, L._R10S3_HIER_CONST_MD5, L.R10B_LABELS_MD5, "OPEN" if a is None else ",".join(a) or "none", L._R10S3_COST_CAP)' "$CODE" 2>/dev/null | tail -n 1 | tr -d '\r')"
for v in "${STR:-None}" "${CONST:-None}"; do case "$v" in None|*[!0-9a-f]*) refuse "a store md5 is still open in $CODE (str ${STR:-?}, const ${CONST:-?})";; esac; done
[ "${ADM:-OPEN}" != OPEN ] || refuse "R10S3_ADMITTED_S2 is still open in $CODE"
export R10S3_STR_LABELS="$NT/labels/r10_s3/r10_str_navtrain_v1.zip" R10S3_STR_LABELS_MD5="$STR" R10S3_HIER_CONST="$NT/labels/r10_s3/r10_hier_const.json" R10S3_HIER_CONST_MD5="$CONST"
case ",$ADM," in *,r10bev,*) export R10S3_FILL_R10_BEV_LABELS="$NT/labels/r10_bev/r10_bev_navtrain.npz" R10S3_FILL_R10_BEV_LABELS_MD5="$BEVM";; esac
B=(--arm "$ARM" --code "$CODE" --commit "$C" --out-root "$NT"); K="$CODE/stack/scripts/r10s3_prelaunch.sh"
echo "[r10s3-modes] $(date -u +%FT%TZ) mode=$M arm=$ARM C=$C12 admitted=$ADM cap=$CAP"
case "$M" in drygate|gate|dryfire|fire)
  n=0; for f in "$NT"/pi_cost_approval_"$ARM"_*.json; do [ -s "$f" ] && { AP="$f"; n=$((n + 1)); }; done
  [ "$n" = 1 ] || refuse "$n approval files pi_cost_approval_${ARM}_*.json in $NT (need exactly 1, written from the PI's words)"
  r="$("$PYTHON" -c 'import json, sys; d = json.load(open(sys.argv[1], encoding="utf-8")); print("AP-OK" if d.get("arm") == sys.argv[2] and str(d.get("pi_verbatim") or "").strip() and float(d["max_s_per_step"]) == float(sys.argv[3]) else "AP-BAD")' "$AP" "$ARM" "$CAP" 2>&1 | tail -n 1 | tr -d '\r')"
  [ "$r" = AP-OK ] || refuse "$AP is not this arm's approval at the pinned cap $CAP ($r)";; esac
if [ "$ARM" = nt-r10s3f-s0 ]; then case "$M" in dryfire|fire) [ -s "$NT/R10S3F_RELEASED_$C12.txt" ] || refuse "R10-F is not released: R10-H's mechanism read decides it (the MM then writes $NT/R10S3F_RELEASED_$C12.txt)";; esac; fi
GA=(--devbox-evidence "$NT/devbox_evidence_${C12}_$ARM" --suite-verdict "$NT/suite_$C12/suite_bound.json" --pi-cost-approval "${AP:-}")
case "$M" in
  drybind) exec bash "$K" --dry-run bind "${B[@]}";;
  bind)    exec bash "$K" bind "${B[@]}";;
  drygate) exec bash "$K" --dry-run gate "${B[@]}" "${GA[@]}";;
  gate)    exec bash "$K" gate "${B[@]}" "${GA[@]}";;
  dryfire) exec bash "$K" --dry-run fire "${B[@]}";;
  fire)    exec bash "$K" fire "${B[@]}";;
  *) refuse "mode $M";;
esac
