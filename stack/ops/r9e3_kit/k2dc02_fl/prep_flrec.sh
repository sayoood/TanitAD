#!/bin/bash
# prep_flrec.sh [DRY|REAL] <REC SHA40> <fl1|fl2> -- MM 4a3d05, 2026-11-30 (derived from k2dc02/prep_q28.sh). Readies and starts the launch-gate RECORDS of the FAM-1 lever arm K2DC02_<fl>_filled on Thor.
# The records bind the WHOLE launch-argv sha256 (G-MAP-OVERFIT / G-BOX-OVERFIT), so REC must be a commit that ALREADY carries the LANDED filled doc r9e3_K2DC02_<fl>_filled.argv.json (and the arm's approval under the same
# _filled name) -- fill, land, THEN bind. The e3 root (kit, zerograd_controls.env, REC_C12 stamp) was set up for E3 and is not touched here: r9gate3_restart.sh stamps gate3/REC_C12 itself.
# Steps (REAL): guards -> ship rectree_<c12> (r9w_ship.sh tree REC under R9W_ROOT=$R3/rectree_<c12>) -> ship r9_recqueue_fl.sh + fl_argv_guard.py (LF, md5) -> R9QFL_DRY=1 (both dry-runs, no GPU)
#   -> the REAL queue DETACHED (it sits on the Thor GPU lock until E3's chain / stage B / any other holder releases it, then ~2 x 81 min of GPU, MEASURED on D1; it never forces the lock).
# DRY lists EVERY failing guard, changes nothing, only READS Thor (and the mirror). Markers: ZZPREPFL-STARTEDZZ / ZZPREPFL-DRYENDZZ / ZZPREPFL-<GUARD>ZZ. Log: $R9K_LOG/PREP_FL_<fl>.txt.
# Guards: NOREC, NOTREMOTE (REC is an ancestor of the remote tip), RECINPUT (record inputs at REC equal the tip's), NOFILLED / NOARM (the filled doc AT REC is the FL arm: fl_argv_guard.py), NOAPPROVAL (10.5 cap, _filled name),
#   NOROOT (the e3 root's kit and gate3), EXISTS (rectree_<c12> already there: inspect, never overwritten), DISK (Thor / < 8 GB), FDISK (F: < 10 GB).
# Test hooks (never set for a real run): R9FL_SSH, R9FL_ROOT, R9FL_GD, R9FL_BR, R9FL_PY, R9FL_THOR_DF, R9FL_F_DF, R9FL_DF (the local df, FDISK only), R9K_LOG, R9FL_SRC.
export PATH="/usr/bin:/bin:$PATH"
MODE=${1:?usage: prep_flrec.sh DRY|REAL <REC SHA40> <fl1|fl2>}; case "$MODE" in DRY|REAL) ;; *) echo "usage: prep_flrec.sh DRY|REAL <REC SHA40> <fl1|fl2>"; exit 2;; esac
REC=${2:?REC}; [ ${#REC} = 40 ] || { echo "REC must be a 40-char sha"; exit 2; }
FL=${3:?fl1|fl2}; case "$FL" in fl1|fl2) ;; *) echo "arm must be fl1 or fl2"; exit 2;; esac
SRCMODE=${R9FL_SRC:-capture}; C12=${REC:0:12}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
command -v cygpath >/dev/null 2>&1 && HERE=$(cygpath -m "$HERE")   # MM 2026-12-01: Windows python cannot open an MSYS /f/... path once MSYS_NO_PATHCONV=1 (F:/... works for bash and python alike)
S=${R9K_LOG:-F:/refcv9_e3/gate/fl}; mkdir -p "$S" 2>/dev/null; OUT=$S/PREP_FL_$FL.txt
GD=${R9FL_GD:-C:/Users/Admin/tanitad-push/.git}; BR=${R9FL_BR:-agent/arch-inf-20260803}; PYX=${R9FL_PY:-C:/Users/Admin/venvs/tanitad/Scripts/python.exe}
V=K2DC02; ARM=${V}_${FL}_filled; R3=${R9FL_ROOT:-/home/nvidia/r8ns/r9e3}; RD=stack/ops/runs.d; CAP=10.5
KITD=C:/Users/Admin/refcv8_pf/refcv9_warm/kit; SHIP=$KITD/r9w_ship.sh; STAGE=/f/c_overflow_2026-10-26/tmp/r9gate3_ship_e3
SSHC=${R9FL_SSH:-ssh -n -o BatchMode=yes -o ConnectTimeout=20 tanitad-thor}
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$OUT"; }
th() { timeout 90 $SSHC "$1" 2>&1 | tr -d '\r'; }
FAILS=0
bad() { say "ZZPREPFL-$1ZZ $2"; if [ "$MODE" = DRY ]; then FAILS=$((FAILS+1)); else exit "${3:-8}"; fi; }
say "START (pid $$) mode $MODE REC $C12 arm $ARM"
# ---- guards ---------------------------------------------------------------------------------------------------------------------
git --git-dir=$GD fetch -q origin $BR || bad FETCH "git fetch origin $BR failed" 8
TIP=$(git --git-dir=$GD ls-remote origin refs/heads/$BR | cut -c1-40)
[ ${#TIP} = 40 ] || bad TIP "could not read the remote tip" 8
git --git-dir=$GD cat-file -e "$REC^{commit}" 2>/dev/null || bad NOREC "REC $C12 is not a commit in the mirror" 2
if [ ${#TIP} = 40 ]; then
  git --git-dir=$GD cat-file -e "$TIP^{commit}" 2>/dev/null || bad NOTIP "remote tip ${TIP:0:12} not in the mirror after the fetch" 8
  git --git-dir=$GD merge-base --is-ancestor $REC $TIP || bad NOTREMOTE "REC $C12 is not an ancestor of the remote tip ${TIP:0:12} (not on the remote branch)" 2
  # the SAME record-input list as fl_restart.sh (a test pins it)
  git --git-dir=$GD diff --quiet $REC $TIP -- $RD/r9e3_$ARM.argv.json $RD/r9e3_$ARM.pi_cost_approval.json \
      stack/scripts/map_hires_overfit.py stack/scripts/g_box_overfit.py stack/scripts/refc_v3_train.py stack/tanitad taniteval \
    || bad RECINPUT "a record input changed $C12..${TIP:0:12}: MM decision (a closure-touching land voids the records)" 6
  NC=$(git --git-dir=$GD diff $REC $TIP -- stack/ops/r9e1_bind.sh | grep -E '^[+-][^+-]' | grep -v -E '^[+-][[:space:]]*#' | wc -l)
  [ "$NC" = 0 ] || bad RECINPUT "r9e1_bind.sh has $NC non-comment changed lines $C12..${TIP:0:12}" 6
fi
if git --git-dir=$GD cat-file -e "$REC:$RD/r9e3_$ARM.argv.json" 2>/dev/null; then
  GR=$(git --git-dir=$GD show "$REC:$RD/r9e3_$ARM.argv.json" 2>/dev/null | "$PYX" -I "$HERE/fl_argv_guard.py" - $FL $SRCMODE 2>&1 | tr -d '\r' | head -3 | tr '\n' ' ')
  [ -z "$GR" ] || bad NOARM "r9e3_$ARM.argv.json at $C12 is not the filled $FL arm: $GR" 2
else bad NOFILLED "no $RD/r9e3_$ARM.argv.json at $C12: the filled doc must be LANDED before the records are bound (they bind its whole sha256)" 2; fi
git --git-dir=$GD show "$REC:$RD/r9e3_$ARM.pi_cost_approval.json" 2>/dev/null | grep -q "\"max_s_per_step\": $CAP," || bad NOAPPROVAL "no $RD/r9e3_$ARM.pi_cost_approval.json with the $CAP cap at $C12 (the gate derives the approval path from the ARM name)" 2
[ -n "$(th "test -d $R3/gate3 && test -d $R3/kit && test -s $R3/kit/r9w_gsuite_precheck.py && echo y")" ] || bad NOROOT "the e3 root $R3 has no gate3/ + kit/ (it was set up for E3: prep_q28.sh)" 8
[ -z "$(th "test -d $R3/rectree_$C12/launch_tree && echo y")" ] || bad EXISTS "$R3/rectree_$C12/launch_tree already exists (inspect, do not overwrite)" 8
FREE=$(th "df -BG --output=avail ${R9FL_THOR_DF:-/} | tail -1" | tr -d ' G')
[ "${FREE:-0}" -ge 8 ] 2>/dev/null || bad DISK "Thor / has '${FREE}' GB free (< 8; the rectree is ~0.5 GB)" 8
# MM 2026-12-08: the local df goes through the R9FL_DF test hook, as fl_restart.sh's FDISK does (R10-SCR's dev-box pinned half at
# 1c8da6a0 FAILED test_prep_dry_guards on the host's temp drive at 8 GB: the plain df here ignored the hook). Real runs never set it.
FF=$(${R9FL_DF:-df} -BG ${R9FL_F_DF:-/f} | awk 'NR==2 {gsub("G","",$4); print $4}')
[ "${FF:-0}" -ge 10 ] 2>/dev/null || bad FDISK "F: has '${FF}' GB free (< 10)" 8
if [ "$MODE" = DRY ]; then say "ZZPREPFL-DRYENDZZ REC $C12 $ARM: $FAILS failing guard(s); nothing shipped or started"; exit 0; fi
say "guards OK: REC $C12 (remote tip ${TIP:0:12}), Thor / ${FREE} GB free, F: ${FF} GB free"
# ---- rectree + queue ------------------------------------------------------------------------------------------------------------
SO=$(R9W_ROOT=$R3/rectree_$C12 R9W_SHIP_STAGE=$STAGE bash $SHIP tree $REC 2>&1 < /dev/null); say "rectree ship: $(echo "$SO" | tail -n 2 | cut -c1-200 | tr '\n' '|')"
echo "$SO" | grep -q 'ZZR9WSHIP-TREE-OKZZ' || bad RECTREE "r9w_ship.sh tree did not end ZZR9WSHIP-TREE-OKZZ" 8
for p in "$STAGE/launch_tree_$C12.tar"; do [ -e "$p" ] && { sz=$(du -m "$p" | cut -f1); rm -f -- "$p"; say "DELLOG $p (${sz} MB; re-creatable from git at $C12)"; }; done
[ -d "$STAGE/x_$C12" ] && { sz=$(du -sm "$STAGE/x_$C12" | cut -f1); rm -rf -- "${STAGE:?}/x_$C12"; say "DELLOG $STAGE/x_$C12 (${sz} MB; re-creatable from git)"; }
[ "$(th "cat $R3/rectree_$C12/launch_tree.commit 2>/dev/null")" = "$REC" ] || bad RECTREE "$R3/rectree_$C12/launch_tree.commit is not $REC" 8
[ -n "$(th "test -s $R3/rectree_$C12/launch_tree_$C12.tar && echo y")" ] && { th "rm -f -- $R3/rectree_$C12/launch_tree_$C12.tar" >/dev/null; say "DELLOG Thor $R3/rectree_$C12/launch_tree_$C12.tar (extracted tree kept)"; }
for f in r9_recqueue_fl.sh fl_argv_guard.py; do
  M=$(tr -d '\r' < "$HERE/$f" | md5sum | cut -c1-32)
  tr -d '\r' < "$HERE/$f" | timeout 90 $SSHC "mkdir -p $R3/kit $R3/logs && cat > $R3/kit/$f" || bad QSHIP "ship of $f failed" 8
  [ "$(th "md5sum $R3/kit/$f | cut -c1-32")" = "$M" ] || bad QSHIP "$f md5 differs on Thor" 8
  say "$f shipped, md5 $M"
done
DO=$(timeout 900 $SSHC "cd $R3 && R9QFL_DRY=1 bash kit/r9_recqueue_fl.sh $REC $FL < /dev/null > logs/recqfl_${C12}_$FL.drynohup 2>&1; tail -n 6 logs/recqfl_${C12}_$FL.status" 2>&1 | tr -d '\r')
say "DRY: $(echo "$DO" | tr '\n' '|' | cut -c1-600)"
echo "$DO" | grep -q ZZRECFL-DRYONLYZZ || bad DRY "the records queue dry-run did not end ZZRECFL-DRYONLYZZ" 3
QO=$(timeout 90 $SSHC "cd $R3 && setsid nohup bash kit/r9_recqueue_fl.sh $REC $FL > logs/recqfl_${C12}_$FL.nohup 2>&1 < /dev/null & sleep 3; echo started" 2>&1 | tr -d '\r')
echo "$QO" | grep -q started || bad START "the records queue did not start: $QO" 8
say "ZZPREPFL-STARTEDZZ records queue REAL at $C12 (status $R3/logs/recqfl_${C12}_$FL.status; waits for the Thor GPU lock; ~2 x 81 min of GPU once it has it, ESTIMATED from D1's measured 81 min per bind)"
