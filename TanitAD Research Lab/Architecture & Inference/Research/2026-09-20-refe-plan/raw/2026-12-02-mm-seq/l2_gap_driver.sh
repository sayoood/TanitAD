#!/bin/bash
# MM 2026-12-03 ~07:20Z. Uses the v8proof ADD156 gap (between its bank_s0 and bank_s1; agreed with local_d1b9de00): the gap OPENS when
# E:/Projects/TanitAD-artifacts/mm/seq/V8PROOF_GAP_OK appears (free commit ~12 GB) and CLOSES on our V8PROOF_GAP_DONE or after 75 min.
# Order (the deciding reading first, attribution after):
#   1. re-arm Level 2 under AMENDMENT 3 (frozen f67f25bd; repaired build landed 7f60c095) and launch chain A ONLY (CTRL-REPRO + CTRL-PASS).
#      Chain B (mint + training) is NOT launched: with L2_MINT_EARLY=1 it would mint (~8.8 GB, ~2 h CPU) inside the gap. It waits for a training window.
#   2. after chain A ends (PRE.DONE / PRE.FAILED / its process gone): the pre-registered diagnostics, most informative first:
#      ctrl_pass_diag asrun -> pos3d_poison -> ctrl_pass_diag det.  No new one starts once 62 min of the gap have passed or GAP_OK is gone.
#      (They import F:/l2_run/tip, now the 7f60c095 export: every function they call - Pool, load_c1, make_get_inputs, score_tokens, repro_metrics,
#      L2Trainer, shared_step, reference_single_run, trunk_visual_ctx - is byte-unchanged by Amendment 3, which only ADDS l2_common functions and
#      changes l2_repro.main / l2_controls.main, neither of which the diagnostics call.)
#   3. touch V8PROOF_GAP_DONE.
# Log: mm/seq/l2_gap_driver.log (UTC).
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 REFE_BACKBONE_ROOT=E:/Projects/TanitAD/data/backbones
unset CUBLAS_WORKSPACE_CONFIG
SEQ=/e/Projects/TanitAD-artifacts/mm/seq; LOG=$SEQ/l2_gap_driver.log
DG=E:/Projects/TanitAD-artifacts/level2/diag_route
PY=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe; CG=E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py
M=/f/l2_run/markers
say() { echo "[$(date -u +%FT%TZ)] GAP $*" >> $LOG; }
launch() { CMDFILE="$1" powershell -NoProfile -Command - < /e/Projects/TanitAD-artifacts/ttcveto/hist/launch_chain.ps1.txt 2>&1 | tr -d '\r'; }
NEW=7f60c095525dddf73b401ee3da4785f5685e9704
say "start pid $$; waiting for $SEQ/V8PROOF_GAP_OK"
n=0
until [ -f $SEQ/V8PROOF_GAP_OK ]; do n=$((n+1)); [ $((n % 30)) -eq 0 ] && say "waiting for the gap"; sleep 60; done
T0=$(date +%s); say "GAP OPEN"
mins() { echo $(( ($(date +%s) - T0) / 60 )); }
# ---- 1. re-arm + chain A
[ "$(git -C C:/Users/Admin/tanitad-push cat-file -t $NEW 2>/dev/null)" = commit ] || { say "commit $NEW not in the mirror; STOP"; touch $SEQ/V8PROOF_GAP_DONE; exit 2; }
TS=$(date -u +%Y%m%dT%H%M%S)
for m in CHAIN.FAILED REPRO.FAILED PASS_CTRL.FAILED PRE.DONE TIP_EXPORT.DONE START_PRE.DONE; do
  [ -f $M/$m ] && mv "$M/$m" "$M/$m.aside_${TS}_amend2" && say "moved markers/$m aside"
done
[ -f /f/l2_run/inputs/PRECISION.json ] && mv /f/l2_run/inputs/PRECISION.json "/f/l2_run/inputs/PRECISION.json.aside_${TS}_amend2_invalid" && say "moved PRECISION.json aside"
for c in ctrl_repro.json ctrl_pass_real.json; do
  [ -f /f/l2_run/controls/$c ] && mv "/f/l2_run/controls/$c" "/f/l2_run/controls/$c.aside_${TS}_amend2" && say "moved controls/$c aside (banked in git)"
done
OLD=$(head -1 /f/l2_run/tip.commit 2>/dev/null | cut -c1-40)
if [ -n "$OLD" ] && [ "$(git -C C:/Users/Admin/tanitad-push cat-file -t $OLD 2>/dev/null)" = commit ]; then
  rm -rf "/f/l2_run/tip" "/f/l2_run/tip.commit" && say "deleted the stale export /f/l2_run/tip (re-creatable from git $OLD) and tip.commit"
else
  [ -d /f/l2_run/tip ] && mv /f/l2_run/tip "/f/l2_run/tip.aside_${TS}" && say "tip.commit unreadable: moved the export aside instead"
fi
echo $NEW > /f/l2_run/inputs/TIP_COMMIT && say "TIP_COMMIT = $NEW"
rm -f /f/l2_run/inputs/HOLD_PRE
say "chain A (l2_pre): $(launch 'E:\Projects\TanitAD-artifacts\level2\chain\run_l2_pre.cmd')"
sleep 90
n=0
until [ -f $M/PRE.DONE ] || [ -f $M/PRE.FAILED ]; do
  n=$((n+1)); [ $((n % 10)) -eq 0 ] && say "chain A running ($(mins) min): $(tail -1 /f/l2_run/CHAIN.log 2>/dev/null | cut -c1-160)"
  [ $(mins) -ge 72 ] && { say "chain A still running at 72 min: the gap is nearly over"; break; }
  sleep 60
done
say "chain A: $(ls $M 2>/dev/null | grep -E '^(REPRO|PASS_CTRL|PRE)\.(DONE|FAILED)$' | tr '\n' ' ') at $(mins) min"
# ---- 2. diagnostics while the gap lasts
run_diag() {   # $1 name, rest = command
  local nm=$1; shift
  if [ ! -f $SEQ/V8PROOF_GAP_OK ] || [ $(mins) -ge 62 ]; then say "skip $nm (gap $( [ -f $SEQ/V8PROOF_GAP_OK ] && echo "at $(mins) min" || echo closed))"; return 1; fi
  say "start $nm at $(mins) min"
  "$@"; local rc=$?
  say "$nm rc $rc at $(mins) min"
}
run_diag ctrl_pass_asrun $PY -I $CG 11000 900 -- $PY -I $DG/ctrl_pass_diag.py --mode asrun --out $DG/CTRL_PASS_DIAG_asrun.json >> $DG/ctrl_pass_diag_run.log 2>&1
run_diag pos3d_poison $PY -I $CG 11000 900 -- $PY -I $DG/pos3d_poison.py --out $DG/POS3D_POISON.json >> $DG/pos3d_poison_run.log 2>&1
run_diag ctrl_pass_det env CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -I $CG 11000 900 -- $PY -I $DG/ctrl_pass_diag.py --mode det --out $DG/CTRL_PASS_DIAG_det.json >> $DG/ctrl_pass_diag_run.log 2>&1
# ---- 3. hand the gap back
touch $SEQ/V8PROOF_GAP_DONE && say "V8PROOF_GAP_DONE touched at $(mins) min"
say "EVENT gap driver done"
