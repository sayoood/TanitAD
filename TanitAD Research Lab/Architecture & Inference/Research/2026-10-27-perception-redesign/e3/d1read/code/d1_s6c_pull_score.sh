#!/bin/bash
# d1_s6c_pull_score.sh [DRY] -- MM 4a3d05, 2026-11-29: the DEV-BOX half of the refcv9 D1 early read (r9e3-K2DC02-d1 vs r9e2-K2DC02).
# Derived from e2_s6c_pull_score_k2dc02cl.sh (2026-11-22, the POST-boxfix wrapper: it exports r9_e1_eval.py + stack/tanitad). Changes, nothing else:
#   OUT = /home/nvidia/r8ns/r9e3/runs/D1_READ; D = F:/refcv9_e3/d1_read_K2DC02; ssh host tanitad-thor-wifi; the pull adds D1_ROLE_MAP.json;
#   the code is exported from 57abcfe2 = the Thor read tree's commit (read_tree_57abcfe2bb8d_d1), not the moving tip, and adds stack/ops/r9d1_read + r9_d1_verdict.py;
#   it runs r9d1_s6c_resume.sh (s6c_dev x4 -> r9d1_inputs.py -> r9_d1_verdict.py). EXIT = the resume's: 0 CONTINUE | 1 STOP-DIAGNOSE | 2 REFUSED | 3 abort | 4 refused to start;
#   6 = this wrapper refused (no AWAIT marker, disk, pull mismatch). DRY: no pull; exports the code and runs the resume with R9E2_DRY=1.
export PATH="/usr/bin:/bin:$PATH"
MODE=${1:-}
OUT=/home/nvidia/r8ns/r9e3/runs/D1_READ
D=/f/refcv9_e3/d1_read_K2DC02; GD=C:/Users/Admin/tanitad-push/.git
T=57abcfe2bb8dcc6cafb8668518512823dde9c9ac
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
LOG=C:/Users/Admin/AppData/Local/Temp/claude/4ac3a056b343bb35/4a3d05c7-0ead-4eba-a77c-659814aeb9bf/scratchpad/AUTO_D1S6C_K2DC02.txt
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
th() { timeout 120 ssh -n -o ConnectTimeout=20 tanitad-thor-wifi "$1" 2>/dev/null | tr -d '\r'; }
die() { say "ZZD1S6C-$1ZZ $2"; exit 6; }
say "START (pid $$) mode ${MODE:-REAL}"
AW=$(th "grep -c 'AWAIT-S6C' $OUT/ROLL_STATUS.txt")
if [ "$MODE" != DRY ]; then
  [ "${AW:-0}" -ge 1 ] 2>/dev/null || die NOAWAIT "no AWAIT-S6C in $OUT/ROLL_STATUS.txt: $(th "tail -2 $OUT/ROLL_STATUS.txt" | tr '\n' ' ' | cut -c1-200)"
  [ -e "$D/pull" ] && die EXISTS "$D/pull already exists (a previous pull): MM"
  NEED=$(th "du -sm $OUT/read $OUT/E2_K2_mapsel $OUT/E2_K0_mapsel | awk '{s+=\$1} END {print s}'")
  mkdir -p "$D" || die MKDIR "$D"
  FREE=$(df -BM "$D" | awk 'NR==2 {gsub("M","",$4); print $4}')
  [ -n "$NEED" ] && [ "$FREE" -gt $((NEED + 3000)) ] 2>/dev/null || die CDISK "$D drive free ${FREE} MB, pull needs ${NEED} MB + 3 GB margin"
  say "AWAIT-S6C present; pulling ${NEED} MB to $D (F: free ${FREE} MB)"
  mkdir -p "$D/pull" || die MKDIR "$D/pull"
  th "cd $OUT && find read E2_K2_mapsel E2_K0_mapsel D1_ROLE_MAP.json -type f -print0 | sort -z | xargs -0 sha256sum" > "$D/thor.sha256"
  [ -s "$D/thor.sha256" ] || die THORSHA "no sha256 list from Thor"
  grep -q ' D1_ROLE_MAP.json$' "$D/thor.sha256" || die NOROLEMAP "Thor has no $OUT/D1_ROLE_MAP.json"
  timeout 3600 ssh -n -o ConnectTimeout=20 tanitad-thor-wifi "cd $OUT && tar -cf - read E2_K2_mapsel E2_K0_mapsel D1_ROLE_MAP.json" | tar --force-local -xf - -C "$D/pull" || die PULL "tar stream failed"
  (cd "$D/pull" && sha256sum -c --quiet "$D/thor.sha256") > "$D/sha_check.txt" 2>&1 || die PULLSHA "sha256 mismatch: $(head -3 "$D/sha_check.txt" | tr '\n' ' ')"
  say "pull verified: $(wc -l < "$D/thor.sha256") files sha256-equal"
else
  say "DRY: AWAIT-S6C count on Thor = ${AW:-none} (expected 0 before the read); no pull"
  mkdir -p "$D" || die MKDIR "$D"
fi
git --git-dir=$GD cat-file -e "$T^{commit}" || die TIP "$T not in the mirror"
INC="FlyWheels/TanitAD_EvalFlyWheel/incoming"; SPL="TanitAD Research Lab/Architecture & Inference/Research/2026-10-27-perception-redesign/e0/DEV_HOLD_SPLIT.json"
C="$D/code_${T:0:12}"
if [ ! -d "$C" ]; then
  mkdir -p "$C" && git --git-dir=$GD -c core.autocrlf=false archive $T stack/ops/r9e2_read stack/ops/r9d1_read stack/scripts/r9_e2_verdict.py stack/scripts/r9_d1_verdict.py stack/scripts/r9_e1_eval.py stack/tanitad taniteval \
    "$INC/2026-10-25-refcv9-mapsel" "$INC/2026-10-25-refcv9-l2" "$SPL" | tar --force-local -x -C "$C" || die EXPORT "git archive $T"
  BAD=0
  while read -r mode typ blob path; do [ "$(git --git-dir=$GD hash-object --no-filters "$C/$path")" = "$blob" ] || { say "blob mismatch $path"; BAD=1; }; done \
    < <(git --git-dir=$GD ls-tree -r $T stack/ops/r9e2_read stack/ops/r9d1_read stack/scripts/r9_e2_verdict.py stack/scripts/r9_d1_verdict.py stack/scripts/r9_e1_eval.py stack/tanitad taniteval "$INC/2026-10-25-refcv9-mapsel/code")
  [ "$BAD" = 0 ] || die EXPORT "blob mismatch"
fi
W() { cygpath -w "$1"; }
export R9E2_RD="$(W "$D/pull/read")" R9E2_MS_ROOT="$(W "$D/pull")" R9E2_SPLIT="$(W "$C/$SPL")" R9E2_MAPSEL_CODE="$(W "$C/$INC/2026-10-25-refcv9-mapsel/code")"
export R9E2_OPS="$(W "$C/stack/ops/r9e2_read")" R9D1_OPS="$(W "$C/stack/ops/r9d1_read")" R9D1_VERDICT="$(W "$C/stack/scripts/r9_d1_verdict.py")" R9D1_ROLE_MAP="$(W "$D/pull/D1_ROLE_MAP.json")"
export R9E2_L2_CODE="$(W "$C/$INC/2026-10-25-refcv9-l2/code")" R9E2_PY="$PY"
export PYTHONPATH="$(W "$C/stack");$(W "$C/stack/scripts");$(W "$C/taniteval")" PYTHONIOENCODING=utf-8
[ "$MODE" = DRY ] && export R9E2_DRY=1
# dev-box commit guard (memory devbox-commit-limit-oom): start only with commit free >= 5.5 GB, re-checked every 300 s, at most 8 h; skipped in DRY.
if [ "$MODE" != DRY ]; then
  CW=0
  while :; do
    CF=$(powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1KB)" 2>/dev/null | tr -d '\r ')
    [ -n "$CF" ] && [ "$CF" -ge 5632 ] 2>/dev/null && break
    [ $CW -ge 96 ] && die COMMITLOW "dev-box commit free ${CF:-unreadable} MB < 5632 MB for 8 h: S6c not started (pull is on F:, re-run this script)"
    [ $((CW % 12)) = 0 ] && say "commit free ${CF:-unreadable} MB < 5632 MB: waiting (300 s polls, 8 h max)"
    CW=$((CW + 1)); sleep 300
  done
  say "commit free $CF MB >= 5632 MB"
fi
say "code $C ($T); running r9d1_s6c_resume.sh${R9E2_DRY:+ (DRY)}"
bash "$C/stack/ops/r9d1_read/r9d1_s6c_resume.sh" > "$D/s6c_resume${R9E2_DRY:+_dry}.log" 2>&1 < /dev/null; RC=$?
tail -4 "$D/s6c_resume${R9E2_DRY:+_dry}.log" | cut -c1-240 | tee -a "$LOG"
say "ZZD1S6C-END rc $RC (0 CONTINUE / 1 STOP-DIAGNOSE / 2 REFUSED / 3 abort / 4 refused) log $D/s6c_resume${R9E2_DRY:+_dry}.log"
exit $RC
