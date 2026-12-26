#!/bin/bash
# fl_pinned_split.sh [DRY|REAL] <C40> <fl1|fl2> -- MM 4a3d05, 2026-11-30. DEV-BOX driver of the SPLIT pinned check (G-SUITE-PINNED, Thor half + dev-box complement) of a FAM-1 FL arm K2DC02_<fl>_filled.
# D1's two halves were chained by two scratchpad scripts (thor_ph_trigger.sh, devbox_dc_waiter.sh); this is the committed equivalent for the FL arms, using the FORKED half scripts (gate3/: the arm's own profile
# refcv9-full-fl1 / -fl2 instead of the literal refcv9-full-d1). It needs launch_gate.PINNED_SPLIT_PROFILES to admit that profile (landed separately by the MM; until then the gate itself refuses).
# REAL, in order:  1. wait for the chain's SUITE-BOUND after `START commit <c12>` in $R/gate3/CHAIN_STATUS.txt (a STOP line ends it)
#   2. start the Thor half DETACHED on Thor (R9_THOR_GIT_DIR = a git dir holding C40, CPU only, no GPU lock) and wait for ZZR9PH-<ARM>-OKZZ / -FAILZZ in $R/pinned_half_<c12>_<ARM>/status.txt (~27 min MEASURED on D1)
#   3. wait for COMMIT headroom >= 5,632 MB on the dev box (the shared dev box; fl_commit_free.py), then run the complement in the foreground (~36 min MEASURED on D1: 2,188 s), work dirs on F:
#      (R9_COMPLEMENT_W / R9_COMPLEMENT_SW), which merges, ships and sha256-verifies $R/devbox_evidence_<c12>_<ARM>/evidence/G-SUITE-PINNED.json -- the file chain stage E waits for (PINNED_WAIT_S 14,400 s after SUITE-BOUND).
# Launch it DETACHED (it outlives the session): WMI CreateFlags 0x08000200 on  cmd /c "<bash> -c 'bash fl_pinned_split.sh REAL <C40> <fl> < NUL > <log> 2>&1'"  (FL_LAUNCH_PLAN.md step 8).
# Guards (DRY lists every failing one, changes nothing, only READS Thor): NOFORK (the forked half scripts beside this file), NOCOMMIT (C40 not in the mirror), NOTREE (Thor's launch_tree.commit is not C40: the chain is on another tree),
#   NOCHAIN (no `START commit <c12>` yet: expected before the restart), NOTHORGIT (Thor's git dir does not hold C40), NOPYTEST (no pytest side folder on Thor), THORDISK (< 18 GB), WORKDISK (< 6 GB on a work drive), MEMGATE (commit headroom < 5,632 MB).
# Ends ZZFLPINNED-OKZZ / ZZFLPINNED-DRYENDZZ / ZZFLPINNED-<GUARD>ZZ.
# Test hooks (never set for a real run): R9FL_SSH, R9FL_ROOT, R9FL_GD, R9FL_PY, R9FL_COMMIT_FREE_MB, R9FL_THOR_DF, R9FL_STAGE, R9K_LOG, R9_COMPLEMENT_W, R9_COMPLEMENT_SW.
export PATH="/usr/bin:/bin:$PATH"
trap '' INT
MODE=${1:?usage: fl_pinned_split.sh DRY|REAL <C40> <fl1|fl2>}; case "$MODE" in DRY|REAL) ;; *) echo "usage: fl_pinned_split.sh DRY|REAL <C40> <fl1|fl2>"; exit 2;; esac
C40=${2:?C40}; [ ${#C40} = 40 ] || { echo "C40 must be 40 chars"; exit 2; }
FL=${3:?fl1|fl2}; case "$FL" in fl1|fl2) ;; *) echo "arm must be fl1 or fl2"; exit 2;; esac
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; C12=${C40:0:12}
command -v cygpath >/dev/null 2>&1 && HERE=$(cygpath -m "$HERE")   # MM 2026-12-01: Windows python cannot open an MSYS /f/... path once MSYS_NO_PATHCONV=1 (F:/... works for bash and python alike)
V=K2DC02; ARM=${V}_${FL}_filled; R=${R9FL_ROOT:-/home/nvidia/r8ns/r9e3}; GD=${R9FL_GD:-C:/Users/Admin/tanitad-push/.git}; PYX=${R9FL_PY:-C:/Users/Admin/venvs/tanitad/Scripts/python.exe}
THORGIT=${R9_THOR_GIT_DIR:-$R/gate3/mm_d1/git.git}; PYT=${R9_THOR_PYTEST_PATH:-/home/nvidia/refcv8_audit/pyt}; STAGE=${R9FL_STAGE:-F:/refcv9_e3/gate}; MEMFLOOR=5632
export R9_COMPLEMENT_W=${R9_COMPLEMENT_W:-F:/q/flpw}; export R9_COMPLEMENT_SW=${R9_COMPLEMENT_SW:-F:/q/e3flc}
S=${R9K_LOG:-F:/refcv9_e3/gate/fl}; mkdir -p "$S" 2>/dev/null; OUT=$S/FL_PINNED_${FL}.txt
SSHC=${R9FL_SSH:-ssh -n -o BatchMode=yes -o ConnectTimeout=20 tanitad-thor}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT"; }
th() { timeout 90 $SSHC "$1" 2>/dev/null | tr -d '\r'; }
FAILS=0
bad() { say "ZZFLPINNED-$1ZZ $2"; if [ "$MODE" = DRY ]; then FAILS=$((FAILS+1)); else exit "${3:-5}"; fi; }
memfree() { if [ -n "${R9FL_COMMIT_FREE_MB:-}" ]; then echo "$R9FL_COMMIT_FREE_MB"; else "$PYX" -I "$HERE/fl_commit_free.py" 2>/dev/null | tr -d '\r'; fi; }
free_gb() { df -BG "$1" 2>/dev/null | awk 'NR==2 {gsub("G","",$4); print $4}'; }
say "START (pid $$) mode $MODE C40 $C12 arm $ARM"
for f in gate3/r9gate3_thor_pinned_half.sh gate3/r9gate3_devbox_complement.sh gate3/r9gate3_study.sh fl_commit_free.py; do [ -s "$HERE/$f" ] || bad NOFORK "no $HERE/$f"; done
git --git-dir=$GD cat-file -e "$C40^{commit}" 2>/dev/null || bad NOCOMMIT "$C12 is not a commit in the mirror (git fetch it first)" 10
[ "$(th "cat $R/launch_tree.commit 2>/dev/null")" = "$C40" ] || bad NOTREE "Thor's $R/launch_tree.commit is not $C12 (the chain gates another tree; the halves must run on the chain's commit)" 10
[ "$(th "grep -c ' START commit $C12 ' $R/gate3/CHAIN_STATUS.txt 2>/dev/null")" -ge 1 ] 2>/dev/null || bad NOCHAIN "no ' START commit $C12 ' in $R/gate3/CHAIN_STATUS.txt (expected before fl_restart.sh REAL; REAL waits for it only after the restart)" 10
[ -n "$(th "git --git-dir=$THORGIT cat-file -e $C40^{commit} 2>/dev/null && echo y")" ] || bad NOTHORGIT "Thor's git dir $THORGIT does not hold $C12 (FL_LAUNCH_PLAN.md step 6)" 10
[ -n "$(th "test -f $PYT/pytest/__init__.py && echo y")" ] || bad NOPYTEST "no pytest under $PYT on Thor (every pinned child would end 'No module named pytest')" 10
TG=$(th "df -BG --output=avail ${R9FL_THOR_DF:-/} | tail -1" | tr -d ' G')
[ "$TG" -ge 18 ] 2>/dev/null || bad THORDISK "Thor / free '${TG}' GB < 18 (the Thor half's own floor; its ~14 GB archive is deleted at its end)" 10
for P in "${R9_COMPLEMENT_W:0:2}/" "${R9_COMPLEMENT_SW:0:2}/"; do
  FG=$(free_gb "$P"); [ -n "$FG" ] && [ "$FG" -ge 6 ] 2>/dev/null || bad WORKDISK "only '${FG}' GB free on $P (the complement's floor is 6; work dirs $R9_COMPLEMENT_W and $R9_COMPLEMENT_SW)" 10; done
MF=$(memfree); [ -n "$MF" ] && [ "$MF" -ge "$MEMFLOOR" ] 2>/dev/null || bad MEMGATE "dev-box commit headroom '${MF}' MB < $MEMFLOOR (shared box: another session's queue is running; REAL waits for it, DRY only reports)" 10
if [ "$MODE" = DRY ]; then say "ZZFLPINNED-DRYENDZZ $C12 $ARM: $FAILS failing guard(s); nothing started"; exit 0; fi
# ---- REAL ---------------------------------------------------------------------------------------------------------------------------
t0=$(date +%s)
while :; do   # 1. SUITE-BOUND after this commit's START
  ST=$(th "awk '/ START commit $C12 /{f=1} f' $R/gate3/CHAIN_STATUS.txt | grep -E ' (SUITE-BOUND|STOP-[A-Z0-9-]+) ' | tail -1")
  case "$ST" in
    *" STOP-"*) say "ZZFLPINNED-CHAINSTOPZZ $(echo "$ST" | cut -c1-200)"; exit 11;;
    *SUITE-BOUND*) say "suite bound: $(echo "$ST" | cut -c1-120)"; break;;
  esac
  [ $(( $(date +%s) - t0 )) -gt 14400 ] && { say "ZZFLPINNED-NOSUITEZZ no SUITE-BOUND in 4 h"; exit 12; }
  sleep 60
done
PH=$R/pinned_half_${C12}_${ARM}   # 2. the Thor half, detached on Thor
[ -z "$(th "test -e $PH/status.txt && echo y")" ] || { say "ZZFLPINNED-PHEXISTSZZ $PH/status.txt exists: an earlier half ran at this commit (inspect, then move $PH aside)"; exit 9; }
th "cd $R && R9_THOR_GIT_DIR=$THORGIT R9_THOR_PYTEST_PATH=$PYT nohup setsid bash $R/launch_tree/stack/ops/r9e3_kit/k2dc02_fl/gate3/r9gate3_thor_pinned_half.sh $C40 $ARM > $R/logs/fl_pinned_half_${C12}_${ARM}.out 2>&1 < /dev/null & sleep 2; echo started" | grep -q started || { say "ZZFLPINNED-PHSTARTZZ the Thor half did not start"; exit 13; }
say "Thor half started ($PH)"
t0=$(date +%s)
while :; do
  PM=$(th "grep -E 'ZZR9PH-${ARM}-(OK|FAIL)ZZ' $PH/status.txt 2>/dev/null | tail -1")
  case "$PM" in
    *-FAILZZ*) say "ZZFLPINNED-PHFAILZZ $(echo "$PM" | cut -c1-200)"; exit 14;;
    *-OKZZ*) say "Thor half OK: $(echo "$PM" | cut -c1-160)"; break;;
  esac
  [ $(( $(date +%s) - t0 )) -gt 16200 ] && { say "ZZFLPINNED-PHTIMEOUTZZ no Thor-half marker in 4.5 h"; exit 15; }
  sleep 60
done
t0=$(date +%s)   # 3. the memgate, then the complement
while :; do
  MF=$(memfree); [ -n "$MF" ] && [ "$MF" -ge "$MEMFLOOR" ] 2>/dev/null && break
  [ $(( $(date +%s) - t0 )) -gt 7200 ] && { say "ZZFLPINNED-MEMGATEZZ commit headroom stayed below $MEMFLOOR MB for 2 h (last '${MF}')"; exit 16; }
  sleep 60
done
say "commit headroom ${MF} MB >= $MEMFLOOR: starting the complement"
bash "$HERE/gate3/r9gate3_devbox_complement.sh" "$C40" "$ARM"
if [ "$(tail -1 "$STAGE/complement_status.txt" 2>/dev/null | grep -c "ZZR9DC-${ARM}-OKZZ")" = 1 ]; then
  say "ZZFLPINNED-OKZZ $C12 [$ARM]: merged G-SUITE-PINNED shipped to $R/devbox_evidence_${C12}_${ARM}/ (chain stage E picks it up)"; exit 0
fi
say "ZZFLPINNED-DCFAILZZ the complement did not end ZZR9DC-${ARM}-OKZZ (read $STAGE/complement_status.txt and $STAGE/devbox_complement_${C12}_${ARM}.log)"; exit 17
