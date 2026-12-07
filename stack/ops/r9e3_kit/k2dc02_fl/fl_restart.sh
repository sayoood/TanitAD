#!/bin/bash
# fl_restart.sh [DRY|REAL] <tip40> <REC (12 or 40 hex)> <fl1|fl2> -- MM 4a3d05, 2026-11-30 (derived from k2dc02/d1_restart.sh). THE FAM-1 LATERAL-LEVER RESTART THAT KEEPS E3 UNTOUCHED.
# E3 is DONE (summary.json done + zerograd record) and FAM-1 FAILED: arm K2DC02_<fl>_filled (FL1 first, FL2 only after FL1 fails) is gated and trained from E3's captured step-60,500 ckpt.pt
# (PREREG_FAM1 s3a; stack/scripts/r9_fam1_make_argv.py --fill-fl1 / --fill-fl2 wrote r9e3_K2DC02_<fl>_filled.argv.json, the MM LANDED it, records were bound at REC by prep_flrec.sh / r9_recqueue_fl.sh).
# It runs the FORKED r9gate3_restart.sh (gate3/: study fork maps *_fl1_filled -> refcv9-full-fl1, no dev-box full pinned driver) as   R9_STUDY=e3 R9_PRECHECK_ARMS=<ARM> bash gate3/r9gate3_restart.sh <tip> <ARM> <REC12>.
# NAMING: ARM = K2DC02_<fl>_filled (the filled doc's own file name stem), see FL_LAUNCH_PLAN.md s2. E3's run dir $R/runs/r9e3-K2DC02 is NEVER touched: no resume, no move, no write.
# r9gate3_restart.sh:21 refuses any SHA that is not the remote tip and r9w_ship.sh:88 moves the old $R/launch_tree to launch_tree_aside_<HHMMSS> and overwrites $R/launch_tree.commit (r9w_ship.sh:99). So, like d1_restart.sh,
# THIS SCRIPT first PRESERVES E3's tree by RENAME ($R/launch_tree_e3_<c12> + .commit + .fp), if it is still in place. What still depends on $R/launch_tree: E3's token / manifest (E3 is DONE, nothing relaunches),
# and r9e3_make_read_tree.sh <launch_tree> (E3-READ): the read tree is BUILT from the launch tree + an overlay, then frozen (read_tree_<c12>_e3). If it is not built yet, pass the PRESERVED path to it.
# Nothing is ever deleted here. The old gate3/PAUSE_AT_STEP stamp (30000, E3's early-D1 pause) is RENAMED aside (REAL): chain.sh:135-141 skips it only for *_d1 arms, and the stamp would arm a pause in the FL manifest.
# Guards (DRY lists EVERY failing one, changes nothing, only READS Thor): NOE3DONE, NOCAPTURE (ckpt.pt + config.json + SHA256 + STATUS=CAPTURED), CAPSHA (sha256 of the bytes == the SHA256 file), NOMANIFEST, NOKIT, NOZGCTRL, CHAINLIVE,
#   SUPLIVE, PRIORARM (fl2 only: FL1's run is done), GPULOCK (REAL only), THORDISK, FDISK, THORSHM, NOTIP, NOTHORGIT (the tip is not in Thor's pinned-half git dir), TREEMISMATCH / PRESEXISTS, NORECORDS (records bound at REC),
#   CLOSUREMOVED (a record input changed REC..tip), NOFILLED / NOARM (the filled doc at the tip is the FL arm), NOAPPROVAL (the 10.5 cap, under the _filled name), NOFORK (the kit's forks are landed at the tip), NOZGENV.
# Ends ZZFLRESTART-OKZZ / ZZFLRESTART-DRYENDZZ / ZZFLRESTART-<GUARD>ZZ.
# Test hooks (never set for a real run): R9FL_SSH (command prefix standing in for the ssh to Thor), R9FL_ROOT, R9FL_LOCKF, R9FL_GD, R9FL_BR, R9FL_PY, R9FL_THOR_DF, R9FL_THOR_SHM, R9FL_F_DF, R9FL_DF (the local df command, FDISK only), R9K_LOG, R9FL_SRC=capture|d1rig.
export PATH="/usr/bin:/bin:$PATH"
trap '' INT
MODE=${1:?usage: fl_restart.sh DRY|REAL <tip40> <REC> <fl1|fl2>}; case "$MODE" in DRY|REAL) ;; *) echo "usage: fl_restart.sh DRY|REAL <tip40> <REC> <fl1|fl2>"; exit 2;; esac
TIP=${2:?tip40}; [ ${#TIP} = 40 ] || { echo "tip must be 40 chars"; exit 2; }
RECA=${3:?REC}; case "${#RECA}" in 12|40) ;; *) echo "REC must be 12 or 40 hex chars"; exit 2;; esac
FL=${4:?fl1|fl2}; case "$FL" in fl1|fl2) ;; *) echo "arm must be fl1 or fl2"; exit 2;; esac
SRCMODE=${R9FL_SRC:-capture}; case "$SRCMODE" in capture|d1rig) ;; *) echo "R9FL_SRC must be capture or d1rig"; exit 2;; esac
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
command -v cygpath >/dev/null 2>&1 && HERE=$(cygpath -m "$HERE")   # MM 2026-12-01: Windows python cannot open an MSYS /f/... path once MSYS_NO_PATHCONV=1 (F:/... works for bash and python alike)
S=${R9K_LOG:-F:/refcv9_e3/gate/fl}; mkdir -p "$S" 2>/dev/null; OUT=$S/FL_RESTART_${FL}.txt
GD=${R9FL_GD:-C:/Users/Admin/tanitad-push/.git}; BR=${R9FL_BR:-agent/arch-inf-20260803}; PYX=${R9FL_PY:-C:/Users/Admin/venvs/tanitad/Scripts/python.exe}
V=K2DC02; ARM=${V}_${FL}_filled; PROFILE=refcv9-full-$FL; R=${R9FL_ROOT:-/home/nvidia/r8ns/r9e3}; OUTD=$R/runs/r9e3-K2DC02; RD=stack/ops/runs.d; LOCKF=${R9FL_LOCKF:-/home/nvidia/refcv7_post/thor_gpu.lock}; CAP=10.5
THORGIT=${R9_THOR_GIT_DIR:-$R/gate3/mm_d1/git.git}
if [ "$SRCMODE" = capture ]; then SRCD=$R/fl_src/e3_s60500; SRCF=ckpt.pt; else SRCD=$OUTD; SRCF=ckpt_full_30000.pt; fi
SSHC=${R9FL_SSH:-ssh -n -o BatchMode=yes -o ConnectTimeout=20 tanitad-thor}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT"; }
th() { timeout 90 $SSHC "$1" 2>/dev/null | tr -d '\r'; }
FAILS=0
bad() { say "ZZFLRESTART-$1ZZ $2"; if [ "$MODE" = DRY ]; then FAILS=$((FAILS+1)); else exit "${3:-5}"; fi; }
# the E3 tree fingerprint: sorted "path size" of every non-bytecode file under stack + taniteval, + sha256 of the supervisor and the trainer. SAME STRING as d1_restart.sh / resume_e3.sh (a test pins it).
FPSH="{ find stack taniteval -type f ! -name '*.pyc' ! -name '*.pyo' ! -path '*/__pycache__/*' ! -path '*/.pytest_cache/*' -exec stat -c '%n %s' {} + | LC_ALL=C sort; sha256sum stack/ops/sup_refcv7.sh stack/scripts/refc_v3_train.py; } | sha256sum | cut -c1-64"
say "START (pid $$) mode $MODE tip ${TIP:0:12} REC ${RECA:0:12} arm $ARM profile $PROFILE source $SRCMODE"
# ---- E3 is done, the source is captured -------------------------------------------------------------------------------------------
[ -n "$(th "grep -l '\"done\"[[:space:]]*:[[:space:]]*true' $OUTD/summary.json 2>/dev/null && grep -q '\"zerograd_gate\"' $OUTD/summary.json && test ! -e $OUTD/ZEROGRAD_FAIL.json && echo y")" ] \
  || bad NOE3DONE "E3 is not done: $OUTD/summary.json has no done:true + zerograd_gate record (or ZEROGRAD_FAIL.json exists). The FL arms start only after E3's done-marker (E3's run dir is the matched control and the read's source)"
[ -n "$(th "test -s $SRCD/$SRCF && test -s $SRCD/config.json && test -s $SRCD/SHA256 && echo y")" ] || bad NOCAPTURE "no $SRCD/$SRCF + config.json + SHA256 (the capture writes SHA256 ONLY on success; the gate refuses without it)"
if [ "$SRCMODE" = capture ]; then
  ST=$(th "cat $SRCD/STATUS 2>/dev/null | head -1")
  [ "$ST" = CAPTURED ] || bad NOCAPTURE "$SRCD/STATUS reads '${ST:-absent}', not CAPTURED (MISSED = the PREREG s3a fallback: re-run with R9FL_SRC=d1rig, which also needs a gate-profile change and a re-derived filled doc)"
fi
WANT=$(th "grep -E ' \*?$SRCF\$' $SRCD/SHA256 2>/dev/null | head -1 | cut -c1-64")
GOT=$(th "test -s $SRCD/$SRCF && nice -n 19 sha256sum $SRCD/$SRCF | cut -c1-64")
{ [ ${#WANT} = 64 ] && [ "$WANT" = "$GOT" ]; } || bad CAPSHA "sha256 of $SRCD/$SRCF is '${GOT:0:16}', the SHA256 file records '${WANT:0:16}': the bytes the gate would bind are not the captured ones"
[ -n "$(th "test -s $R/runs.d/r9e3_$V.env && echo y")" ] || bad NOMANIFEST "no $R/runs.d/r9e3_$V.env (E3's manifest: its COMMIT names E3's tree)"
[ -n "$(th "test -s $R/kit/r9w_gsuite_precheck.py && echo y")" ] || bad NOKIT "no $R/kit/r9w_gsuite_precheck.py on Thor (ship the kit once: r9w_ship.sh kit under R9W_ROOT=$R)"
[ -n "$(th "test -s $R/gate3/zerograd_controls.env && echo y")" ] || bad NOZGCTRL "no $R/gate3/zerograd_controls.env (the chain STOPs without it)"
MC=$(th "sed -n 's/^export COMMIT=//p' $R/runs.d/r9e3_$V.env"); LC=$(th "cat $R/launch_tree.commit 2>/dev/null")
[ ${#MC} = 40 ] || bad NOMANIFEST "E3's manifest COMMIT '${MC:0:12}' is not 40 chars"
PRES=$R/launch_tree_e3_${MC:0:12}
NCH=$(th "n=0; for p in \$(ps -eo pid,args | awk '/[k]it\\/r9gate3_chain.sh/ {print \$1}'); do [ \"\$(readlink /proc/\$p/cwd)\" = $R ] && n=\$((n+1)); done; echo \$n")
[ "$NCH" = 0 ] || bad CHAINLIVE "'$NCH' gate3 chain process(es) with cwd $R (a chain from an earlier arm must have ended; a failed ssh reads as non-0 here too)" 7
NSUP=$(th "ps -eo pid,args | awk -v p=$R/launch_tree 'index(\$0,p) && /[s]up_refcv7/' | wc -l")
[ "$NSUP" = 0 ] || bad SUPLIVE "'$NSUP' sup_refcv7 process(es) run from $R/launch_tree: an arm is still training on this root" 7
if [ "$FL" = fl2 ]; then
  [ -n "$(th "grep -l '\"done\"[[:space:]]*:[[:space:]]*true' $R/runs/r9e3-K2DC02-fl1/summary.json 2>/dev/null")" ] || bad PRIORARM "FL2 starts only after FL1 ran to its end and failed: $R/runs/r9e3-K2DC02-fl1/summary.json is not done"
fi
[ "$MODE" = DRY ] || [ -n "$(th "flock -n $LOCKF true && echo FREE")" ] || bad GPULOCK "the Thor GPU lock is held" 7
TG=$(th "df -BG --output=avail ${R9FL_THOR_DF:-/} | tail -1" | tr -d ' G')
[ "$TG" -ge 22 ] 2>/dev/null || bad THORDISK "Thor / free '${TG}' GB < 22 (the Thor pinned half keeps an 18 GB floor; the explore smoke checkpoints are ~4 GB; sweep MY dead scratch first, never another session's)"
FG=$(${R9FL_DF:-df} -BG ${R9FL_F_DF:-/f} | awk 'NR==2 {gsub("G","",$4); print $4}')
[ "$FG" -ge 10 ] 2>/dev/null || bad FDISK "F: free '${FG}' GB < 10 (the suite plan export + the complement work dirs)"
SH=$(th "df -BG --output=used ${R9FL_THOR_SHM:-/dev/shm} | tail -1" | tr -d ' G')
[ "$SH" -le 5 ] 2>/dev/null || bad THORSHM "Thor /dev/shm holds '${SH}' GB (> 5): orphan torch_* segments starve the gate smoke; attribute and sweep first"
# E3's tree: in place (launch_tree.commit == COMMIT), or already preserved (an earlier FL / D1 restart ran)
STATE=""
if [ -n "$MC" ] && [ "$LC" = "$MC" ]; then
  [ -z "$(th "test -e $PRES && echo y")" ] || bad PRESEXISTS "$PRES exists while $R/launch_tree is still E3's tree: inspect, never overwritten" 9
  STATE=INPLACE
elif [ -n "$MC" ] && [ -n "$(th "test -d $PRES && test -s $PRES.fp && test \"\$(cat $PRES.commit)\" = $MC && echo y")" ]; then
  [ "$(th "cd $PRES && $FPSH")" = "$(th "cat $PRES.fp")" ] || bad TREEMISMATCH "$PRES content does not match its recorded fingerprint" 9
  STATE=PRESERVED
else bad TREEMISMATCH "E3's tree (${MC:0:12}) is neither at $R/launch_tree (commit ${LC:0:12}) nor preserved at $PRES" 9; fi
say "E3 tree state: ${STATE:-none} (E3 COMMIT ${MC:0:12}, launch_tree.commit ${LC:0:12}, preserved path $PRES)"
[ -z "$(th "test -e $R/gate3/PAUSE_AT_STEP && echo y")" ] || say "NOTE $R/gate3/PAUSE_AT_STEP exists: REAL renames it aside (the chain would arm a pause at that step in the FL manifest)"
# ---- the tip, the closure, the filled doc, its cost approval, its records ----------------------------------------------------------
git --git-dir=$GD fetch -q origin $BR || bad NOTIP "git fetch origin $BR failed" 10
RT=$(git --git-dir=$GD ls-remote origin $BR | cut -c1-40)
[ "$RT" = "$TIP" ] || bad NOTIP "the remote tip is ${RT:0:12}, not ${TIP:0:12} (r9gate3_restart.sh:21 would refuse): pass the current tip" 10
git --git-dir=$GD cat-file -e "$TIP^{commit}" 2>/dev/null || bad NOTIP "tip ${TIP:0:12} not in the mirror" 10
[ -n "$(th "git --git-dir=$THORGIT cat-file -e $TIP^{commit} 2>/dev/null && echo y")" ] || bad NOTHORGIT "Thor's pinned-half git dir $THORGIT does not hold ${TIP:0:12} (send the incremental pack and set refs/heads/tip first: FL_LAUNCH_PLAN.md step 6)" 10
REC=$(git --git-dir=$GD rev-parse "$RECA^{commit}" 2>/dev/null); [ ${#REC} = 40 ] || bad NORECORDS "REC $RECA is not a commit in the mirror" 6
RC12=${REC:0:12}
if [ ${#REC} = 40 ]; then
  # the SAME record-input list as prep_flrec.sh (a test pins it): the FILLED doc + its approval + the model / harness closure + r9e1_bind.sh
  CLOSED=1
  git --git-dir=$GD diff --quiet $REC $TIP -- $RD/r9e3_$ARM.argv.json $RD/r9e3_$ARM.pi_cost_approval.json \
      stack/scripts/map_hires_overfit.py stack/scripts/g_box_overfit.py stack/scripts/refc_v3_train.py stack/tanitad taniteval || CLOSED=0
  NC=$(git --git-dir=$GD diff $REC $TIP -- stack/ops/r9e1_bind.sh | grep -E '^[+-][^+-]' | grep -v -E '^[+-][[:space:]]*#' | wc -l)
  [ "$NC" = 0 ] || CLOSED=0
  [ "$CLOSED" = 1 ] || bad CLOSUREMOVED "a record input changed $RC12..${TIP:0:12} (the filled doc, its approval, the model / harness closure or r9e1_bind.sh non-comment lines): the records at $RC12 do not fit the tip. Re-bind at a commit whose closure equals the tip's: prep_flrec.sh REAL <REC40> $FL, then re-run this with that REC" 6
fi
QS=$R/logs/recqfl_${RC12}_$FL.status
[ "$(th "grep -c ' $ARM-RECORDS-READY at $RC12 ' $QS 2>/dev/null")" -ge 1 ] 2>/dev/null || bad NORECORDS "the records queue has no '$ARM-RECORDS-READY at $RC12' line in $QS: no records for $ARM at that REC (prep_flrec.sh REAL $RC12 $FL, then wait for ZZRECFL-DONEZZ)" 6
git --git-dir=$GD show "$TIP:$RD/r9e3_$ARM.pi_cost_approval.json" 2>/dev/null | grep -q "\"max_s_per_step\": $CAP," || bad NOAPPROVAL "no $RD/r9e3_$ARM.pi_cost_approval.json with the $CAP cap at $TIP (the gate derives the approval path from the ARM name, so the _filled-named copy must be landed; without it the cost rule would apply silently)" 14
if git --git-dir=$GD cat-file -e "$TIP:$RD/r9e3_$ARM.argv.json" 2>/dev/null; then
  GR=$(git --git-dir=$GD show "$TIP:$RD/r9e3_$ARM.argv.json" 2>/dev/null | "$PYX" -I "$HERE/fl_argv_guard.py" - $FL $SRCMODE 2>&1 | tr -d '\r' | head -3 | tr '\n' ' ')
  [ -z "$GR" ] || bad NOARM "r9e3_$ARM.argv.json at $TIP is not the filled $FL arm: $GR" 14
else bad NOFILLED "the filled doc $RD/r9e3_$ARM.argv.json is not landed at $TIP (records and the gate bind the WHOLE argv sha256: it must be landed BEFORE the records, and r9gate3_restart.sh ships the tip's tree)" 14; fi
for f in stack/ops/r9e3_kit/k2dc02_fl/gate3/r9gate3_restart.sh stack/ops/r9e3_kit/k2dc02_fl/gate3/r9gate3_study.sh stack/ops/r9e3_kit/k2dc02_fl/gate3/r9gate3_thor_pinned_half.sh stack/ops/r9e3_kit/k2dc02_fl/gate3/r9gate3_devbox_complement.sh stack/ops/r9e3_kit/k2dc02_fl/fl_pinned_split.sh; do
  git --git-dir=$GD cat-file -e "$TIP:$f" 2>/dev/null || bad NOFORK "no $f at $TIP: the FL kit is not landed at the tip (the restart extracts stack/ops of the tip and runs the fork from it)" 14; done
git --git-dir=$GD cat-file -e "$TIP:stack/ops/r9e1_gate3/r9gate3_zg_env.sh" 2>/dev/null || bad NOZGENV "no r9gate3_zg_env.sh at $TIP" 14
if [ "$MODE" = DRY ]; then say "ZZFLRESTART-DRYENDZZ tip ${TIP:0:12} $ARM: $FAILS failing guard(s); E3 tree $STATE; nothing preserved, shipped or restarted"; exit 0; fi
# ---- REAL: 1. kit at the tip (verified blob by blob)  2. PRESERVE E3's tree, rename the spent pause stamp  3. the FL restart  4. wait for the suite -------------------------
D=${R9FL_KITROOT:-/f/refcv9_e3/gate}/r9restart_${FL}_${TIP:0:7}
[ -e "$D" ] && { say "ZZFLRESTART-KITEXISTSZZ $D already exists"; exit 9; }
mkdir -p "$D" && git --git-dir=$GD -c core.autocrlf=false archive $TIP stack/ops | tar -x -C "$D" || { say "ZZFLRESTART-KITZZ archive"; exit 9; }
BAD=0
while read -r mode typ blob path; do
  [ "$(git --git-dir=$GD hash-object --no-filters "$D/$path")" = "$blob" ] || { say "blob mismatch $path"; BAD=1; }
done < <(git --git-dir=$GD ls-tree -r $TIP stack/ops/r9e1_gate3 stack/ops/r9e3_kit/k2dc02_fl)
[ "$BAD" = 0 ] || { say "ZZFLRESTART-KITZZ blob mismatch"; exit 9; }
if [ "$STATE" = INPLACE ]; then
  FP=$(th "cd $R/launch_tree && $FPSH"); [ ${#FP} = 64 ] || { say "ZZFLRESTART-FPZZ fingerprint of $R/launch_tree failed"; exit 9; }
  th "echo $FP > $PRES.fp && echo $MC > $PRES.commit && echo ok" | grep -q ok || { say "ZZFLRESTART-PRESERVEZZ could not write the sidecars"; exit 9; }
  th "mv $R/launch_tree $PRES && test -d $PRES && echo moved" | grep -q moved || { say "ZZFLRESTART-PRESERVEZZ rename failed"; exit 9; }
  say "PRESERVED E3's tree: $R/launch_tree -> $PRES (commit ${MC:0:12}, fp ${FP:0:16}); sidecars $PRES.commit $PRES.fp"
fi
if [ -n "$(th "test -e $R/gate3/PAUSE_AT_STEP && echo y")" ]; then
  PS=$R/gate3/PAUSE_AT_STEP.e3_spent_$(date -u +%Y%m%dT%H%M%S)
  th "mv $R/gate3/PAUSE_AT_STEP $PS && echo moved" | grep -q moved && say "renamed the spent pause stamp: $R/gate3/PAUSE_AT_STEP -> $PS" || { say "ZZFLRESTART-PAUSESTAMPZZ could not rename the pause stamp"; exit 9; }
fi
say "kit $D verified; restarting [$ARM] REC12 $RC12 study e3 at ${TIP:0:12}"
R9_STUDY=e3 R9_PRECHECK_ARMS="$ARM" bash "$D/stack/ops/r9e3_kit/k2dc02_fl/gate3/r9gate3_restart.sh" "$TIP" "$ARM" $RC12 > "$D/restart.out" 2>&1
tail -3 "$D/restart.out" | cut -c1-240 | tee -a "$OUT"
if grep -q "ZZR9GATE3-RESTART-OKZZ ${TIP:0:12}" "$D/restart.out"; then
  C12=${TIP:0:12}; t0=$(date +%s)
  while :; do
    ST=$(th "awk '/ START commit $C12 /{f=1} f' $R/gate3/CHAIN_STATUS.txt | grep -E ' (SUITE-STARTED|STOP-[A-Z0-9-]+) ' | tail -1")
    case "$ST" in
      *" STOP-"*) say "ZZFLRESTART-CHAINSTOPZZ $(echo "$ST" | cut -c1-200)"; exit 11;;
      *SUITE-STARTED*) say "suite started: $(echo "$ST" | cut -c1-120)"; break;;
    esac
    [ $(( $(date +%s) - t0 )) -gt 5400 ] && { say "ZZFLRESTART-NOSUITEZZ no SUITE-STARTED in 90 min"; exit 12; }
    sleep 60
  done
  say "ZZFLRESTART-OKZZ ${TIP:0:12} [$ARM]: chain armed (explore gate, suite, then stage E waits for the split pinned evidence: run  bash $D/stack/ops/r9e3_kit/k2dc02_fl/fl_pinned_split.sh REAL ${TIP} $FL ). E3's tree is preserved at $PRES"
  exit 0
fi
# a refusal BEFORE the ship leaves no launch_tree: put E3's tree back (rename, never a copy over something)
if [ "$STATE" = INPLACE ] && [ -z "$(th "test -e $R/launch_tree && echo y")" ]; then
  th "mv $PRES $R/launch_tree && echo back" | grep -q back && say "restart refused before the ship: E3's tree is back at $R/launch_tree (preserve sidecars kept)"
fi
say "ZZFLRESTART-REFUSEDZZ (see $D/restart.out; if launch_tree is now the FL tree, E3's is at $PRES)"; exit 8
