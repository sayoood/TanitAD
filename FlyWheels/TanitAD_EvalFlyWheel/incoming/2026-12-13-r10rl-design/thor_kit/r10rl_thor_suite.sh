#!/usr/bin/env bash
# r10rl_thor_suite.sh -- the R10-RL launch tree launch_tree_r10rl_<c12>, precheck profile r10rl-veto (MM 2026-12-22): r10s3_thor_suite.sh with the tree, profile and scratch names changed; its helpers are read from that kit.
# The commit comes from A1XS_COMMIT (no default). Refuses while a trainer's supervisor runs on Thor.
#   A1XS_COMMIT=<C> bash r10s3_thor_suite.sh --dry-run     builds + proves the plan locally, READS Thor (ls/cat/md5/df/kill -0 only), prints the Thor commands, writes NOTHING on Thor
#   A1XS_COMMIT=<C> bash r10s3_thor_suite.sh               the same, then mkdir + scp + blob-verify + start a1x_thor_suite_run.sh detached on Thor
# Result (Thor): /home/nvidia/r8ns/nt/suite_<c12> /suite_bound.json  (read by r10s3_thor_modes.sh gate)
# REFUSES (exit 10, marker ZZA1XSUITE-REFUSEDZZ): a training supervisor is alive; the suite folder already exists; the plan does not equal commit C; the Thor
# runner differs from C's blob; Thor / has < 8 GB free.  Dev box: CPU only.  Scratch: C:/Users/Admin/r10rl_suite_work (deleted at the end unless --keep).
set -u
export CUDA_VISIBLE_DEVICES=-1 MSYS_NO_PATHCONV=1 PYTHONDONTWRITEBYTECODE=1
DRY=0; KEEP=0
for a in "$@"; do case "$a" in --dry-run) DRY=1;; --keep) KEEP=1;; *) echo "REFUSED: unknown argument $a"; exit 2;; esac; done
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../2026-12-14-r10s3-gate-suites" && pwd -W)"
C=${A1XS_COMMIT:?the S3 commit, 40 characters}; C12=${C:0:12}
REPO=C:/Users/Admin/tanitad-push; GD="$REPO/.git"
DEVPY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
HOST=tanitad-thor-wifi
G=/home/nvidia/r8ns/nt/suite_$C12; LT=/home/nvidia/r8ns/nt/launch_tree_r10rl_$C12   # unpacked by r10s3_ship_tree.sh
W=C:/Users/Admin/r10rl_suite_work; WP=$W/plan_$C12; WG=$W/gate_src
MIN_FREE_G=8
say() { echo "[a1x-suite] $*"; }
die() { say "REFUSED: $*"; echo "ZZA1XSUITE-REFUSEDZZ"; exit 10; }
gitc() { git --git-dir "$GD" -c core.autocrlf=false "$@"; }
rsh() { ssh -n -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@" | tr -d '\r'; }       # READ-ONLY use in the dry part
cleanup() { [ "$KEEP" = 1 ] && return 0; [ -d "$W" ] && rm -rf "${W:?}" && say "scratch $W deleted"; }
trap cleanup EXIT

# ---- 1. commits ------------------------------------------------------------------------------------------------------------------
[ "$(gitc rev-parse --verify "$C^{commit}")" = "$C" ] || die "commit $C is not in $GD"
TIP="$(gitc rev-parse --verify "$C^{commit}^")"      # TIP = C's parent (make_thor_suite_plan.py docstring; A1: 7205d4a6 = parent of 009d1cba)
say "C   $C"; say "TIP $TIP  ($(gitc log -1 --format=%s "$TIP" | cut -c1-90))"
say "branch tip check: $(gitc branch --contains "$C" 2>/dev/null | tr -d '\n ' | cut -c1-120)"

# ---- 2. the plan, built from C's OWN gate tools (never the fixed 2026-10-15 copies) ----------------------------------------------
rm -rf "${W:?}"; mkdir -p "$WG" || die "cannot create $W"
for f in make_thor_suite_plan.py thor_gate_runner2.py gate_verdict.py; do gitc show "$C:stack/ops/gate/$f" > "$WG/$f" || die "no $f in $C"; done
gitc show "$C:FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv9-mapft/kit/mapft_gsuite_precheck.py" > "$WG/a1x_gsuite_precheck.py" || die "no precheck in $C"
"$DEVPY" -I "$WG/make_thor_suite_plan.py" --git-dir "$GD" --tip "$TIP" --cand "$C" --out "$WP" > "$W/plan.log" 2>&1
grep -q ZZPLAN-OKZZ "$W/plan.log" || die "plan builder failed: $(tail -c 400 "$W/plan.log" | tr '\n' ' ')"
say "$(head -1 "$W/plan.log")"
"$DEVPY" -I "$KIT/check_plan.py" "$WP" "$GD" "$TIP" "$C" > "$W/check_plan.log" 2>&1; cat "$W/check_plan.log" | sed 's/^/[check_plan] /'
tail -1 "$W/check_plan.log" | grep -q '^CHECK_PLAN: PASS' || die "the plan does not equal commit C (above)"
cp -p "$WG/a1x_gsuite_precheck.py" "$KIT/a1x_thor_suite_run.sh" "$WP/" || die "cannot stage the run files"
FILES="tree_tip.tar overlay.tar plan_thor.json thor_gate_runner2.py gate_verdict.py a1x_gsuite_precheck.py a1x_thor_suite_run.sh"

# ---- 3. local blob ids (git hash-object --no-filters = content, not name) -------------------------------------------------------
( cd "$WP" && for f in $FILES; do echo "$(git hash-object --no-filters "$f")  $f"; done ) > "$W/local_blobs.txt"
sed 's/^/[local blob] /' "$W/local_blobs.txt"; say "bytes: $(cd "$WP" && wc -c $FILES | tr '\n' ' ')"
cmp -s "$WP/thor_gate_runner2.py" "$WG/thor_gate_runner2.py" || die "runner copy differs from C's blob"

# ---- 4. Thor, READ-ONLY ---------------------------------------------------------------------------------------------------------
busy() { rsh 'A=sup_ref; for p in /proc/[0-9]*; do c=$(tr "\0" " " < $p/cmdline 2>/dev/null); case "$c" in *"$A"cv7.sh*) echo ALIVE; exit;; esac; done; echo GONE'; }
E3="$(busy)"
refuse_or_note() { if [ "$DRY" = 1 ]; then say "NOTE (dry run continues; a REAL run would REFUSE): $1"; else die "$1"; fi; }
[ "$E3" = GONE ] || refuse_or_note "a training supervisor is alive on Thor: the suite would load a busy box"
[ "$(rsh "test -e $G && echo EXISTS || echo FREE")" = FREE ] || refuse_or_note "$G already exists on Thor (never overwritten; inspect it, or move it aside by hand)"
[ "$(rsh "test -d $LT/stack && echo Y")" = Y ] || die "the verified launch tree $LT is absent on Thor"
RM_T="$(rsh "md5sum $LT/stack/ops/gate/thor_gate_runner2.py | cut -c1-32")"; RM_L="$(md5sum "$WP/thor_gate_runner2.py" | cut -c1-32)"
[ "$RM_T" = "$RM_L" ] || die "runner md5 differs: launch tree on Thor $RM_T, C's blob $RM_L"
FREE_G="$(rsh "df -BG --output=avail / | tail -1 | tr -dc 0-9")"; say "Thor / free ${FREE_G} GB; runner md5 $RM_L equals the launch tree's; trainer $E3; folder free"
[ "${FREE_G:-0}" -ge "$MIN_FREE_G" ] || die "Thor / has ${FREE_G} GB free (< $MIN_FREE_G)"
for d in /home/nvidia/venvs/tanitad-train/bin/python /home/nvidia/refcv8_audit/pyt; do [ "$(rsh "test -e $d && echo Y")" = Y ] || die "$d absent on Thor"; done

# ---- 5. the Thor commands --------------------------------------------------------------------------------------------------------
say "Thor commands (in order):"
cat <<EOF
  ssh $HOST 'mkdir $G'                                              # no -p: fails if it exists
  scp $FILES  $HOST:$G/                                             # from the plan dir
  ssh $HOST 'cd $G && for f in $FILES; do echo "\$(git hash-object --no-filters \$f)  \$f"; done'   # must equal the local blob list above
  ssh $HOST 'cd $G && A1XS_COMMIT=$C A1XS_PROFILE=r10rl-veto A1XS_LAUNCH_TREE=$LT nohup setsid bash a1x_thor_suite_run.sh > run.out 2>&1 < /dev/null &'
  # on Thor the run script then does: runner (nice 19, CUDA hidden, THOR_GATE_WORKERS=3) -> gate_verdict.py v -> launch_gate.py suite-bind -> a1x_gsuite_precheck.py
EOF
if [ "$DRY" = 1 ]; then say "DRY RUN COMPLETE: nothing was written on Thor"; echo "ZZA1XSUITE-DRY-OKZZ"; exit 0; fi

# ---- 6. ship, verify, start (the ONLY Thor writes) -------------------------------------------------------------------------------
ssh -n -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "mkdir $G" || die "mkdir $G failed (it appeared meanwhile?)"
( cd "$WP" && scp -q -o BatchMode=yes $FILES "$HOST:$G/" ) || die "scp failed (a partial $G is left on Thor: inspect, do not rerun blindly)"
rsh "cd $G && for f in $FILES; do echo \"\$(git hash-object --no-filters \$f)  \$f\"; done" > "$W/thor_blobs.txt"
cmp -s "$W/local_blobs.txt" "$W/thor_blobs.txt" || die "blob ids differ after the ship: $(diff "$W/local_blobs.txt" "$W/thor_blobs.txt" | head -4 | tr '\n' ' ')"
say "blob ids equal at both ends ($(wc -l < "$W/thor_blobs.txt") files)"
[ "$(busy)" = GONE ] || die "a training supervisor came alive during the ship; NOT starting (files are in $G)"
ssh -n -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "cd $G && (A1XS_COMMIT=$C A1XS_PROFILE=r10rl-veto A1XS_LAUNCH_TREE=$LT nohup setsid bash a1x_thor_suite_run.sh > run.out 2>&1 < /dev/null &) ; sleep 3; true"
ok=0; for i in 1 2 3 4 5 6; do
  [ "$(rsh "ls $G/results/TIP.json $G/results/CAND.json 2>/dev/null | wc -l")" = 2 ] && { ok=1; break; }; sleep 30; done
[ "$ok" = 1 ] || die "no results/{TIP,CAND}.json within 3 min (read $G/run.out and $G/runner.err on Thor)"
say "started: $(rsh "cat $G/steps.log | tail -2 | tr '\n' ' '")"
say "poll (no model turns):  ssh $HOST 'tail -3 $G/steps.log; ls $G/results/ALLDONE'   | done = ZZA1XSUITE-DONE-PASSZZ in steps.log"
echo "ZZA1XSUITE-STARTED-OKZZ"
