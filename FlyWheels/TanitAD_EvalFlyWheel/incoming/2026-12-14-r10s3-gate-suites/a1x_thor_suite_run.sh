#!/usr/bin/env bash
# a1x_thor_suite_run.sh -- THOR-SIDE driver of the A1X-C G-SUITE (a). Shipped into the suite folder by a1x_thor_suite.sh and started there
# detached (nohup setsid). CPU only, nice 19. Steps, one marker each (stdout -> run.out, and appended to steps.log):
#   1 RUNNER   thor_gate_runner2.py: ONE process, TIP and CAND stages as concurrent threads (as A1 and every E3 suite), THOR_GATE_WORKERS=3 pytest
#              processes at once inside each stage. Waits for results/ALLDONE (a FILE, never a status).
#   2 VERDICT  gate_verdict.py <G>/v   (v/res/results -> ../results symlink)   -> v/verdict.json, verdict.out
#   3 BIND     launch_gate.py suite-bind (cwd CAND, PYTHONPATH CAND/stack) -> suite_bound.json + ZZSUITE-BOUND-<c12>ZZ
#   4 PRECHECK the gate's own judge on the LAUNCH tree, profile refcv8-nt-x4c      -> precheck.out, last line G-SUITE PRECHECK: PASS|FAIL
# Markers: ZZA1XSUITE-<STEP>-<OK|FAIL>ZZ ; final ZZA1XSUITE-DONE-PASSZZ | ZZA1XSUITE-DONE-FAILZZ. Rerunnable: a finished step is skipped.
# Never started while the E3 read is alive (the launcher refuses).  Writes only inside its own folder.
set -u
G="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHA="${A1XS_COMMIT:-faa9ce4a3682c4abf9b98e9def604fbf34b4f677}"; C12="${SHA:0:12}"
PY=/home/nvidia/venvs/tanitad-train/bin/python
PYT="${A1XS_PYT:-/home/nvidia/refcv8_audit/pyt}"            # the --no-deps pytest side folder (r9gate3_chain.sh:51 uses this one)
LT="${A1XS_LAUNCH_TREE:-/home/nvidia/r8ns/nt/launch_tree_$C12}"
PROFILE="${A1XS_PROFILE:-refcv8-nt-x4c}"
WORKERS="${A1XS_WORKERS:-3}"
cd "$G" || exit 3
ev() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$G/steps.log"; }
fail() { ev "ZZA1XSUITE-$1-FAILZZ $2"; ev "ZZA1XSUITE-DONE-FAILZZ"; exit 1; }

[ "$(basename "$G")" = "suite_$C12" ] || fail GUARD "folder name $(basename "$G") is not suite_$C12"
for f in plan_thor.json tree_tip.tar overlay.tar thor_gate_runner2.py gate_verdict.py a1x_gsuite_precheck.py; do [ -s "$G/$f" ] || fail GUARD "missing $G/$f"; done
[ -x "$PY" ] && [ -d "$PYT" ] && [ -d "$LT/stack" ] || fail GUARD "python / pytest side folder / launch tree absent ($PY $PYT $LT)"
"$PY" -c "import json,sys; p=json.load(open('plan_thor.json')); assert p['cand']==sys.argv[1], p['cand']" "$SHA" || fail GUARD "plan_thor.json cand is not $SHA"

# ---- 1 RUNNER --------------------------------------------------------------------------------------------------------------------
if [ ! -e "$G/results/ALLDONE" ]; then
  if [ -s "$G/runner.pid" ] && kill -0 "$(cat "$G/runner.pid")" 2>/dev/null; then ev "RUNNER already alive (pid $(cat "$G/runner.pid")): waiting"; else
    ( nohup setsid nice -n 19 env CUDA_VISIBLE_DEVICES= THOR_GATE_WORKERS="$WORKERS" "$PY" "$G/thor_gate_runner2.py" "$G" "$PYT" \
        > "$G/runner.out" 2> "$G/runner.err" < /dev/null 9>&- 200>&- & echo $! > "$G/runner.pid" )
    sleep 5; ev "ZZA1XSUITE-RUNNER-STARTEDZZ pid $(cat "$G/runner.pid" 2>/dev/null) workers $WORKERS"
  fi
  t0=$(date +%s)
  while [ ! -e "$G/results/ALLDONE" ]; do
    [ $(( $(date +%s) - t0 )) -gt 14400 ] && fail RUNNER "no results/ALLDONE in 4 h (read $G/runner.err and $G/results/*.json)"
    sleep 60
  done
fi
for f in TIP CAND; do grep -q '"done"[[:space:]]*:[[:space:]]*true' "$G/results/$f.json" || fail RUNNER "$f.json is not done: $(grep -o '"error": "[^"]*' "$G/results/$f.json" | head -1)"; done
ev "ZZA1XSUITE-RUNNER-OKZZ ALLDONE; TIP and CAND done"

# ---- 2 VERDICT -------------------------------------------------------------------------------------------------------------------
mkdir -p "$G/v/res" && ln -sfn "$G/results" "$G/v/res/results"
"$PY" gate_verdict.py "$G/v" > "$G/v/verdict.out" 2>&1
V="$("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print("VERDICT", d.get("verdict","NONE"), "regressions", len(d.get("regressions",[])), "new_fail", len(d.get("new_fail",[])))' "$G/v/verdict.json" 2>/dev/null)"
case "$V" in VERDICT\ *) ev "ZZA1XSUITE-VERDICT-OKZZ $V";; *) fail VERDICT "no readable v/verdict.json (read $G/v/verdict.out)";; esac
# a not-clean line is NOT a stop here: the authority is the gate's own judge in step 4 (every failing id must sit inside the pinned list).

# ---- 3 BIND ----------------------------------------------------------------------------------------------------------------------
( cd "$G/CAND" && PYTHONPATH="$G/CAND/stack" "$PY" stack/scripts/launch_gate.py suite-bind --verdict "$G/v/verdict.json" \
    --cand-tree "$G/CAND" --commit "$SHA" --out "$G/suite_bound.json" > "$G/suite_bind.out" 2>&1 )
grep -q "ZZSUITE-BOUND-${C12}ZZ" "$G/suite_bind.out" && [ -s "$G/suite_bound.json" ] || fail BIND "no bound file (read $G/suite_bind.out)"
ev "ZZA1XSUITE-BIND-OKZZ $(grep '^\[gate\] bound' "$G/suite_bind.out" | cut -c1-240)"

# ---- 4 PRECHECK ------------------------------------------------------------------------------------------------------------------
( cd /tmp && "$PY" "$G/a1x_gsuite_precheck.py" "$LT" "$G/suite_bound.json" "$SHA" "$PROFILE" > "$G/precheck.out" 2>&1 )
if [ "$(tail -1 "$G/precheck.out")" = "G-SUITE PRECHECK: PASS" ]; then
  ev "ZZA1XSUITE-PRECHECK-OKZZ $(grep '^n_fail' "$G/precheck.out")"; ev "ZZA1XSUITE-DONE-PASSZZ  $G/suite_bound.json"; exit 0
fi
fail PRECHECK "$(tail -1 "$G/precheck.out") -- read $G/precheck.out (outside-pinned failures need a reviewed pin edit: the MM's call; suite_bound.json IS written)"
