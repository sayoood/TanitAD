#!/usr/bin/env bash
# r10rlv_thor.sh -- Thor steps of the veto-only arm nt-r10rl-veto-s0 after its tree is shipped (MM 4a3d05, 2026-12-22; card PREREG_R10RL_VETO.md).
#   bash r10rlv_thor.sh prep <C40>    copies the four MEASURED kit records of a5da9bde (sha256 compared), then r10rl_prelaunch.sh fillfinal with R10RL_ARM
#   bash r10rlv_thor.sh chain <C40>   waits (<= 4 h) for the Thor suite PASS and the dev-box evidence of C, then r10rl_prelaunch.sh gate, then r10rl_fire.sh --dry-run, then the fire
# The gate and the fire are the committed kit scripts of C's own tree; nothing here mints or edits a token.  A miss at any step stops the chain.
# Status: r10rl_kit/<c12>/STATUS.txt, last line ZZR10RLV-<WHAT>ZZ.
set -u
MODE="${1:?prep|chain}"; C="${2:?commit}"; C12="${C:0:12}"
[ "${#C}" = 40 ] || { echo "give 40 hex"; exit 2; }
NTD=/home/nvidia/r8ns/nt; K=$NTD/r10rl_kit; S=$K/a5da9bdec533; W=$K/$C12; ST=$W/STATUS.txt
# seed 0 is the default; the replicate: R10RLV_ARM=nt-r10rl-veto-s1 R10RLV_GO=<its go file> R10RLV_COST=<its cost record>
VARM="${R10RLV_ARM:-nt-r10rl-veto-s0}"; VGO="${R10RLV_GO:-$NTD/GO_R10RL_VETO_20261222.txt}"; VCOST="${R10RLV_COST:-$NTD/pi_cost_approval_nt-r10rl-veto-s0_20261222.json}"
case "$VARM" in nt-r10rl-veto-s[01]) ;; *) echo "unknown arm $VARM"; exit 2;; esac
export TREE_LAUNCH=$NTD/launch_tree_r10rl_$C12 R10RL_ARM=$VARM KITDIR=$K
GO=$VGO; COST=$VCOST
SUITE=$NTD/suite_$C12; EV=$NTD/devbox_evidence_${C12}_$R10RL_ARM
TK=$TREE_LAUNCH/stack/scripts
mkdir -p "$W"
stamp() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }
stop() { stamp "ZZR10RLV-STOPZZ $*"; exit 3; }
[ "$(cat "$TREE_LAUNCH/COMMIT.txt" 2>/dev/null)" = "$C" ] || stop "no shipped tree of $C"
[ -s "$GO" ] && [ -s "$COST" ] || stop "no go file or cost record"
set +u; . "$K/thor_r10rl_pilot_env.sh"; rc=$?; set -u; [ "$rc" = 0 ] || stop "pilot env rc $rc"
# the env chain assigns C (a code dir) and GO (the STAGE-0 go file): both are set again here (MEASURED 2026-12-22, the first prep refused on it)
C="$2"; GO=$VGO; COST=$VCOST; export R10RL_ARM=$VARM
[ "$(cat "$TREE_LAUNCH/COMMIT.txt")" = "$C" ] && [ "$W" = "$K/$C12" ] && [ "$C12" = "${C:0:12}" ] || stop "the env file changed a variable of this script"
grep -q "Scope: $R10RL_ARM " "$GO" || grep -q "Scope: $R10RL_ARM only" "$GO" || stop "$GO does not name the arm in its Scope line"

if [ "$MODE" = prep ]; then
  [ ! -e "$W/final" ] || stop "$W/final exists"
  for f in base/probe_base.npz row9/row9_knots.json row9/row9_knots_record.json smoke/k12_record.json ktrl/ktrl_record.json; do
    mkdir -p "$W/$(dirname $f)"; cp -p "$S/$f" "$W/$f" || stop "copy $f"
    [ "$(sha256sum < "$S/$f")" = "$(sha256sum < "$W/$f")" ] || stop "$f differs after the copy"; stamp "record $f $(sha256sum < "$W/$f" | cut -c1-16)"; done
  bash "$TK/r10rl_prelaunch.sh" fillfinal --code "$TREE_LAUNCH" --commit "$C" --work "$W" --go-file "$GO" > "$W/fillfinal.out" 2>&1 < /dev/null
  grep -q "ZZR10RLPRELAUNCH-fillfinal-DONEZZ" "$W/fillfinal.out" || stop "fillfinal (see $W/fillfinal.out)"
  stamp "ZZR10RLV-PREP-OKZZ final argv sha256 $(sha256sum < "$W/final/$R10RL_ARM.argv.json" | cut -c1-64)"; exit 0
fi

[ "$MODE" = chain ] || stop "unknown mode $MODE"
[ -s "$W/final/$R10RL_ARM.argv.json" ] || stop "prep first"
[ ! -e "$W/gate" ] || stop "$W/gate exists"
stamp "CHAIN start pid $$: waiting for $SUITE and $EV"
t0=$(date +%s)
while :; do
  if grep -qs "ZZA1XSUITE-DONE-FAILZZ" "$SUITE/steps.log"; then stop "the Thor suite FAILED (read $SUITE/steps.log)"; fi
  if grep -qs "ZZA1XSUITE-DONE-PASSZZ" "$SUITE/steps.log" && [ -s "$SUITE/suite_bound.json" ] && compgen -G "$EV/evidence/G-SUITE-PINNED.json" > /dev/null; then break; fi
  [ $(( $(date +%s) - t0 )) -gt "${R10RLV_WAIT_S:-14400}" ] && stop "waited ${R10RLV_WAIT_S:-14400} s for the suite and the dev-box evidence"
  sleep 60
done
stamp "suite PASS and dev-box evidence present; gate starts"
bash "$TK/r10rl_prelaunch.sh" gate --code "$TREE_LAUNCH" --commit "$C" --work "$W" --go-file "$GO" --gate-go-file "$GO" --suite-verdict "$SUITE/suite_bound.json" \
     --pi-cost-approval "$COST" --import-evidence "$EV/evidence" > "$W/gate.out" 2>&1 < /dev/null
[ -s "$W/gate/PASS_$C12.json" ] && grep -q "ZZR10RLPRELAUNCH-gate-DONEZZ" "$W/gate.out" || stop "the gate did not PASS (see $W/gate.out)"
stamp "GATE PASS $W/gate/PASS_$C12.json sha256 $(sha256sum < "$W/gate/PASS_$C12.json" | cut -c1-16)"
FIRE=$K/r10rl_fire_veto_$C12.sh
bash "$FIRE" --dry-run --commit "$C" --work "$W" --go-file "$GO" > "$W/fire_dry.out" 2>&1 < /dev/null
[ "$(tail -n 1 "$W/fire_dry.out")" = ZZR10RLFIRE-DRYOKZZ ] || stop "fire dry run (see $W/fire_dry.out)"
bash "$FIRE" --commit "$C" --work "$W" --go-file "$GO" > "$W/fire.out" 2>&1 < /dev/null
[ "$(tail -n 1 "$W/fire.out")" = ZZR10RLFIRE-OKZZ ] || stop "fire (see $W/fire.out)"
stamp "ZZR10RLV-FIREDZZ"
