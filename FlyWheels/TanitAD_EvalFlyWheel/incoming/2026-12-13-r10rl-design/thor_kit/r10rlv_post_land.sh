#!/bin/bash
# post_land.sh <C40> -- everything between the landing of the veto-only arm and its fire (MM 4a3d05, 2026-12-22). Stops at the first miss.
# ship tree -> kit files -> prep (fillfinal) -> Thor suite (detached) -> Thor chain (detached: waits for suite + dev-box evidence, gate, fire) -> dev-box G-SUITE-PINNED (here, ~55 min)
set -u
C="${1:?commit}"; C12="${C:0:12}"; H=tanitad-thor-wifi; NT=/home/nvidia/r8ns/nt; K=$NT/r10rl_kit; ARM=nt-r10rl-veto-s0
V=C:/Users/Admin/r10rl_s2_1221/veto; M=C:/Users/Admin/tanitad-push
KITSRC=$V/kit_$C12; I=FlyWheels/TanitAD_EvalFlyWheel/incoming
say() { echo "$(date -u +%FT%TZ) $*"; }
stop() { say "ZZPOSTLAND-STOP $*"; exit 3; }
rsh() { ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 "$H" "$@" | tr -d '\r'; }
[ "$(git -C $M ls-remote origin agent/arch-inf-20260803 | cut -f1)" = "$C" ] || say "note: $C is not the branch tip any more (the ship checks that it is an ancestor)"
# the kit scripts run from the COMMIT, not from the work tree
mkdir -p "$KITSRC" && git -C $M -c core.autocrlf=false archive "$C" $I/2026-12-13-r10rl-design/thor_kit $I/2026-12-14-r10s3-gate-suites | tar --force-local -x -C "$KITSRC" || stop "kit export"
TK=$KITSRC/$I/2026-12-13-r10rl-design/thor_kit
[ "${SKIP_SHIP:-0}" = 1 ] || bash "$TK/ship_r10rl_tree.sh" "$C" > "$V/ship_$C12.log" 2>&1; tail -n 1 "$V/ship_$C12.log" | grep -q "^ZZR10RLSHIP-OK" || stop "ship: $(tail -n 1 "$V/ship_$C12.log")"
say "tree shipped"
put() { scp -q -o BatchMode=yes "$1" "$H:$2" || stop "scp $1"; [ "$(sha256sum < "$1" | cut -c1-64)" = "$(rsh "sha256sum < $2" | cut -c1-64)" ] || stop "$2 differs after the copy"; }
put "$V/GO_R10RL_VETO_20261222.txt" "$NT/GO_R10RL_VETO_20261222.txt"
put "$V/pi_cost_approval_nt-r10rl-veto-s0_20261222.json" "$NT/pi_cost_approval_nt-r10rl-veto-s0_20261222.json"
put "${CHAIN_SRC:-$TK/r10rlv_thor.sh}" "$K/r10rlv_thor_$C12.sh"
put "$TK/r10rl_fire.sh" "$K/r10rl_fire_veto_$C12.sh"
put "$V/run_r10rlv_s2.sh" "$K/run_r10rlv_s2.sh"
rsh "bash $K/r10rlv_thor_$C12.sh prep $C" > "$V/prep_$C12.log" 2>&1; grep -q "ZZR10RLV-PREP-OKZZ" "$V/prep_$C12.log" || stop "prep: $(tail -n 1 "$V/prep_$C12.log")"
mkdir -p "$V/final_$C12"; scp -q -o BatchMode=yes "$H:$K/$C12/final/$ARM.argv.json" "$V/final_$C12/$ARM.argv.json" || stop "fetch the final argv"
W1=$(sha256sum < "$V/final_$C12/$ARM.argv.json" | cut -c1-64); grep -q "$W1" "$V/prep_$C12.log" || stop "the fetched argv differs"
say "final argv $W1"
( export A1XS_COMMIT=$C; bash "$TK/r10rl_thor_suite.sh" > "$V/suite_$C12.log" 2>&1 ); grep -q "ZZA1XSUITE-STARTED-OKZZ" "$V/suite_$C12.log" || stop "Thor suite: $(tail -n 2 "$V/suite_$C12.log" | tr '\n' ' ')"
say "Thor suite started"
ssh -n -o BatchMode=yes -o ConnectTimeout=20 "$H" "cd $K && (nohup setsid bash $K/r10rlv_thor_$C12.sh chain $C > $K/$C12/chain.out 2>&1 < /dev/null &) ; sleep 3; true"
say "Thor chain: $(rsh "tail -n 1 $K/$C12/STATUS.txt")"
freec() { df -Pk /c | awk 'NR==2 { print int($4 / 1048576) }'; }
t0=$(date +%s); while [ "$(freec)" -lt 7 ]; do [ $(( $(date +%s) - t0 )) -gt 12600 ] && stop "C: stayed below 7 GB free for 3.5 h ($(freec) GB): the dev-box half did not start"; sleep 60; done
say "C: $(freec) GB free: dev-box half starts"
R10RLDEV_MIN_C_GB=7 R10RLDEV_CAPPED=$KITSRC/$I/2026-12-14-r10s3-gate-suites/capped2.py bash "$TK/r10rl_devbox_pinned.sh" "$C" "$ARM" "$V/final_$C12/$ARM.argv.json" > "$V/devbox_$C12.log" 2>&1
tail -n 1 "$V/devbox_$C12.log" | grep -q "^ZZR10RLDEV-SHIP-OK" || stop "dev-box half: $(tail -n 2 "$V/devbox_$C12.log" | tr '\n' ' ' | cut -c1-400)"
say "ZZPOSTLAND-OK dev-box evidence shipped; the Thor chain gates and fires on its own"
