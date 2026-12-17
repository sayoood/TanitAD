#!/bin/bash
# MM 2026-12-17: R10-RL fillfinal on the pin commit d3e50e9a (D-R10RL-PINS-1), reading the records MEASURED by the kit run on a5da9bde
# (--work nt/r10rl_kit/a5da9bdec533: base dump, row-9 knots, k12_record.json, ktrl_record.json). Under the PI's pilot go (fillfinal is in its scope).
# CPU, seconds. Status lines go to $ST.
set -u
NTD=/home/nvidia/r8ns/nt
export TREE_LAUNCH=$NTD/launch_tree_r10rl_d3e50e9a3666
SHA_LAUNCH=d3e50e9a36669aab680565f91c0c5dd69e46eb94
GOF=$NTD/GO_R10RL_PILOT_20261216.txt
WORK=$NTD/r10rl_kit/a5da9bdec533
ST=$NTD/r10rl_kit/fillfinal_d3e50e9a3666.status
LOGD=$NTD/r10rl_kit/fillfinal_d3e50e9a3666_logs
mkdir -p "$LOGD"
stamp() { echo "$(date -u +%FT%TZ) $*" >> "$ST"; }
stamp "START driver pid $$ tree $TREE_LAUNCH work $WORK"
[ "$(cat "$TREE_LAUNCH/COMMIT.txt" 2>/dev/null)" = "$SHA_LAUNCH" ] || { stamp "ZZR10RLFF-STOP tree COMMIT.txt is not $SHA_LAUNCH"; exit 2; }
[ ! -e "$WORK/final" ] || { stamp "ZZR10RLFF-STOP $WORK/final exists already"; exit 2; }
KITDIR=$NTD/r10rl_kit
set +u; . "$NTD/r10rl_kit/thor_r10rl_pilot_env.sh"; rc=$?; set -u
[ "$rc" = 0 ] && [ -n "${R10RL_IN_POOL:-}" ] || { stamp "ZZR10RLFF-STOP env (rc $rc)"; exit 2; }
bash "$TREE_LAUNCH/stack/scripts/r10rl_prelaunch.sh" fillfinal --code "$TREE_LAUNCH" --commit "$SHA_LAUNCH" --work "$WORK" --go-file "$GOF" > "$LOGD/fillfinal.out" 2>&1 < /dev/null
if grep -q "ZZR10RLPRELAUNCH-fillfinal-DONEZZ" "$LOGD/fillfinal.out"; then stamp "ZZR10RLFF-DONE $(sha256sum < "$WORK/final/nt-r10rl-s0.argv.json" | cut -c1-64)"; else stamp "ZZR10RLFF-STOP fillfinal (see $LOGD/fillfinal.out)"; exit 3; fi
