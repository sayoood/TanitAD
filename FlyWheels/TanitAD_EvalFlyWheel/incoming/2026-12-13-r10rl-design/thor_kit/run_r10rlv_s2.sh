#!/usr/bin/env bash
# run_r10rlv_s2.sh -- the offline read (stage 2) of nt-r10rl-veto-s0 on Thor (MM 4a3d05, 2026-12-22; card PREREG_R10RL_VETO.md sec. 5).
#   bash run_r10rlv_s2.sh <C40> dry|live
# The four A1X-C dumps are nt-r10rl-s0's (r10rl_kit/d3e50e9a3666/stage2), reused only if every file equals BASE_DUMPS_SHA256.txt; the four RL dumps, the frame check and the read are new.
set -u
C="${1:?commit}"; MODE="${2:-dry}"; C12="${C:0:12}"
# seed 0 is the default; the replicate: R10RLV_ARM=nt-r10rl-veto-s1 R10RLV_GO=<its go file>
NTD=/home/nvidia/r8ns/nt; VARM="${R10RLV_ARM:-nt-r10rl-veto-s0}"; VGO="${R10RLV_GO:-$NTD/GO_R10RL_VETO_20261222.txt}"
K=$NTD/r10rl_kit; W=$K/$C12; SRC=$K/d3e50e9a3666/stage2; RUN=$NTD/runs/$VARM; GO=$VGO
export TREE_LAUNCH=$NTD/launch_tree_r10rl_$C12
cd "$K" || exit 2
. "$K/thor_r10rl_pilot_env.sh" || { echo "ZZS2V env FAILED"; exit 2; }
# the env chain assigns C (a code dir) and GO (the STAGE-0 go file), as in r10rlv_thor.sh: every variable this script uses is set again and checked
C="$1"; MODE="${2:-dry}"; C12="${C:0:12}"; NTD=/home/nvidia/r8ns/nt; K=$NTD/r10rl_kit; W=$K/$C12; SRC=$K/d3e50e9a3666/stage2; RUN=$NTD/runs/$VARM; GO=$VGO
export TREE_LAUNCH=$NTD/launch_tree_r10rl_$C12
[ "$(cat "$TREE_LAUNCH/COMMIT.txt")" = "$C" ] && grep -q "Scope: $VARM" "$GO" || { echo "ZZS2V-STOP tree or go file does not match $C"; exit 3; }
export R10RL_S2_SAMPLE_TOKENS=/home/nvidia/r8ns/navtrain/NAVTRAIN_SAMPLE_TOKENS.json R10RL_S2_HOLD_TOKENS=$SRC/inputs/S2_HOLD_TOKENS.json
N=/home/nvidia/r8ns/navtrain
export R10RL_S2_SAMPLE_INPUTS=$N/inputs/navtrain_sample_inputs.json.gz R10RL_S2_SAMPLE_BANK=$N/frame_bank R10RL_S2_SAMPLE_BANK_KIND=navtest
export R10RL_S2_SAMPLE_LOGS=$N/navsim_logs/trainval R10RL_S2_SAMPLE_METRIC_CACHE=$N/nsexp/r8sel_navtrain/metric_cache_navtrain_sample
CK=$RUN/probe_356/ckpt_ema_356.pt
if [ "$MODE" = live ]; then
  ( cd "$SRC/dumps" && sha256sum -c --quiet "$K/BASE_DUMPS_SHA256.txt" ) || { echo "ZZS2V-STOP the A1X-C dumps differ from the banked list"; exit 3; }
  mkdir -p "$W/stage2/dumps" "$W/stage2/log"
  for d in sample_base_s0 sample_base_s1 hold_base_s0 hold_base_s1; do
    [ -e "$W/stage2/dumps/$d" ] || cp -a "$SRC/dumps/$d" "$W/stage2/dumps/$d"
    grep -q ZZR10RL_DONE "$SRC/log/dump_$d.log" && cp -p "$SRC/log/dump_$d.log" "$W/stage2/log/dump_$d.log" || { echo "ZZS2V-STOP no DONE marker for $d"; exit 3; }
  done
  ( cd "$W/stage2/dumps" && sha256sum -c --quiet "$K/BASE_DUMPS_SHA256.txt" ) || { echo "ZZS2V-STOP the copied dumps differ"; exit 3; }
  [ -s "$CK" ] || { echo "ZZS2V-STOP no $CK"; exit 3; }
fi
ARGS=(all --code "$TREE_LAUNCH" --commit "$C" --work "$W" --run-dir "$RUN" --rl-ckpt "$CK" --frame-n 200 --tol-m 0.10 --rl-config "$K/bridge_config_r10rl_split.json")
if [ "$MODE" = live ]; then bash "$TREE_LAUNCH/stack/scripts/r10rl_stage2.sh" "${ARGS[@]}" --go-file "$GO"; else bash "$TREE_LAUNCH/stack/scripts/r10rl_stage2.sh" --dry-run "${ARGS[@]}"; fi
echo "ZZS2V-END rc=$?"
