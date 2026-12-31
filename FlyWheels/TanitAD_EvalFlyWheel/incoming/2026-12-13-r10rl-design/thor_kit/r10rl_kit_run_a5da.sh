#!/bin/bash
# MM 2026-12-16 (landed commit a5da9bde, D-R10RL-KTRL-DVB-1): the R10-RL Thor kit, stages 1-6, under the PI's go (GO_R10RL_PILOT_20261216.txt: "Yes up to 8.5").
# One stage per kit call; the kit takes the GPU lock and the empty-GPU check per GPU stage. Stops at the first stage without its DONE marker.
# Status lines (ZZ markers) go to $ST, one per line; the dev-box watcher reads only that file.
set -u
NTD=/home/nvidia/r8ns/nt
export TREE_LAUNCH=$NTD/launch_tree_r10rl_a5da9bdec533
SHA_LAUNCH=a5da9bdec533ffdb81a6bf1c5bc97b9cdcc900c5
GOF=$NTD/GO_R10RL_PILOT_20261216.txt
ST=$NTD/r10rl_kit/run_a5da9bdec533.status
LOGD=$NTD/r10rl_kit/run_a5da9bdec533_logs
WORK=$NTD/r10rl_kit/a5da9bdec533
VPY=/home/nvidia/venvs/tanitad-train/bin/python
mkdir -p "$LOGD"
stamp() { echo "$(date -u +%FT%TZ) $*" >> "$ST"; }
stamp "START driver pid $$ tree $TREE_LAUNCH"
KITDIR=$NTD/r10rl_kit                      # thor_r10rl_env.sh:85 reads KITDIR (set by thor_r10rl_stage0.sh, not by the env file): unbound under set -u
set +u; . "$NTD/r10rl_kit/thor_r10rl_pilot_env.sh"; rc=$?; set -u
[ "$rc" = 0 ] && [ -n "${R10RL_IN_POOL:-}" ] || { stamp "ZZR10RLKIT-STOP env (rc $rc)"; exit 2; }
KIT=$TREE_LAUNCH/stack/scripts/r10rl_prelaunch.sh
for s in fill basedump row9knots fillsmoke ktrl smoke; do
  stamp "START $s"
  bash "$KIT" "$s" --code "$TREE_LAUNCH" --commit "$SHA_LAUNCH" --go-file "$GOF" > "$LOGD/$s.out" 2>&1 < /dev/null
  if ! grep -q "ZZR10RLPRELAUNCH-${s}-DONEZZ" "$LOGD/$s.out"; then stamp "ZZR10RLKIT-STOP $s (see $LOGD/$s.out)"; exit 3; fi
  if [ "$s" = fill ]; then
    c=$("$VPY" -I -c "import json,sys; d=json.load(open(sys.argv[1]))['counts']; print(d.get('pool'), d.get('hold'), d.get('row9'))" "$WORK/fills_pre.json" 2>&1 | tail -n 1)
    stamp "counts pool hold row9 = $c"
    [ "$c" = "91042 108 410" ] || { stamp "ZZR10RLKIT-STOP fill-counts (want 91042 108 410)"; exit 4; }
  fi
  stamp "DONE $s"
done
stamp "ZZR10RLKIT-ALLDONE"
