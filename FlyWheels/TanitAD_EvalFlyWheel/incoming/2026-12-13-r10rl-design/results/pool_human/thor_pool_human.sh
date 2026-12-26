#!/bin/bash
# thor_pool_human.sh -- MM 4a3d05, 2026-12-15. R10-RL pilot input (LITERALS_DECIDED_MM.md row 8), CPU ONLY at nice 19, GPU untouched:
#  1. the full pool token list after the 108-log hold (stage 0's pool step with --sizes 91042, into a NEW directory; it never overwrites)
#  2. the human 4-6 s plan for those tokens (stage 0's human step), from the full inputs file and the trainval log pickles.
# Same code tree as stage 0 (r10rl_tree, its COMMIT.txt). The human step refuses the whole file if any knot differs from the devkit by > 1 mm.
set -u
KITDIR=/home/nvidia/r8ns/nt/r10rl_kit; source "$KITDIR/thor_r10rl_env.sh"
X=$NTD/r10rl_in; O=$X/pool_full; H=$X/human/pool_human_knots_91042.json
export PYTHONPATH=$TREE/stack:$TREE/taniteval:$OVERLAY PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=4
say() { echo "$(date -u +%FT%TZ) $*"; }
say "ZZPH-START tree $(cat "$TREE/COMMIT.txt") py $PY"
[ -e "$O" ] && { say "ZZPH-REFUSE $O exists"; exit 3; }
[ -e "$H" ] && { say "ZZPH-REFUSE $H exists"; exit 3; }
[ -s "$SAMPLE" ] || { say "ZZPH-REFUSE no sample tokens $SAMPLE"; exit 3; }
nice -n 19 "$PY" "$P/r10rl_inputs.py" pool --manifest "$NTD/MANIFEST_A1.jsonl" --metric-cache /home/nvidia/r8ns/navtrain_full/metric_cache_navtrain \
  --cache-index "$X/cache_index.json" --sample-tokens "$SAMPLE" --hold-file "$X/hold/RL_HOLD_LOGS.txt" --expect-hold 108 --sizes 91042 --out-dir "$O"
rc=$?; [ "$rc" = 0 ] && [ -s "$O/POOL_TOKENS_91042.json" ] || { say "ZZPH-FAIL pool rc $rc"; exit 4; }
say "ZZPH-POOL-OK $(sha256sum "$O/POOL_TOKENS_91042.json" | cut -c1-16)"
nice -n 19 "$PY" "$P/r10rl_inputs.py" human --inputs "$NTD/inputs/a1_inputs.json.gz" --tokens-file "$O/POOL_TOKENS_91042.json" \
  --logs-root /home/nvidia/r8ns/navtrain/navsim_logs/trainval --navtrain-code /home/nvidia/r8ns/code/navtrain --out "$H"
rc=$?; [ "$rc" = 0 ] && [ -s "$H" ] && [ -s "$H.report.json" ] || { say "ZZPH-FAIL human rc $rc"; exit 5; }
say "ZZPH-DONE $(sha256sum "$H" | cut -c1-16)"
