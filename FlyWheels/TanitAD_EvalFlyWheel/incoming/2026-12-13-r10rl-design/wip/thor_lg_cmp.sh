#!/bin/bash
# thor_lg_cmp.sh -- MM 4a3d05, 2026-12-15. Which launch-gate tests do the two banked R10-RL patches move?
# TIP = git archive of the tip (stack + taniteval); CAND = TIP + r10rl_wpb_vs_ab251289.patch + r10rl_wpa1_vs_9887c2a1.patch.
# Runs every stack/tests/test_launch_gate*.py file in both trees (TIP and CAND as two concurrent lanes), plus the patches' own new and changed
# test files in CAND. Thor CPU only, nice 19, CUDA hidden; never the GPU lock. Writes only inside $B. One line per file in $B/summary.tsv.
set -u
B=${1:?work dir}; cd "$B" || exit 2
say() { echo "$(date -u +%FT%TZ) $*"; }
[ -s tip.tar ] && [ -s wpb.patch ] && [ -s wpa1.patch ] || { say "ZZLGC-REFUSE missing inputs"; exit 3; }
[ -e TIP ] || [ -e CAND ] && { say "ZZLGC-REFUSE trees exist"; exit 3; }
mkdir TIP CAND out && tar -xf tip.tar -C TIP && tar -xf tip.tar -C CAND || { say "ZZLGC-FAIL untar"; exit 4; }
( cd CAND && git apply -p2 ../wpb.patch && git apply -p2 ../wpa1.patch ) || { say "ZZLGC-FAIL apply"; exit 4; }
say "ZZLGC-TREES-OK"
OV=/home/nvidia/r8ns/overlay_scipy; PYT=/home/nvidia/refcv8_audit/pyt; PY=/home/nvidia/venvs/tanitad-train/bin/python
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
lane() {  # lane <TREE> <files...>
  local T=$1; shift; local i=0
  for f in "$@"; do i=$((i + 1))
    ( cd "$B/$T/stack" && PYTHONPATH="$B/$T/stack:$B/$T/taniteval:$PYT:$OV" timeout 2400 nice -n 19 "$PY" -m pytest -q -p no:cacheprovider \
        --continue-on-collection-errors --basetemp "$B/bt_${T}_$i" "$f" > "$B/out/${T}__$(basename "$f").txt" 2>&1 ); rc=$?
    printf '%s\t%s\t%s\t%s\n' "$T" "$f" "$rc" "$(tail -n 1 "$B/out/${T}__$(basename "$f").txt" | tr '\t' ' ' | cut -c1-200)" >> "$B/summary.tsv"
    rm -rf "$B/bt_${T}_$i"
  done; say "ZZLGC-LANE-DONE $T"; }
LG=$(cd TIP/stack && ls tests/test_launch_gate*.py | sort)
EXTRA="tests/test_refcv10_rl_split.py tests/test_declared_vs_built.py tests/test_r10rl_halt_check.py tests/test_sup_halt_latch.py tests/test_ddv2_refcv10.py tests/test_eval_replay_attach_census.py tests/test_box_replay_attach_census.py"
lane TIP $LG &
lane CAND $LG $EXTRA &
wait
say "ZZLGC-DONE files_tip=$(grep -c '^TIP' summary.tsv) files_cand=$(grep -c '^CAND' summary.tsv)"
