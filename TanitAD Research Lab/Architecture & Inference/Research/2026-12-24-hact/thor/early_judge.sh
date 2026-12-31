#!/bin/bash
# early_judge.sh: the processor part of chain_every.sh's two "alone" judges, done while the graphics card still reads the camera sets.
# The commands, files and environment are those of chain_every.sh (alone(), the pick file); that chain finds the finished files and goes on.
# Six cameras: the whole judge. Today's picture: everything but the last step, which needs the pick file of the camera sets.
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; N=Uf0; TW=Tp0; FR=$W2/free; K=$H/every; P0=$PYTHONPATH
C=$(cat $H/COMMIT.every); T=$H/tree_${C:0:12}; S=$T/stack/scripts
say() { echo "$(date -u +%FT%TZ) $*"; }; die() { say "ZZEARLY_FAIL $*"; exit 1; }
exec 7> $W2/early_judge.lock; flock -n 7 || die "another one runs"
export HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC PYTHONDONTWRITEBYTECODE=1 CODE=$T HACT_ROOT=$H SC TREE_LAUNCH CUDA_VISIBLE_DEVICES=
if [ ! -s $I/${N}six_d.npz ]; then PYTHONPATH=$T/stack OMP_NUM_THREADS=3 $PY $K/six_read.py res $I/${N}_d_six.npz $I/${N}six_d.part.npz --pack $W2/pack2_d.npz > $W2/log/res_early.log 2>&1 && mv $I/${N}six_d.part.npz $I/${N}six_d.npz || die "pick file: $(tail -n 1 $W2/log/res_early.log | cut -c1-300)"; fi
say "ZZEARLY_PICKS $(tail -n 1 $W2/log/res_early.log 2>/dev/null | cut -c1-200)"
for x in six one; do o=$FR/judge_$N$x; [ -s $o/READ_FREE.json ] && continue; mkdir -p $o
  ( export RUNS=$N$x,$TW FREE_OUT=$o CARD_NAME=H-HACT2-28 OMP_NUM_THREADS=2 PYTHONPATH=$T/stack:$S:$P0; J="nice -n 5 $PY $K/free_judge.py"
    sc() { nice -n 5 $LPY $S/hact2_free.py score --plans $o/plans_$1.npz --pack $W2/pack2_$1.npz --metric-cache $2 --tap $H/pdm_tap --tree $TREE_LAUNCH/stack --out $o/s_$1 --workers 8; }
    $J prep r1s0 && sc r1s0 $MCS && $J choose && $J prep d && sc d $MC && { [ $x = one ] || $J read; } ) > $o/early.out 2>&1 || die "judge $x: $(tail -n 2 $o/early.out | cut -c1-400)"
  say "ZZEARLY_$x $(tail -n 1 $o/early.out | cut -c1-600)"; done
say ZZEARLY_DONE
