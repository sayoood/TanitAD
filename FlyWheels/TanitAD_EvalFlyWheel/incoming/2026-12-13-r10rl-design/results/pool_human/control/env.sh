export KITDIR=/home/nvidia/r8ns/nt/r10rl_kit
. $KITDIR/thor_r10rl_env.sh
export TANITAD_REPO=$TREE R8_LAUNCH_TREE=$TREE
export PYTHONPATH=$TREE/stack:$TREE/taniteval:$R7CODE:$OVERLAY
export R10RL_LABEL_PY=$NV_PY R10RL_LABEL_PP=$NV_PP:$TREE/taniteval
export PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1
W=/home/nvidia/r8ns/nt/r10rl_poolhuman_chk
