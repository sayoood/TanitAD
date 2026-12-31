#!/usr/bin/env bash
# release nt-r10rl-veto-s0's own gpu_lock token, then start the offline read detached (PI go 2026-12-22 covers it)
set -u
C=b941030da7dcb55e6b51c880ff1147dc34fa0c50; K=/home/nvidia/r8ns/nt/r10rl_kit; W=$K/${C:0:12}; L=/home/nvidia/r8ns/nt/runs.d/nt-r10rl-veto-s0.gpu_token.lock
[ -s /home/nvidia/r8ns/nt/runs/nt-r10rl-veto-s0/zerograd_gate.txt ] && ! kill -0 863411 2>/dev/null || { echo "ZZSR-STOP run not finished"; exit 3; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "ZZSR-STOP the GPU is in use"; exit 3; }
R7=$(set +u; cd $K; export TREE_LAUNCH=/home/nvidia/r8ns/nt/launch_tree_r10rl_${C:0:12} R10RL_ARM=nt-r10rl-veto-s0; . $K/thor_r10rl_pilot_env.sh >/dev/null 2>&1; echo "$R7CODE")
[ -f "$R7/gpu_lock.py" ] || { echo "ZZSR-STOP no gpu_lock.py in [$R7]"; exit 3; }
TOK=$(grep -oE 'nt-r10rl-veto-s0:[0-9]+:[0-9a-f]+' "$L" | tail -n 1); echo "token $TOK"
R7_GPU_LOCK=$L /home/nvidia/venvs/tanitad-train/bin/python -c "import sys; sys.path.insert(0,'$R7'); import gpu_lock; print('release', gpu_lock.release('$TOK'))"
ls -la "$L" 2>&1
[ ! -e "$W/stage2" ] || { echo "ZZSR-STOP $W/stage2 exists"; exit 3; }
nohup setsid bash $K/run_r10rlv_s2.sh $C live > $W/s2_live.out 2>&1 < /dev/null &
sleep 45; tail -5 $W/s2_live.out | cut -c1-300
