# MM 2026-12-13: wp10_env.sh + the three faults found by the real-log trial: (1) the interpreter (no navsim in tanitad-train), (2) the log folder (one level deeper), (3) the map root (set in navpy39.sh)
. /home/nvidia/r8ns/wp10/wp10_env.sh
export STR_PYTHON=/home/nvidia/r8ns/wp10/navpy39.sh
export LOGS_DIR=/home/nvidia/r8ns/navtrain/navsim_logs/trainval
export WPS_RUN=/home/nvidia/r8ns/nt/runs/nt-r10scr-s0 WAIT_MAX_SEC=345600
export TRAINER_PATTERNS="refc_v3_train.py v8f_mini_train.py refcv8_train.py sup_refcv7.sh"
