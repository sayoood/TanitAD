#!/bin/bash
# thor_label_py.sh -- the label workers' python (probe flag --label-python). The workers run NAVSIM v1.1 under another python version than the probe,
# so they must not inherit the probe's PYTHONPATH (its overlay_scipy is built for the trainer's python). Both variables are set by thor_r10rl_stage0.sh.
exec env PYTHONPATH="${R10RL_LABEL_PP:?set by thor_r10rl_stage0.sh}" "${R10RL_LABEL_PY:?set by thor_r10rl_stage0.sh}" "$@"
