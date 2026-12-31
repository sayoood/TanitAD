#!/bin/bash
# navpy39.sh -- the python of the R10S3 strategic-label build on Thor (MM 2026-12-13). NAVSIM + nuPlan live only in navsim-cpu (Python 3.9); tanitad.refs.refcv10_str uses a 3.10+ dataclass keyword.
# Adds: the shim that drops that keyword, NAVSIM v1.1, the rasterio stub, and NUPLAN_MAPS_ROOT (Scene builds a map API even for a no-map label). The caller's PYTHONPATH (the verified tools tree) stays before NAVSIM.
H=/home/nvidia/navsim-thor
export PYTHONPATH=/home/nvidia/r8ns/wp10/shim39:${PYTHONPATH:-}:$H/src/navsim-v11:$H/code/stubs
export NUPLAN_MAPS_ROOT=/home/nvidia/r8ns/navtrain/nsdata/maps
exec /home/nvidia/venvs/navsim-cpu/bin/python "$@"
