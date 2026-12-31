#!/bin/bash
# R10-BEV: run every test the change touches, as WHOLE FILES, one process at a time, CPU only. Gate: free commit memory >= 10 GB.
# usage: bash tools/run_r10bev_tests.sh <work dir>      (run from the package root; the work dir is created and may be deleted afterwards)
set -u
PKG="$(cd "$(dirname "$0")/.." && pwd)"; W="${1:?work dir}"
TANITAD_PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe          # torch + timm + pytest (no cv2, no shapely)
NAVSIM_PY=C:/Users/Admin/navsim-crun/venv/Scripts/python.exe        # cv2 + shapely + torch + pytest + navsim v2.0 + nuplan-devkit
GIT="git --git-dir C:/Users/Admin/tanitad-push/.git -c core.autocrlf=false"
BASE=ff285a7d19b4e43511f97767020f142067143987                         # the tip the package was built on (stack/ == e56b7d72's)
free() { python -I E:/Projects/TanitAD-artifacts/mm/l7ns4_stageA/commit_free.py | tr -d '\r\n '; }
need() { v=$(free); if [ "${v:-0}" -lt 10000 ]; then echo "GATE: free commit ${v} MB < 10000 MB -- not starting"; exit 3; fi; }
mkdir -p "$W/tmp" "$W/logs"; export CUDA_VISIBLE_DEVICES=-1 TMP="$W/tmp" TEMP="$W/tmp"; unset MSYS_NO_PATHCONV
if [ ! -d "$W/tree/stack" ]; then mkdir -p "$W/tree" && $GIT archive $BASE stack taniteval | tar -x -C "$W/tree"; fi
cp -r "$PKG/code/stack/." "$W/tree/stack/"                          # overlay: the tree is the tip + the package
cd "$W/tree/stack"
run() { py="$1"; log="$2"; shift 2; need; "$py" -m pytest -q -p no:cacheprovider --basetemp="$W/pt" "$@" > "$W/logs/$log" 2>&1; echo "$log rc=$?" | tee -a "$W/logs/SUMMARY.txt"; }
# 1. the label rasteriser + store (needs cv2: the NAVSIM venv)
run $NAVSIM_PY pytest_labels.log tests/test_r10_bevsem_labels.py
# 2. the head, the lever, the gate profile, the registry pin (the trainer venv)
run $TANITAD_PY pytest_r10bevsem.log tests/test_r10_bevsem.py
run $TANITAD_PY pytest_r10bevgate.log tests/test_r10_bev_gate.py
run $TANITAD_PY pytest_dvb.log tests/test_declared_vs_built.py
# 3. the files the change touches or pins (R10-SCR's list): whole files, one process each
for f in test_nt_x4c test_v6_effective_weights test_refcv8_eval_determinism test_refcv8_warm_start test_refcv8_trainer_pin test_refcv8_init_from \
         test_refcv8_ema_guard test_refcv8_launch_profile test_refcv7_eval_loader test_nt_decide test_launch_gate_refcv8 test_launch_gate_pinned_split test_launch_gate test_map_hires_wiring test_map_only_ft; do
  run $TANITAD_PY "pytest_$f.log" "tests/$f.py"
done
# 4. the fidelity control + the size / cost measurement on REAL navtest tokens (NAVSIM venv; ~minutes)
need; "$NAVSIM_PY" "$PKG/tools/bevsem_devkit_parity.py" --logs-dir C:/Users/Admin/navsim-crun/data/openscene/navsim_logs/test \
   --maps-root C:/Users/Admin/navsim-crun/data/maps --n 40 --out "$W/logs/bevsem_devkit_parity.json" > "$W/logs/parity.out" 2>&1; echo "parity rc=$?" | tee -a "$W/logs/SUMMARY.txt"
