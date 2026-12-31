#!/bin/bash
# thor_lanes.sh -- MM 4a3d05, 2026-12-18, on Thor (CPU only). TIP lane = tip 5cf12245 + the new test (the TGP test must FAIL: RED);
# CAND lane = + the fixed refcv9_perc_rig.py (everything must pass). Same 25 test files in both. Last line ZZTGPLANES-DONE.
set -u
NT=/home/nvidia/r8ns/nt; S=$NT/scratch_tgplanes; PY=/home/nvidia/venvs/tanitad-train/bin/python
[ -e "$S" ] && { echo "ZZTGPLANES-REFUSED $S exists"; exit 3; }
mkdir -p "$S/tip" "$S/cand"
for L in tip cand; do tar -x -f "$NT/tgp_tip.tar" -C "$S/$L" || { echo "ZZTGPLANES-REFUSED untar"; exit 3; }; cp "$NT/tgp_new/test_r10_warm_exemptions.py" "$S/$L/stack/tests/"; done
cp "$NT/tgp_new/refcv9_perc_rig.py" "$S/cand/stack/tanitad/refs/"
for L in tip cand; do
  cd "$S/$L" || exit 3
  CUDA_VISIBLE_DEVICES= PYTHONPATH="$S/$L/stack:$S/$L/taniteval:/home/nvidia/refcv8_audit/pyt:/home/nvidia/r8ns/overlay_scipy" \
    timeout 3000 "$PY" -m pytest -q -p no:cacheprovider -rfE $(cat "$NT/tgp_files.txt") > "$S/$L.log" 2>&1
  echo "$L rc $? : $(tail -n 1 "$S/$L.log")"
  grep -E "^(FAILED|ERROR)" "$S/$L.log" | cut -c1-200 | head -12
done
echo ZZTGPLANES-DONE
