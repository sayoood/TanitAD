#!/bin/bash
# MM 2026-12-05: re-run the 14 outside-pinned Thor tests on a copy of suite_e56b7d72e079/CAND + the fix overlay
set -u
G=/home/nvidia/r8ns/nt/a1xfix_tree
[ -e "$G" ] && { echo "EXISTS $G"; exit 2; }
cp -a /home/nvidia/r8ns/nt/suite_e56b7d72e079/CAND "$G" || exit 3
tar xf /home/nvidia/r8ns/nt/fix_overlay.tar -C "$G" || exit 4
PY=/home/nvidia/venvs/tanitad-train/bin/python; PYT=/home/nvidia/refcv8_audit/pyt
export PYTHONPATH="$G/stack:$G/stack/scripts:$G/taniteval:$PYT" OMP_NUM_THREADS=4
mkdir -p "$G/_tmp"; export TMPDIR="$G/_tmp"
cd "$G/stack"
for f in tests/test_bev_warp_supervise_hist.py tests/test_r9gate3_record_kind.py tests/test_r9e3_h2cn9.py tests/test_r9e2_read_k2dc02cl.py tests/test_r9e2_read_k2dc02nh.py tests/test_r9e2_read_k2dc02s1.py tests/test_r9e2_read_k2dc02.py tests/test_r9e3_kit_k2dc02_fl.py tests/test_text_encoding_is_explicit.py tests/test_r9_e1_verdict_bx.py; do
  nice -n 10 timeout 1500 "$PY" -m pytest -q -p no:cacheprovider -rfE "$f" > "$G/_tmp/$(basename $f).out" 2>&1
  echo "RC $? $f :: $(tail -1 $G/_tmp/$(basename $f).out | cut -c1-160)"
done
echo ZZFIXRUN-DONEZZ
