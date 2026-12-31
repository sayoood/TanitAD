#!/bin/bash
set -u
G=/home/nvidia/r8ns/nt/a1xfix_tree
tar xf /home/nvidia/r8ns/nt/fix_overlay3.tar -C "$G" || exit 4
export PYTHONPATH="$G/stack:$G/stack/scripts:$G/taniteval:/home/nvidia/refcv8_audit/pyt" OMP_NUM_THREADS=4
mkdir -p "$G/_lg"
cd "$G/stack"
ls tests/*.py | xargs grep -l -E "launch_gate|LG\." > "$G/_lg/files.txt"
# the 10 files of the round-1 run too
printf '%s\n' tests/test_bev_warp_supervise_hist.py tests/test_r9gate3_record_kind.py tests/test_r9e3_h2cn9.py tests/test_r9e2_read_k2dc02cl.py tests/test_r9e2_read_k2dc02nh.py tests/test_r9e2_read_k2dc02s1.py tests/test_r9e2_read_k2dc02.py tests/test_r9e3_kit_k2dc02_fl.py tests/test_text_encoding_is_explicit.py tests/test_r9_e1_verdict_bx.py >> "$G/_lg/files.txt"
sort -u -o "$G/_lg/files.txt" "$G/_lg/files.txt"
echo "N $(wc -l < $G/_lg/files.txt)"
runone() {
  f=$1; n=stack__tests__$(basename $f); mkdir -p "$G/_lg/tmp_$n"
  TMPDIR="$G/_lg/tmp_$n" nice -n 10 timeout 1500 /home/nvidia/venvs/tanitad-train/bin/python -m pytest -q -p no:cacheprovider --junitxml="$G/_lg/$n.xml" "$f" > "$G/_lg/$n.out" 2>&1
  echo "RC $? $f"
}
export -f runone; export G
xargs -P 3 -I{} bash -c 'runone {}' < "$G/_lg/files.txt"
/usr/bin/python3 -I /home/nvidia/r8ns/nt/lg_compare.py "$G/_lg" /home/nvidia/r8ns/nt/suite_e56b7d72e079/results/CAND
echo ZZLGRUN-DONEZZ
