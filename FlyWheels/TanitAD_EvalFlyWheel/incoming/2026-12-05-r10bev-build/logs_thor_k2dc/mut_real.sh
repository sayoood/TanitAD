#!/bin/bash
W=/home/nvidia/r8ns/nt/r10bev_k2dc_test
F=$W/tree_v3/stack/tanitad/train/bev_dose_ctl.py
cp -a $F $W/bev_dose_ctl.py.orig
sha256sum $F > $W/mut_sha_before.txt
# DELETE the line that applies the controlled weight
grep -c 'setattr(model, WEIGHT_ATTR, float(ctl.w_eff))' $F
sed -i 's/setattr(model, WEIGHT_ATTR, float(ctl.w_eff))/pass/' $F
grep -c 'setattr(model, WEIGHT_ATTR, float(ctl.w_eff))' $F
cd $W/tree_v3/stack
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$W/l1/tmp PYTHONPATH=$W/tree_v3/stack:$W/tree_v3/stack/scripts:$W/tree_v3/taniteval:/home/nvidia/refcv8_audit/pyt
# the in-test mutants need exactly one occurrence, so they are deselected here: only the REAL-file reachability tests run
nice -n 19 /home/nvidia/venvs/tanitad-train/bin/python -m pytest -q -p no:cacheprovider --basetemp=$W/l1/pt tests/test_r10_bev_dose_ctl.py -k 'test_C_REACHABILITY or test_C_a_firing_row' 2>&1 | tail -12
cp -a $W/bev_dose_ctl.py.orig $F
sha256sum $F > $W/mut_sha_after.txt
diff $W/mut_sha_before.txt $W/mut_sha_after.txt && echo RESTORED_IDENTICAL
