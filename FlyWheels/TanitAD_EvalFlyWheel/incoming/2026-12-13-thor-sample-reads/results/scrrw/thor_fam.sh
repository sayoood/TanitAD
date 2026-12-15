#!/usr/bin/env bash
# MM 4a3d05 2026-12-15: four-family rows beside the SCR-REWEIGHT stage-A fit (SCRPICK vs own blended pick), per seed, navtrain sample, Thor CPU
F=/home/nvidia/r8ns/nt/thor_read/scrrw/fit_families; B=/home/nvidia/r8ns/nt/thor_read/scrrw/dump/roll_sr21837/bridge; I=/home/nvidia/r8ns/navtrain/inputs/navtrain_sample_inputs.json.gz
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" PYTHONIOENCODING=utf-8
for s in "" _s1; do t=${s:-_s0}
  /home/nvidia/venvs/tanitad-train/bin/python $F/paired_families_navsim.fh.py --inputs $I --seam-a $B/seam_R8_LEGAL$s.npz --seam-b $F/seam_SCRPICK_R8_LEGAL$s.npz \
    --name-a "R10-SCR EMA 21837 own (blended)" --name-b "SCR-REWEIGHT fitted pick (log-out)" --label "SCRRW stage A families, seed ${t#_}" --out $F/families_scrpick_minus_own$t.json > $F/families$t.log 2>&1
  echo "seed${t} rc=$?"; done
echo ZZSCRFAM-DONE
