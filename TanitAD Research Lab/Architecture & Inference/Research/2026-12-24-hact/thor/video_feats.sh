cd /home/nvidia/hact/video; . ../env.sh > /dev/null 2>&1; export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TH=3 OMP_NUM_THREADS=3
for i in 0 1 2; do nice -n 15 $PY extract.py feats $i 3 > feat$i.out 2>&1 & done; wait; $PY extract.py join 3 && nice -n 12 $PY extract.py model; echo ZZFEATS_END
