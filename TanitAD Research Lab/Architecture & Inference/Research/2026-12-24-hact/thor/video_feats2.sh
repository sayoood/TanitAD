cd /home/nvidia/hact/video; . ../env.sh > /dev/null 2>&1; export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TH=3 OMP_NUM_THREADS=3 VID=/home/nvidia/hact/video/b/; mkdir -p b
$PY -c "import json; c=json.load(open('clips8.json'))[6:]; json.dump(c, open('b/clips.json','w'))"; until grep -q "^DONE" feat0.out && grep -q "^DONE" feat1.out && grep -q "^DONE" feat2.out; do sleep 2; done
for i in 0 1 2; do nice -n 15 $PY extract2.py feats $i 3 > b/feat$i.out 2>&1 & done; wait; $PY extract2.py join 3 && nice -n 12 $PY extract2.py model; echo ZZFEATS2_END
