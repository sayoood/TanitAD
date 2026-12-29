#!/bin/bash
# render3.sh PARTS PROCESSES: the film in parts side by side on the processor, then joined, then a 720p copy
cd /home/nvidia/hact/video3; N=$1; K=$2; export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1; D=parts_$(date -u +%H%M%S); mkdir -p $D; PY=/home/nvidia/venvs/tanitad-train/bin/python; date -u +%FT%TZ
seq 0 $((N-1)) | xargs -P $K -I{} sh -c 'nice -n 9 '$PY' film.py part {} '$N' '$D'/$(printf %03d {}).mp4 || echo ZZPART_FAIL {}'; n=$(ls $D/*.mp4 | wc -l); [ $n = $N ] || { echo ZZRENDER_FAIL $n; exit 1; }
nice -n 8 $PY join3.py $N $D TanitAD_HAct2_alone.mp4 TanitAD_HAct2_alone_720p.mp4; ls -la *.mp4; date -u +%FT%TZ; echo ZZRENDER_END
