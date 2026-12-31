#!/bin/bash
# render.sh PARTS PROCESSES: the whole film in parts side by side on the processor
cd /home/nvidia/hact/video; N=$1; K=$2; export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1; mkdir -p parts; rm -f /home/nvidia/hact/video/parts/*.mp4; PY=/home/nvidia/venvs/tanitad-train/bin/python; date -u
seq 0 $((N-1)) | xargs -P $K -I{} sh -c 'nice -n 12 '$PY' vid.py part {} '$N' parts/$(printf %03d {}).mp4 || echo ZZPART_FAIL {}' ; n=$(ls parts/*.mp4 | wc -l); [ $n = $N ] && nice -n 10 $PY join.py $N TanitAD_HAct2_evidence.mp4 TanitAD_HAct2_evidence_720p.mp4; ls -la *.mp4; date -u; echo ZZRENDER_END
