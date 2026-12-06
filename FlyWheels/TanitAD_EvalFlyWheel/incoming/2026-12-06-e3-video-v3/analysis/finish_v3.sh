#!/bin/bash
# after work/dump.done: merged heads -> render ep60 + ep103 (10 Hz), reel, 720p phone copy. Sentinel: work/finish.done. Resumable (frame-count check).
T=C:/Users/Admin/e3video_work/work/tree
export PYTHONPATH="$T/stack;$T/taniteval" PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe; V=C:/Users/Admin/e3video_work/v3
cd $V/code
$PY -X utf8 render_all_v3.py --eps 60:TURN,103:STOP --heads-root $V/work/heads_v3 --videos-dir $V/videos --stills-dir $V/stills --log $V/RENDER_LOG.jsonl && \
$PY -X utf8 make_reel_v3.py --videos-dir $V/videos --out $V/videos/E3_REEL_v3.mp4 && \
ffmpeg -y -loglevel error -i $V/videos/E3_REEL_v3.mp4 -vf scale=1280:720 -c:v libx264 -crf 27 -preset medium -an $V/videos/E3_REEL_v3_720p_phone.mp4 && echo FINISH_DONE > $V/work/finish.done
