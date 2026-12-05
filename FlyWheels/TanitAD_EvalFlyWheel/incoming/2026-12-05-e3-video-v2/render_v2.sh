#!/bin/bash
export PYTHONPATH="C:/Users/Admin/e3video_work/work/tree/stack;C:/Users/Admin/e3video_work/work/tree/taniteval"
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
cd C:/Users/Admin/e3video_work/v2/code
$PY -X utf8 render_all_r9.py --picks C:/Users/Admin/e3video_work/package/raw/PICKS_E3.json --heads-root C:/Users/Admin/e3video_work/work/heads_r9 --videos-dir C:/Users/Admin/e3video_work/v2/videos --stills-dir C:/Users/Admin/e3video_work/v2/stills --log C:/Users/Admin/e3video_work/v2/RENDER_LOG.jsonl && \
$PY -X utf8 make_reel_r9.py --picks C:/Users/Admin/e3video_work/package/raw/PICKS_E3.json --videos-dir C:/Users/Admin/e3video_work/v2/videos --out C:/Users/Admin/e3video_work/v2/videos/E3_REEL_v2.mp4 && \
ffmpeg -y -loglevel error -i C:/Users/Admin/e3video_work/v2/videos/E3_REEL_v2.mp4 -vf scale=1280:720 -c:v libx264 -crf 27 -preset medium -an C:/Users/Admin/e3video_work/v2/videos/E3_REEL_v2_720p_phone.mp4
echo RENDER_DONE > C:/Users/Admin/e3video_work/v2/render.done
