#!/bin/bash
export PYTHONPATH="C:/Users/Admin/e3video_work/work/tree/stack;C:/Users/Admin/e3video_work/work/tree/taniteval"
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2
cd C:/Users/Admin/e3video_work/package/code
exec /c/Users/Admin/venvs/tanitad/Scripts/python.exe -X utf8 render_all_r9.py --picks C:/Users/Admin/e3video_work/package/raw/PICKS_E3.json --heads-root C:/Users/Admin/e3video_work/work/heads_r9 --videos-dir C:/Users/Admin/e3video_work/videos --stills-dir C:/Users/Admin/e3video_work/package/stills --log C:/Users/Admin/e3video_work/package/RENDER_LOG.jsonl "$@"
