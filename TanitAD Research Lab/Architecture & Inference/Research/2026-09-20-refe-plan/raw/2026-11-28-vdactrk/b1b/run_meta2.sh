#!/bin/bash
export PATH=/usr/bin:/mingw64/bin:$PATH
export HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
cd /e/Projects/TanitAD-artifacts/vdactrk/fetch
/c/Users/Admin/venvs/tanitad/Scripts/python.exe vdf_meta.py --logs-file F:/vdactrk_meta/logs_todo.txt --out F:/vdactrk_meta/meta
echo "rc $?" > F:/vdactrk_meta/meta2.rc
