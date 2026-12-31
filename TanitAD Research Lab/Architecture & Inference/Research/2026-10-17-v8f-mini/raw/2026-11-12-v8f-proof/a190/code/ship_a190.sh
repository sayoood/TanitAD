#!/usr/bin/env bash
# ship_a190.sh -- DEV BOX. Runs ship_a190.py with the tanitad venv (code, job cmd files and the two CTLr exports, sha-checked on box 2).
set -u
CODE=${A190_CODE:-/f/TanitAD-scratch/v8proof/a190/code}
exec /c/Users/Admin/venvs/tanitad/Scripts/python.exe -I "$CODE/ship_a190.py" "$@"
