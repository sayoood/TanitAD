#!/usr/bin/env bash
# ship_a191.sh -- DEV BOX. Runs ship_a191.py with the tanitad venv (code, banked plans and job cmd files, sha-checked on box 2).
set -u
CODE=${A191_CODE:-/f/TanitAD-scratch/v8proof/a191/code}
exec /c/Users/Admin/venvs/tanitad/Scripts/python.exe -I "$CODE/ship_a191.py" "$@"
