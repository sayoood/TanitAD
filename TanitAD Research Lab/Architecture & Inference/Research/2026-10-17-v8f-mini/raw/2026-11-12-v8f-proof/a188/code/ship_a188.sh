#!/usr/bin/env bash
# ship_a188.sh -- DEV BOX. Runs ship_a188.py with the tanitad venv (code files + PINS_A188.json only, sha-checked on box 2). NOT run by the builder. The kit root defaults to F: and can be a folder on C: (A188_CODE).
set -u
CODE=${A188_CODE:-/f/TanitAD-scratch/v8proof/a188/code}
exec /c/Users/Admin/venvs/tanitad/Scripts/python.exe -I "$CODE/ship_a188.py" "$@"
