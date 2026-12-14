#!/usr/bin/env bash
# ship_a189.sh -- DEV BOX. Runs ship_a189.py with the tanitad venv (two code files, sha-checked on box 2). NOT run by the builder.
set -u
CODE=${A189_CODE:-/f/TanitAD-scratch/v8proof/a189/code}
exec /c/Users/Admin/venvs/tanitad/Scripts/python.exe -I "$CODE/ship_a189.py" "$@"
