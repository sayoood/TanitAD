#!/usr/bin/env bash
# ship_a187.sh -- DEV BOX. Runs ship_a187.py with the tanitad venv (code files + PROBES_A187.json only, sha-checked on box 2). NOT run by the builder. The kit root defaults to F: and can be a folder on C: (A187_CODE).
set -u
CODE=${A187_CODE:-/f/TanitAD-scratch/v8proof/a187/code}
exec /c/Users/Admin/venvs/tanitad/Scripts/python.exe -I "$CODE/ship_a187.py" "$@"
