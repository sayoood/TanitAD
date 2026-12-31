#!/usr/bin/env bash
# ship_a186.sh -- DEV BOX. Runs ship_a186.py with the tanitad venv (code files + PROBES_A186.json only, sha-checked on box 2). NOT run by the builder. The kit root defaults to F: and can be a folder on C: (A186_CODE).
set -u
CODE=${A186_CODE:-/f/TanitAD-scratch/v8proof/a186/code}
exec /c/Users/Admin/venvs/tanitad/Scripts/python.exe -I "$CODE/ship_a186.py" "$@"
