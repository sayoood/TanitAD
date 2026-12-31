#!/usr/bin/env bash
# PR-S (8 files) + refcv9-full-pr gate profile (10 files) combined battery, one test file per process.
# MM 2026-12-07. Waits for the R10-BEV dev-box pinned half to end (its .done file), then for >= 6 GB free commit.
# Any file that fails on the staged tree is re-run on a pure tip export to classify it (pre-existing vs regression).
R=C:/Users/Admin/prs_land
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
DONE=C:/Users/Admin/r10bev_gate/devbox_1eaeb36a.done
TIP=78e81b9014ebc7a256ee19e19589a7ea1ca37245
LOG=$R/battery.log
export CUDA_VISIBLE_DEVICES=-1

say() { echo "[bat $(date -u +%H:%M:%SZ)] $*" >> "$LOG"; }

free_gb() { powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB)" 2>/dev/null | tr -d '\r'; }

wait_mem() {
  local k fm
  for k in $(seq 1 120); do
    fm=$(free_gb); [ "${fm:-0}" -ge 6 ] && return 0
    sleep 30
  done
  say "memory never reached 6 GB free (last ${fm:-?}); running anyway"
}

run_set() {   # $1 tree  $2 tag  $3 list file
  local tree=$1 tag=$2 list=$3 w f b bt t0 rc s
  w=$(cygpath -w "$tree")
  export PYTHONPATH="$w\\stack;$w\\stack\\scripts;$w"
  mkdir -p "$R/logs_$tag" "$R/bt/$tag"
  : > "$R/battery_$tag.tsv"
  cd "$tree/stack" || { say "no tree $tree"; return 2; }
  say "$tag: tanitad from $("$PY" -c 'import tanitad;print(tanitad.__file__)' 2>&1 | tr -d '\r')"
  while read -r f; do
    [ -n "$f" ] || continue
    b=$(basename "$f" .py)
    if [ ! -f "$f" ]; then printf '%s\tMISSING\n' "$f" >> "$R/battery_$tag.tsv"; continue; fi
    wait_mem
    bt="$R/bt/$tag/$b"
    t0=$(date +%s)
    "$PY" -m pytest "$f" -q -p no:cacheprovider --basetemp "$bt" > "$R/logs_$tag/$b.log" 2>&1
    rc=$?
    s=$(grep -a -E '(passed|failed|error|no tests ran)' "$R/logs_$tag/$b.log" | tail -1 | tr -d '\r')
    printf '%s\t%s\t%s\t%ss\n' "$f" "$rc" "$s" "$(( $(date +%s) - t0 ))" >> "$R/battery_$tag.tsv"
    rm -rf "${bt:?}"
  done < "$list"
}

say "start; waiting for $DONE"
for k in $(seq 1 480); do [ -f "$DONE" ] && break; sleep 30; done
[ -f "$DONE" ] || { say "dev-box .done never appeared"; echo ZZPRSBAT-NODONE >> "$LOG"; exit 3; }
say "dev-box half done: $(head -c 200 "$DONE" | tr -d '\r\n')"

run_set "$R/tree" staged "$R/files.txt"
awk -F'\t' '$2 != "0" && $2 != "5"' "$R/battery_staged.tsv" | cut -f1 > "$R/fail_staged.txt"
say "staged: $(wc -l < "$R/battery_staged.tsv") files, $(wc -l < "$R/fail_staged.txt") non-zero"

if [ -s "$R/fail_staged.txt" ]; then
  mkdir -p "$R/tiptree"
  git -C C:/Users/Admin/tanitad-push -c core.autocrlf=false archive "$TIP" stack taniteval | tar -x -C "$R/tiptree"
  run_set "$R/tiptree" tip "$R/fail_staged.txt"
  say "tip re-run of the failing files done"
fi
echo ZZPRSBAT-DONE >> "$LOG"
