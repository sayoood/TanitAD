#!/usr/bin/env bash
# chain_grid.sh -- card ADD158 (GRID8X20) with amendment 1 on the dev box (PI 2026-11-28: "Yes, run ADD158"). Script polling, not model turns.
#  1. Store build (CPU; build_store.py applies the location rule, the bank-build pause, the memory guard and the 15 GB floor). Stops unless BUILT.
#  2. Waits for the GPU turn file (the coordinator writes it after lever 3's arms and card ADD156's runs), then takes devbox_gpu.lock.
#  3. Smoke job; stops (lock released) if its projection exceeds 8 h. 4. G25DC seed 148, G25DC seed 149, G25D seed 148; a run stopped by the memory guard
#     is retried every 10 min for up to 6 h. A floor watcher stops this card's python processes if C: falls below 15 GB free.
#  5. Lock released; the store (and the pulled eval clips) deleted by literal path after the last read; checkpoints banked to the private HF dataset.
# Markers: ZZGRID <step> <state> <utc>, ZZGRID-END <state> <utc>.
set -u
GD=F:/TanitAD-scratch/v8proof/rulefc/grid
ROOT=C:/Users/Admin/grid8x20
TURN=C:/Users/Admin/qland/work/refcv7/ADD158_GPU_TURN.txt
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
BANK=F:/TanitAD-scratch/v8proof/hfbank/bank_leadspeed_ckpt.py
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_XET=1
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
js() { "$PY" -I -c "import json,sys; r=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))" "$1" "$2" 2>/dev/null; }
LK=""
rel() { [ -n "$LK" ] && { "$PY" -I $GD/gpu_lock.py release "$LK"; LK=""; }; }
end() { rel; [ -n "${WPID:-}" ] && kill "$WPID" 2>/dev/null; echo "ZZGRID-END $1 $(ts)"; exit 0; }
trap 'rel' EXIT
mkdir -p $GD/runs
echo "$(ts) chain_grid start"
# 1 store
"$PY" -I $GD/build_store.py --root "$ROOT" > $GD/build_store.out 2>&1
st=$(js "$ROOT/BUILD.json" "r.get('status')")
echo "ZZGRID build $st $(ts)"
[ "$st" = "BUILT" ] || end "build-$st"
# 2 turn and lock
"$PY" -I $GD/gpu_lock.py wait-turn "$TURN"
LK=$("$PY" -I $GD/gpu_lock.py take add158-grid8x20 | tail -1)
echo "ZZGRID lock taken $(ts) $LK"
rm -f -- "${GD:?}/runs/FLOOR_STOP.txt"
( while :; do
    f=$("$PY" -I -c "import shutil; print(round(shutil.disk_usage('C:\\\\').free/1e9, 2))")
    if "$PY" -I -c "import sys; sys.exit(0 if float(sys.argv[1]) < 15.0 else 1)" "$f"; then
      echo "C: free $f GB below 15 GB at $(ts)" > "$GD/runs/FLOOR_STOP.txt"
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | Where-Object { \$_.CommandLine -match 'rulefc.grid' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      exit 0
    fi
    sleep 60
  done ) > $GD/runs/floor_watch.out 2>&1 &
WPID=$!
# 3 smoke
"$PY" -I $GD/smoke_grid.py --out $GD/runs/smoke --ref-ckpt $GD/ref/K25D_s148.pt --ref-sha 40433c9b > $GD/runs/smoke.out 2>&1
[ -f "$GD/runs/FLOOR_STOP.txt" ] && end floor
sp=$(js "$GD/runs/smoke/SMOKE.json" "r['projection'].get('stop', True)")
echo "ZZGRID smoke stop=$sp total_h=$(js "$GD/runs/smoke/SMOKE.json" "r['projection'].get('total_hours')") $(ts)"
[ "$sp" = "False" ] || end smoke-stop
# 4 runs
for spec in "G25DC 148 K25D_s148 40433c9b" "G25DC 149 K25D_s149 f5dcc2f5" "G25D 148 K25D_s148 40433c9b"; do
  set -- $spec
  out=$GD/runs/$1_s$2
  for try in $(seq 1 37); do
    "$PY" -I $GD/train_grid_dev.py --arm $1 --out $out --train-seed $2 --ref-ckpt $GD/ref/$3.pt --ref-sha $4 > $GD/runs/$1_s$2.log 2>&1
    [ -f "$GD/runs/FLOOR_STOP.txt" ] && end floor
    nm=$(js "$out/GRID.json" "r.get('name')")
    [ "$nm" = "GRID8X20-STOPPED-MEMORY" ] || break
    echo "$(ts) $1_s$2 memory guard, retry $try in 10 min"; sleep 600
  done
  echo "ZZGRID run $1_s$2 name=$nm eval=$(js "$out/GRID.json" "r.get('eval141_name')") err=$(js "$out/GRID.json" "r.get('error')") $(ts)"
done
rel
kill "$WPID" 2>/dev/null
# 5 delete the store and the pulled eval clips (re-creatable from the clip files on F: and box 2), log sizes
du -sk "C:/Users/Admin/grid8x20" | tee $GD/runs/DELETED_STORE.txt
rm -rf -- "C:/Users/Admin/grid8x20/train" "C:/Users/Admin/grid8x20/eval" "C:/Users/Admin/grid8x20/src/eval"
echo "deleted C:/Users/Admin/grid8x20/{train,eval,src/eval} at $(ts); kept BUILD.json, RULE.json, STORE_MANIFEST.jsonl, src/lead_train4572.npz" >> $GD/runs/DELETED_STORE.txt
for r in G25DC G25D; do rm -f -- "${GD:?}/runs/smoke/$r/head_200.pt"; done
echo "deleted the smoke heads runs/smoke/{G25DC,G25D}/head_200.pt (names nothing) at $(ts)" >> $GD/runs/DELETED_STORE.txt
# 6 bank the checkpoints
for r in G25DC_s148 G25DC_s149 G25D_s148; do
  [ -f "$GD/runs/$r/head_30000.pt" ] && "$PY" -I "$BANK" "$GD/runs/$r" "grid8x20/add158_$r" head_10000.pt head_20000.pt head_30000.pt 2>&1 | tail -1
done
end all-done
