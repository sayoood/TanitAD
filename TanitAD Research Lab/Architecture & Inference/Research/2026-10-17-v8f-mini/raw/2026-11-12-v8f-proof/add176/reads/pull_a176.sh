#!/usr/bin/env bash
# pull_a176.sh -- ADD176 full stage: pull the 4 pod runs (read-only), sha256 vs the pod's sha256sum AND vs FULL_RESULT.json ckpt_sha256, PULLED.txt per run,
# bank via pod/bank_hf.py under add176/<RUN> (private HF model repo, HF_HUB_DISABLE_XET=1, hub-verified sha256, token read in place, never printed). Pattern of pull_a182.sh.
# Local folder C:/Users/Admin/v8proof_runs/A176_<RUN>. Exit 2 when full/DONE.txt is absent on the pod.
W=/f/TanitAD-scratch/v8proof/pod; P=$W/pssh.sh; OUT=${A176_OUT:-/c/Users/Admin/v8proof_runs}; Z=/workspace/v8proof/add176
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; BANK=$(cygpath -w $W/bank_hf.py)
ts() { date '+%Y-%m-%d %H:%M:%S'; }
pod() { timeout 120 bash "$P" "$1" 2>/dev/null </dev/null | tr -d '\r' | tail -1; }
s=$(pod "if [ -e $Z/full/DONE.txt ]; then echo DONE; elif [ -e $Z/full/STOP.txt ]; then echo STOP; else echo WAIT; fi")
[ "$s" = DONE ] || { echo "full/DONE.txt absent on the pod (state '$s')"; exit 2; }
pull() {
  local rs; rs=$(pod "sha256sum '$1' | cut -c1-64")
  [ ${#rs} = 64 ] || { echo "no sha for $1"; return 1; }
  mkdir -p "$(dirname "$2")"
  timeout 3000 bash "$P" "cat '$1'" > "$2.part" 2>/dev/null </dev/null
  if [ "$(sha256sum "$2.part" | cut -c1-64)" != "$rs" ]; then echo "MISMATCH $1"; rm -f "$2.part"; return 1; fi
  mv "$2.part" "$2"; echo "[$(ts)] ok ${rs:0:16} $2"
}
RUNS="INT_s0 CTLr_s0 INT_s1 CTLr_s1"
pull "$Z/full/FULL_RESULT.json" "$OUT/A176_FULL/FULL_RESULT.json" || exit 1
for A in $RUNS; do
  d=$OUT/A176_$A
  for pr in "run/$A/RUN_RECORD.json RUN_RECORD.json" "run/$A/train.log train.log" "full/selfcheck/$A/selfcheck.json selfcheck.json" "full/tokens/$A.PASS.json PASS.json" "full/argv/$A.argv.json argv.json" "run/$A/train/summary.json summary.json" "run/$A/train/train_log.jsonl train_log.jsonl" "run/$A/train/ckpt_last.pt train/ckpt_last.pt"; do
    set -- $pr; [ -f "$d/$2" ] && continue; for t in 1 2 3; do pull "$Z/$1" "$d/$2" && break; done || { echo "FAILED $A $2"; exit 1; }
  done
  want=$(grep -o '"ckpt_sha256": *"[0-9a-f]*"' "$d/RUN_RECORD.json" | cut -d'"' -f4)
  fr=$(tr -d '\n ' < "$OUT/A176_FULL/FULL_RESULT.json" | grep -o "\"$A\":{[^}]*" | grep -o '"ckpt_sha256":"[0-9a-f]*"' | cut -d'"' -f4)
  got=$(sha256sum "$d/train/ckpt_last.pt" | cut -c1-64)
  [ "$want" = "$got" ] && [ "$fr" = "$got" ] || { echo "$A ckpt sha != RUN_RECORD/FULL_RESULT ($want $fr $got)"; exit 1; }
  { echo "# pulled $(ts)"; for f in RUN_RECORD.json train.log selfcheck.json PASS.json argv.json summary.json train_log.jsonl train/ckpt_last.pt; do echo "$(sha256sum "$d/$f" | cut -c1-64)  $f"; done; } > "$d/PULLED.txt"
done
for A in $RUNS; do
  d=$OUT/A176_$A
  HF_HUB_DISABLE_XET=1 "$PY" "$BANK" "$(cygpath -w "$d")" "add176/$A" 2>&1 || { echo "bank failed $A"; exit 1; }
  grep -E '^[0-9a-f]{64}  ' "$d/PULLED.txt" | sort > "$d/.p.sorted"; grep -E '^[0-9a-f]{64}  ' "$d/BANKED.txt" | sort > "$d/.b.sorted"
  cmp -s "$d/.p.sorted" "$d/.b.sorted" || { rm -f "$d/.p.sorted" "$d/.b.sorted"; echo "BANKED.txt != PULLED.txt for $A"; exit 1; }
  rm -f "$d/.p.sorted" "$d/.b.sorted"
done
echo PULL_BANK_DONE
