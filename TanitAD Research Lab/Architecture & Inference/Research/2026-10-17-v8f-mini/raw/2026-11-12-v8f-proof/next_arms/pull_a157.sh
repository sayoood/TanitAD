#!/usr/bin/env bash
# pull_a157.sh -- ADD157 ACTCONS-RH: pull the 10 pod runs (read-only), sha256 vs the pod's sha256sum, PULLED.txt per run, bank via pod/bank_hf.py under actcons_rh/<RUN> (private HF model repo, HF_HUB_DISABLE_XET=1, hub-verified sha256, token read in place, never printed).
# Pattern of pull_axc1d.sh. Local folder C:/Users/Admin/v8proof_runs/A157_<RUN>. No stripped checkpoint exists for this card (the term adds no parameter); the cfg-export of the reads is made locally. Exit 2 when A157_CHAIN.DONE is absent.
W=/f/TanitAD-scratch/v8proof/pod; P=$W/pssh.sh; OUT=${A157_OUT:-/c/Users/Admin/v8proof_runs}; R=/workspace/v8proof/run_a157
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; BANK=$(cygpath -w $W/bank_hf.py)
ts() { date '+%Y-%m-%d %H:%M:%S'; }
pod() { timeout 120 bash "$P" "$1" 2>/dev/null </dev/null | tr -d '\r' | tail -1; }
s=$(pod "if [ -e $R/A157_CHAIN.DONE ]; then echo DONE; elif [ -e $R/STOP.txt ]; then echo STOP; else echo WAIT; fi")
[ "$s" = DONE ] || { echo "A157_CHAIN.DONE absent on the pod (state '$s')"; exit 2; }
pull() {
  local rs; rs=$(pod "sha256sum '$1' | cut -c1-64")
  [ ${#rs} = 64 ] || { echo "no sha for $1"; return 1; }
  mkdir -p "$(dirname "$2")"
  timeout 3000 bash "$P" "cat '$1'" > "$2.part" 2>/dev/null </dev/null
  if [ "$(sha256sum "$2.part" | cut -c1-64)" != "$rs" ]; then echo "MISMATCH $1"; rm -f "$2.part"; return 1; fi
  mv "$2.part" "$2"; echo "[$(ts)] ok ${rs:0:16} $2"
}
RUNS="C0R0_s0 C1R1_s0 C1R0_s0 C0R1_s0 C0R0_s1 C1R1_s1 C1R0_s1 C0R1_s1 C0R0b_s0 NEG_s0"
for A in $RUNS; do
  d=$OUT/A157_$A
  for pr in "runs/$A/RUN_RECORD.json RUN_RECORD.json" "runs/$A/train.log train.log" "selfcheck/$A/selfcheck.json selfcheck.json" "selfcheck/$A/PASS.json PASS.json" "argv/$A.argv.json argv.json" "runs/$A/train/summary.json summary.json" "runs/$A/train/train_log.jsonl train_log.jsonl" "runs/$A/train/ckpt_last.pt train/ckpt_last.pt"; do
    set -- $pr; [ -f "$d/$2" ] && continue; for t in 1 2 3; do pull "$R/$1" "$d/$2" && break; done || { echo "FAILED $A $2"; exit 1; }
  done
  want=$(grep -o '"ckpt_sha256": *"[0-9a-f]*"' "$d/RUN_RECORD.json" | cut -d'"' -f4)
  got=$(sha256sum "$d/train/ckpt_last.pt" | cut -c1-64)
  [ "$want" = "$got" ] || { echo "$A ckpt sha != RUN_RECORD"; exit 1; }
  { echo "# pulled $(ts)"; for f in RUN_RECORD.json train.log selfcheck.json PASS.json argv.json summary.json train_log.jsonl train/ckpt_last.pt; do echo "$(sha256sum "$d/$f" | cut -c1-64)  $f"; done; } > "$d/PULLED.txt"
done
for A in $RUNS; do
  d=$OUT/A157_$A
  HF_HUB_DISABLE_XET=1 "$PY" "$BANK" "$(cygpath -w "$d")" "actcons_rh/$A" 2>&1 || { echo "bank failed $A"; exit 1; }
  grep -E '^[0-9a-f]{64}  ' "$d/PULLED.txt" | sort > "$d/.p.sorted"; grep -E '^[0-9a-f]{64}  ' "$d/BANKED.txt" | sort > "$d/.b.sorted"
  cmp -s "$d/.p.sorted" "$d/.b.sorted" || { rm -f "$d/.p.sorted" "$d/.b.sorted"; echo "BANKED.txt != PULLED.txt for $A"; exit 1; }
  rm -f "$d/.p.sorted" "$d/.b.sorted"
done
echo PULL_BANK_DONE
