#!/usr/bin/env bash
# pull_b2.sh -- ADD185 AM2: pull the FIVE box-2 runs (read-only on box 2) from D:\tanitad\a185b2\run_a185b2 (NOT a pod) to C:/Users/Admin/v8proof_runs/A185B2_<RUN>, sha256 vs the hash computed ON box 2 (Get-FileHash), the checkpoint also vs the
# RUN_RECORD.json ckpt_sha256 the chain wrote at the end of training, PULLED.txt per run, then bank each run via pod/bank_hf.py under actcons_v2d_b2/<RUN> (private HF model repo, HF_HUB_DISABLE_XET=1, hub-verified sha256, token read in place, never printed),
# as ADD184's pull does. Exit 2 when A185B2_CHAIN.DONE is absent on box 2. Light ssh only (one hash per file); nothing is written on box 2; the box-2 copy stays (the family rollouts read the checkpoints in place; nothing is shipped back).
# The ssh alias of the second computer is read from the local ssh config at run time and never written into a file. Resumable: a file already present and equal to its recorded hash is skipped.
W=/f/TanitAD-scratch/v8proof/pod; OUT=${A185B2_OUT:-/c/Users/Admin/v8proof_runs}; RB=D:/tanitad/a185b2/run_a185b2
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; BANK=$(cygpath -w $W/bank_hf.py)
B2H=$(awk '/^Host / && /box2/ {print $2; exit}' ~/.ssh/config)
[ -n "$B2H" ] || { echo "no box2 alias in the ssh config"; exit 3; }
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 $B2H"
ts() { date '+%Y-%m-%d %H:%M:%S'; }
b2() { timeout 300 $SSH "powershell -NoProfile -Command \"$1\"" 2>/dev/null </dev/null | tr -d '\r' | tail -n 1; }
s=$(b2 "if (Test-Path $RB/A185B2_CHAIN.DONE) { 'DONE' } elseif (Test-Path $RB/STOP.txt) { 'STOP' } else { 'WAIT' }")
[ "$s" = DONE ] || { echo "A185B2_CHAIN.DONE absent on box 2 (state '$s')"; exit 2; }
SB=$OUT/.pull_b2.sftp
pull() {
  local rs; rs=$(b2 "(Get-FileHash -Algorithm SHA256 -LiteralPath '$RB/$1').Hash.ToLower()")
  [ ${#rs} = 64 ] || { echo "no sha for $1"; return 1; }
  mkdir -p "$(dirname "$2")"
  printf 'get "/%s" "%s"\n' "$RB/$1" "$2.part" > $SB
  timeout 3000 sftp -b $SB -o BatchMode=yes $B2H > /dev/null 2>&1 </dev/null
  if [ "$(sha256sum "$2.part" | cut -c1-64)" != "$rs" ]; then echo "MISMATCH $1"; rm -f "$2.part"; return 1; fi
  mv "$2.part" "$2"; echo "[$(ts)] ok ${rs:0:16} $2"
}
RUNS="C0R0B_s0 V2DB_s0 C0R0Bb_s0 V2DBb_s0 V2TB_s0"
for A in $RUNS; do
  d=$OUT/A185B2_$A
  for pr in "runs/$A/RUN_RECORD.json RUN_RECORD.json" "runs/$A/train.log train.log" "selfcheck/$A/selfcheck.json selfcheck.json" "selfcheck/$A/PASS.json PASS.json" "argv/$A.argv.json argv.json" "runs/$A/train/summary.json summary.json" "runs/$A/train/train_log.jsonl train_log.jsonl" "runs/$A/train/ckpt_last.pt train/ckpt_last.pt"; do
    set -- $pr; [ -f "$d/$2" ] && continue; for t in 1 2 3; do pull "$1" "$d/$2" && break; done || { echo "FAILED $A $2"; exit 1; }
  done
  want=$(grep -o '"ckpt_sha256": *"[0-9a-f]*"' "$d/RUN_RECORD.json" | cut -d'"' -f4)
  got=$(sha256sum "$d/train/ckpt_last.pt" | cut -c1-64)
  [ "$want" = "$got" ] || { echo "$A ckpt sha != RUN_RECORD"; exit 1; }
  { echo "# pulled $(ts)"; for f in RUN_RECORD.json train.log selfcheck.json PASS.json argv.json summary.json train_log.jsonl train/ckpt_last.pt; do echo "$(sha256sum "$d/$f" | cut -c1-64)  $f"; done; } > "$d/PULLED.txt"
done
rm -f $SB
for A in $RUNS; do
  d=$OUT/A185B2_$A
  HF_HUB_DISABLE_XET=1 "$PY" "$BANK" "$(cygpath -w "$d")" "actcons_v2d_b2/$A" 2>&1 || { echo "bank failed $A"; exit 1; }
  grep -E '^[0-9a-f]{64}  ' "$d/PULLED.txt" | sort > "$d/.p.sorted"; grep -E '^[0-9a-f]{64}  ' "$d/BANKED.txt" | sort > "$d/.b.sorted"
  cmp -s "$d/.p.sorted" "$d/.b.sorted" || { rm -f "$d/.p.sorted" "$d/.b.sorted"; echo "BANKED.txt != PULLED.txt for $A"; exit 1; }
  rm -f "$d/.p.sorted" "$d/.b.sorted"
done
echo PULL_BANK_DONE
