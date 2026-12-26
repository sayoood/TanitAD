#!/usr/bin/env bash
# pull_a188.sh -- ADD188: pull the THREE box-2 runs (read-only on box 2; NOT a pod) to C:/Users/Admin/v8proof_runs, sha256 vs the hash computed ON box 2 (Get-FileHash), the checkpoint also vs the RUN_RECORD.json ckpt_sha256 the chain wrote at the end of training,
# PULLED.txt per run, then bank each run via pod/bank_hf.py (private HF model repo, HF_HUB_DISABLE_XET=1, hub-verified sha256, token read in place, never printed): the two R1 runs under r1_b2/<RUN>, the control C0R0Bc_s0 under actcons_v2ef/C0R0Bc_s0.
#   C0R1Bb_s0, C0R1Bc_s0  from D:\tanitad\a188\run_a188   -> C:/Users/Admin/v8proof_runs/A188_<RUN>
#   C0R0Bc_s0 (ADD187's run, the control of C0R1Bc_s0) from D:\tanitad\a187\run_a187 -> C:/Users/Admin/v8proof_runs/A187_C0R0Bc_s0   (its folder is only pulled here, ADD187's chain was stopped on purpose after it, so no A187_CHAIN.DONE exists)
# Exit 2 when A188_CHAIN.DONE is absent on box 2, or the C0R0Bc_s0 RUN_RECORD.json is absent there. Light ssh only (one hash per file); nothing is written on box 2; the box-2 copies stay (the family rollouts read the checkpoints in place).
# The ssh alias of the second computer is read from the local ssh config at run time and never written into a file. Resumable: a file already present and equal to its recorded hash is skipped.
V=${A188_KIT:-/f/TanitAD-scratch/v8proof}; W=$V/pod; OUT=${A188_OUT:-/c/Users/Admin/v8proof_runs}; RB=D:/tanitad/a188/run_a188; RB187=D:/tanitad/a187/run_a187
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; BANK=$(cygpath -w $W/bank_hf.py)
B2H=$(awk '/^Host / && /box2/ {print $2; exit}' ~/.ssh/config)
[ -n "$B2H" ] || { echo "no box2 alias in the ssh config"; exit 3; }
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 $B2H"
ts() { date '+%Y-%m-%d %H:%M:%S'; }
b2() { timeout 300 $SSH "powershell -NoProfile -Command \"$1\"" 2>/dev/null </dev/null | tr -d '\r' | tail -n 1; }
s=$(b2 "if (Test-Path $RB/A188_CHAIN.DONE) { 'DONE' } elseif (Test-Path $RB/STOP.txt) { 'STOP' } else { 'WAIT' }")
[ "$s" = DONE ] || { echo "A188_CHAIN.DONE absent on box 2 (state '$s')"; exit 2; }
s=$(b2 "if (Test-Path $RB187/runs/C0R0Bc_s0/RUN_RECORD.json) { 'HAVE' } else { 'NO' }")
[ "$s" = HAVE ] || { echo "ADD187's C0R0Bc_s0 RUN_RECORD.json absent on box 2 (state '$s')"; exit 2; }
SB=$OUT/.pull_a188.sftp
pull() {
  local rs; rs=$(b2 "(Get-FileHash -Algorithm SHA256 -LiteralPath '$1').Hash.ToLower()")
  [ ${#rs} = 64 ] || { echo "no sha for $1"; return 1; }
  mkdir -p "$(dirname "$2")"
  printf 'get "/%s" "%s"\n' "$1" "$2.part" > $SB
  timeout 3000 sftp -b $SB -o BatchMode=yes $B2H > /dev/null 2>&1 </dev/null
  if [ "$(sha256sum "$2.part" | cut -c1-64)" != "$rs" ]; then echo "MISMATCH $1"; rm -f "$2.part"; return 1; fi
  mv "$2.part" "$2"; echo "[$(ts)] ok ${rs:0:16} $2"
}
# RUN:local folder:box-2 root:bank folder
for spec in "C0R0Bc_s0:A187_C0R0Bc_s0:$RB187:actcons_v2ef/C0R0Bc_s0" "C0R1Bb_s0:A188_C0R1Bb_s0:$RB:r1_b2/C0R1Bb_s0" "C0R1Bc_s0:A188_C0R1Bc_s0:$RB:r1_b2/C0R1Bc_s0"; do
  IFS=: read -r A L R BK <<< "$spec"; R=$(echo "$spec" | cut -d: -f3-4); BK=$(echo "$spec" | cut -d: -f5)
  d=$OUT/$L
  for pr in "runs/$A/RUN_RECORD.json RUN_RECORD.json" "runs/$A/train.log train.log" "selfcheck/$A/selfcheck.json selfcheck.json" "selfcheck/$A/PASS.json PASS.json" "argv/$A.argv.json argv.json" "runs/$A/train/summary.json summary.json" "runs/$A/train/train_log.jsonl train_log.jsonl" "runs/$A/train/ckpt_last.pt train/ckpt_last.pt"; do
    set -- $pr; [ -f "$d/$2" ] && continue; for t in 1 2 3; do pull "$R/$1" "$d/$2" && break; done || { echo "FAILED $A $2"; exit 1; }
  done
  want=$(grep -o '"ckpt_sha256": *"[0-9a-f]*"' "$d/RUN_RECORD.json" | cut -d'"' -f4)
  got=$(sha256sum "$d/train/ckpt_last.pt" | cut -c1-64)
  [ "$want" = "$got" ] || { echo "$A ckpt sha != RUN_RECORD"; exit 1; }
  { echo "# pulled $(ts)"; for f in RUN_RECORD.json train.log selfcheck.json PASS.json argv.json summary.json train_log.jsonl train/ckpt_last.pt; do echo "$(sha256sum "$d/$f" | cut -c1-64)  $f"; done; } > "$d/PULLED.txt"
done
rm -f $SB
for spec in "A187_C0R0Bc_s0:actcons_v2ef/C0R0Bc_s0" "A188_C0R1Bb_s0:r1_b2/C0R1Bb_s0" "A188_C0R1Bc_s0:r1_b2/C0R1Bc_s0"; do
  L=${spec%%:*}; BK=${spec#*:}; d=$OUT/$L
  HF_HUB_DISABLE_XET=1 "$PY" "$BANK" "$(cygpath -w "$d")" "$BK" 2>&1 || { echo "bank failed $L"; exit 1; }
  grep -E '^[0-9a-f]{64}  ' "$d/PULLED.txt" | sort > "$d/.p.sorted"; grep -E '^[0-9a-f]{64}  ' "$d/BANKED.txt" | sort > "$d/.b.sorted"
  cmp -s "$d/.p.sorted" "$d/.b.sorted" || { rm -f "$d/.p.sorted" "$d/.b.sorted"; echo "BANKED.txt != PULLED.txt for $L"; exit 1; }
  rm -f "$d/.p.sorted" "$d/.b.sorted"
done
echo PULL_BANK_DONE
