#!/usr/bin/env bash
# pull_axc1d.sh -- ADD178 AXC1D: pull AXC1D_s0/s1 from the pod (read-only), sha256 vs the pod's sha256sum, write PULLED.txt, write anticopy/b2fam/AXC1D_SHA.json (the evaluated stripped checkpoints' sha256),
# bank via pod/bank_hf.py to auximag/<run> (private HF model repo Sayood/tanitad-v8proof-fork-bank, HF_HUB_DISABLE_XET=1, hub-verified sha256, token read in place by bank_hf.py, never printed).
# Pattern of pull_axc1.sh. Starts only when /workspace/v8proof/run_axc1d/AXC1D_CHAIN.DONE exists on the pod: with --wait it polls (script polling, no model turns; 36 h limit), without it it exits 2 when the marker is absent.
# A STOP.txt in the pod run folder ends it with exit 3. Never touches the pod's run folder, its processes or the GPU (read-only cat / sha256sum / test -e).
W=/f/TanitAD-scratch/v8proof/pod; P=$W/pssh.sh; OUT=${AXC1D_OUT:-/c/Users/Admin/v8proof_runs}; R=/workspace/v8proof/run_axc1d
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; BANK=$(cygpath -w $W/bank_hf.py)
B=/f/TanitAD-scratch/v8proof/anticopy/b2fam
ts() { date '+%Y-%m-%d %H:%M:%S'; }
pod() { timeout 120 bash "$P" "$1" 2>/dev/null </dev/null | tr -d '\r' | tail -1; }
WAIT=0; [ "${1:-}" = "--wait" ] && WAIT=1
T0=$(date +%s)
while :; do
  s=$(pod "if [ -e $R/AXC1D_CHAIN.DONE ]; then echo DONE; elif [ -e $R/STOP.txt ]; then echo STOP; else echo WAIT; fi")
  case "$s" in
    DONE) break ;;
    STOP) echo "pod chain wrote STOP.txt: not pulling"; exit 3 ;;
    *) [ $WAIT = 1 ] || { echo "AXC1D_CHAIN.DONE absent on the pod (state '$s')"; exit 2; }
       [ $(( $(date +%s) - T0 )) -gt 129600 ] && { echo "gave up waiting for AXC1D_CHAIN.DONE"; exit 4; }
       sleep 120 ;;
  esac
done
pull() {
  local rs; rs=$(pod "sha256sum '$1' | cut -c1-64")
  [ ${#rs} = 64 ] || { echo "no sha for $1"; return 1; }
  mkdir -p "$(dirname "$2")"
  timeout 3000 bash "$P" "cat '$1'" > "$2.part" 2>/dev/null </dev/null
  if [ "$(sha256sum "$2.part" | cut -c1-64)" != "$rs" ]; then echo "MISMATCH $1"; rm -f "$2.part"; return 1; fi
  mv "$2.part" "$2"; echo "[$(ts)] ok ${rs:0:16} $2"
}
for A in AXC1D_s0 AXC1D_s1; do
  d=$OUT/$A
  for pr in "runs/$A/RUN_RECORD.json RUN_RECORD.json" "runs/$A/train.log train.log" "selfcheck/$A/selfcheck.json selfcheck.json" "argv/$A.argv.json argv.json" "runs/$A/train/summary.json summary.json" "runs/$A/train/train_log.jsonl train_log.jsonl" "runs/$A/train/ckpt_last.pt train/ckpt_last.pt" "runs/$A/stripped/ckpt_stripped.pt stripped/ckpt_stripped.pt"; do
    set -- $pr; [ -f "$d/$2" ] && continue; for t in 1 2 3; do pull "$R/$1" "$d/$2" && break; done || { echo "FAILED $A $2"; exit 1; }
  done
  want=$(grep -o '"ckpt_sha256": *"[0-9a-f]*"' "$d/RUN_RECORD.json" | cut -d'"' -f4)
  got=$(sha256sum "$d/train/ckpt_last.pt" | cut -c1-64)
  [ "$want" = "$got" ] || { echo "$A ckpt sha != RUN_RECORD"; exit 1; }
  { echo "# pulled $(ts)"; for f in RUN_RECORD.json train.log selfcheck.json argv.json summary.json train_log.jsonl train/ckpt_last.pt stripped/ckpt_stripped.pt; do echo "$(sha256sum "$d/$f" | cut -c1-64)  $f"; done; } > "$d/PULLED.txt"
done
# the evaluated (i1-stripped) checkpoints' sha256 table the box-2 queue and the ship step verify against (written from the files just pulled; content, not a typed value)
"$PY" -I -B "$B/mk_axc1d_sha.py" --write || { echo "AXC1D_SHA.json not written"; exit 1; }
for A in AXC1D_s0 AXC1D_s1; do
  d=$OUT/$A
  HF_HUB_DISABLE_XET=1 "$PY" "$BANK" "$(cygpath -w "$d")" "auximag/$A" 2>&1 || { echo "bank failed $A"; exit 1; }
  # banked == pulled, row by row (content: the sha256 column of BANKED.txt against the one of PULLED.txt)
  grep -E '^[0-9a-f]{64}  ' "$d/PULLED.txt" | sort > "$d/.p.sorted"; grep -E '^[0-9a-f]{64}  ' "$d/BANKED.txt" | sort > "$d/.b.sorted"
  cmp -s "$d/.p.sorted" "$d/.b.sorted" || { rm -f "$d/.p.sorted" "$d/.b.sorted"; echo "BANKED.txt != PULLED.txt for $A"; exit 1; }
  rm -f "$d/.p.sorted" "$d/.b.sorted"
done
echo PULL_BANK_DONE
