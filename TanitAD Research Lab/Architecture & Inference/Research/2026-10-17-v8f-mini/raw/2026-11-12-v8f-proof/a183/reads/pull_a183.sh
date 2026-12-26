#!/usr/bin/env bash
# pull_a183.sh -- ADD183: pull the 4 pod runs (read-only), sha256 vs the pod's sha256sum AND vs the run records, PULLED.txt per run, bank via pod/bank_hf.py under add183/<RUN> (private HF model repo,
# HF_HUB_DISABLE_XET=1, hub-verified sha256, token read in place, never printed). Pattern of pull_a176.sh. Local folder C:/Users/Admin/v8proof_runs/A183_<RUN> (the phase-2 checkpoint is laid out as train/ckpt_last.pt
# so mk_a183_sha.py / a183_cfg_export.py read it as for ADD176); phase 1 sits beside it under p1/ (checkpoint, log, summary: the adapter warm-up's loss curve is reported, card section 9). Exit 2 when
# run_a183/A183_CHAIN.DONE is absent on the pod.
W=/f/TanitAD-scratch/v8proof/pod; P=$W/pssh.sh; OUT=${A183_OUT:-/c/Users/Admin/v8proof_runs}; Z=/workspace/v8proof/run_a183
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; BANK=$(cygpath -w $W/bank_hf.py)
ts() { date '+%Y-%m-%d %H:%M:%S'; }
pod() { timeout 120 bash "$P" "$1" 2>/dev/null </dev/null | tr -d '\r' | tail -1; }
s=$(pod "if [ -e $Z/A183_CHAIN.DONE ]; then echo DONE; elif [ -e $Z/STOP.txt ]; then echo STOP; else echo WAIT; fi")
[ "$s" = DONE ] || { echo "A183_CHAIN.DONE absent on the pod (state '$s')"; exit 2; }
pull() {
  local rs; rs=$(pod "sha256sum '$1' | cut -c1-64")
  [ ${#rs} = 64 ] || { echo "no sha for $1"; return 1; }
  mkdir -p "$(dirname "$2")"
  timeout 3000 bash "$P" "cat '$1'" > "$2.part" 2>/dev/null </dev/null
  if [ "$(sha256sum "$2.part" | cut -c1-64)" != "$rs" ]; then echo "MISMATCH $1"; rm -f "$2.part"; return 1; fi
  mv "$2.part" "$2"; echo "[$(ts)] ok ${rs:0:16} $2"
}
RUNS="INTW_s0 CTLrW_s0 INTW_s1 CTLrW_s1"
mkdir -p "$OUT/A183_CHAIN"
for f in GPU_LEDGER.json A183_RENDER.json smoke/SMOKE_PACE.json; do pull "$Z/$f" "$OUT/A183_CHAIN/$f" || exit 1; done
for A in $RUNS; do
  d=$OUT/A183_$A
  for pr in "runs/$A/p2/RUN_RECORD.json RUN_RECORD.json" "runs/$A/p2/train.log train.log" "selfcheck/${A}_p2/selfcheck.json selfcheck.json" "selfcheck/${A}_p2/PASS.json PASS.json" "argv/${A}_p2.argv.json argv.json" \
            "runs/$A/p2/summary.json summary.json" "runs/$A/p2/train_log.jsonl train_log.jsonl" "runs/$A/p2/ckpt_last.pt train/ckpt_last.pt" \
            "runs/$A/p1/RUN_RECORD.json p1/RUN_RECORD.json" "runs/$A/p1/train.log p1/train.log" "selfcheck/${A}_p1/selfcheck.json p1/selfcheck.json" "selfcheck/${A}_p1/PASS.json p1/PASS.json" "argv/${A}_p1.argv.json p1/argv.json" \
            "runs/$A/p1/summary.json p1/summary.json" "runs/$A/p1/train_log.jsonl p1/train_log.jsonl" "runs/$A/p1/ckpt_last.pt p1/ckpt_last.pt"; do
    set -- $pr; [ -f "$d/$2" ] && continue; for t in 1 2 3; do pull "$Z/$1" "$d/$2" && break; done || { echo "FAILED $A $2"; exit 1; }
  done
  for ph in "" p1/; do
    want=$(grep -o '"ckpt_sha256": *"[0-9a-f]*"' "$d/${ph}RUN_RECORD.json" | cut -d'"' -f4)
    got=$(sha256sum "$d/${ph}$( [ -z "$ph" ] && echo train/ )ckpt_last.pt" | cut -c1-64)
    [ "$want" = "$got" ] || { echo "$A ${ph:-p2} ckpt sha != RUN_RECORD ($want $got)"; exit 1; }
  done
  { echo "# pulled $(ts)"; for f in RUN_RECORD.json train.log selfcheck.json PASS.json argv.json summary.json train_log.jsonl train/ckpt_last.pt p1/RUN_RECORD.json p1/train.log p1/selfcheck.json p1/PASS.json p1/argv.json p1/summary.json p1/train_log.jsonl p1/ckpt_last.pt; do echo "$(sha256sum "$d/$f" | cut -c1-64)  $f"; done; } > "$d/PULLED.txt"
done
for A in $RUNS; do
  d=$OUT/A183_$A
  HF_HUB_DISABLE_XET=1 "$PY" "$BANK" "$(cygpath -w "$d")" "add183/$A" 2>&1 || { echo "bank failed $A"; exit 1; }
  grep -E '^[0-9a-f]{64}  ' "$d/PULLED.txt" | sort > "$d/.p.sorted"; grep -E '^[0-9a-f]{64}  ' "$d/BANKED.txt" | sort > "$d/.b.sorted"
  cmp -s "$d/.p.sorted" "$d/.b.sorted" || { rm -f "$d/.p.sorted" "$d/.b.sorted"; echo "BANKED.txt != PULLED.txt for $A"; exit 1; }
  rm -f "$d/.p.sorted" "$d/.b.sorted"
done
echo PULL_BANK_DONE
