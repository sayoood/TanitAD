#!/usr/bin/env bash
# verify_a182_local.sh -- compare every pulled ADD181 file with the pod's sha256 (after a racing double pull). Prints OK/BAD per file; BAD files are renamed to <name>.bad so pull_a182.sh re-pulls them.
P=/f/TanitAD-scratch/v8proof/pod/pssh.sh; OUT=/c/Users/Admin/v8proof_runs; R=/workspace/v8proof/run_a182
pod() { timeout 120 bash "$P" "$1" 2>/dev/null </dev/null | tr -d '\r' | tail -1; }
for A in U2D10_s0 U2D3_s0; do
  d=$OUT/A182_$A
  for pr in "runs/$A/RUN_RECORD.json RUN_RECORD.json" "runs/$A/train.log train.log" "selfcheck/$A/selfcheck.json selfcheck.json" "selfcheck/$A/PASS.json PASS.json" "argv/$A.argv.json argv.json" "runs/$A/train/summary.json summary.json" "runs/$A/train/train_log.jsonl train_log.jsonl" "runs/$A/train/ckpt_last.pt train/ckpt_last.pt"; do
    set -- $pr; f=$d/$2
    [ -f "$f" ] || { echo "ABSENT $A $2"; continue; }
    rs=$(pod "sha256sum '$R/$1' | cut -c1-64"); ls_=$(sha256sum "$f" | cut -c1-64)
    if [ ${#rs} = 64 ] && [ "$rs" = "$ls_" ]; then echo "OK $A $2 ${rs:0:16}"; else echo "BAD $A $2"; mv "$f" "$f.bad"; fi
  done
  ls "$d"/*.part "$d"/train/*.part 2>/dev/null | sed 's/^/PART /'
done
echo ZZVERIFY-DONE
