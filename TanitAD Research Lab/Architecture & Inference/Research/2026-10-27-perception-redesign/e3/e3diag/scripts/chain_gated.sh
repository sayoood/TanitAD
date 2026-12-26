#!/usr/bin/env bash
# The e3diag CPU chain, each step behind the MM memory gate (free commit >= 10 GB), max wait 8 h per step.
# 1 smoke (40 rasters; must finish rc 0)  2 wire mutation (synthetic, real functions)  3 full analysis.
# Writes DONE markers; never deletes anything. Status: run/<step>/gate.log, run/<step>/run.log, run/CHAIN_STATUS.txt
set -u
W=C:/Users/Admin/e3diag_work
S=$W/package/scripts
E=$W/package/evidence
ST=$W/run/CHAIN_STATUS.txt
mkdir -p "$E" "$W/run"
echo "chain start $(date -u +%FT%TZ)" >> "$ST"
bash "$S/run_gated.sh" "$W/run/smoke" 28800 "$S/e3diag_map5_w1.py" --out "$W/run/smoke/smoke.json" --limit 40
rc=$?; echo "smoke rc=$rc $(date -u +%FT%TZ)" >> "$ST"; [ $rc -eq 0 ] || exit $rc
bash "$S/run_gated.sh" "$W/run/mut" 28800 "$S/wire_mask_mutation.py" "$E/WIRE_MASK_MUTATION.json"
rc=$?; echo "mutation rc=$rc (1 = a check not as expected; read the JSON) $(date -u +%FT%TZ)" >> "$ST"
bash "$S/run_gated.sh" "$W/run/full" 28800 "$S/e3diag_map5_w1.py" --out "$E/E3DIAG_MAP5_W1.json"
rc=$?; echo "full rc=$rc $(date -u +%FT%TZ)" >> "$ST"
[ $rc -eq 0 ] && echo "CHAIN_DONE $(date -u +%FT%TZ)" >> "$ST"
exit $rc
