#!/usr/bin/env bash
# A1X-C zero-latency launch chain (PREREG_NT_DECIDE_AMENDMENT2). Run ON THOR, detached, by the Master Mind:
#   nohup bash a1x_chain.sh --commit <SHA40> --devbox-evidence <dir> --suite-verdict <file> > /home/nvidia/r8ns/nt/a1x_chain.out 2>&1 &
#   bash a1x_chain.sh --dry ...    prints every step and runs the safe checks only; waits for nothing, launches nothing, takes no lock.
# It START ONLY on E3's done-marker (r9e3-K2DC02/summary.json with done:true AND a zerograd_gate record). No model turns: it polls.
# Steps: W (wait E3) -> D (disk) -> bind (G-MAP/BOX-OVERFIT, GPU ~2 h) -> gate (hours) -> fire (verify, R1 stage, R2, supervisor)
#        -> R3 (first logged step after 12,478; on FAIL the run is stopped: supervisor first, then the trainer, by pid files).
# Exit codes: 0 ok | 2 usage | 4 E3 not done / failed | 5 E3 zero-grad FAIL | 6 disk | 7 a step refused | 8 R3 FAIL (run stopped).
set -u
DRY=0; [ "${1:-}" = "--dry" ] && { DRY=1; shift; }
COMMIT=""; CODE="${CODE:-/home/nvidia/r8ns/nt/launch_tree}"; DEVEV=""; SUITE=""; PICOST="${PICOST:-/home/nvidia/r8ns/nt/pi_cost_approval_nt-a1-s0_20261025.json}"
NT=/home/nvidia/r8ns/nt; ARM=nt-a1x-cont-s0; OUT=$NT/runs/$ARM; A1=$NT/runs/nt-a1-s0
E3RUN="${E3RUN:-/home/nvidia/r8ns/r9e3/runs/r9e3-K2DC02}"
MIN_FREE_G="${MIN_FREE_G:-20}"; export MIN_FREE_G                     # A1X-C needs ~8 GB new (ESTIMATED); a1x_prelaunch.sh's disk preflight reads this
TOOLS="${A1X_TOOLS:-$NT/a1x_tools}"; export A1X_TOOLS="$TOOLS"
while [ $# -gt 0 ]; do case "$1" in
  --commit) COMMIT="$2"; shift 2;; --code) CODE="$2"; shift 2;; --devbox-evidence) DEVEV="$2"; shift 2;;
  --suite-verdict) SUITE="$2"; shift 2;; --pi-cost-approval) PICOST="$2"; shift 2;; --nt) NT="$2"; shift 2;;
  *) echo "usage: a1x_chain.sh [--dry] --commit SHA40 --devbox-evidence DIR --suite-verdict FILE [--code DIR] [--pi-cost-approval F]"; exit 2;; esac; done
[ "${#COMMIT}" = 40 ] || { echo "a1x_chain: --commit must be 40 chars"; exit 2; }
say() { echo "[a1x_chain $(date -u +%FT%TZ)] $*"; }
PRE=("bash" "$CODE/stack/scripts/a1x_prelaunch.sh"); PRE_ARGS=(--code "$CODE" --commit "$COMMIT" --arm "$ARM" --out-root "$NT")
run() { if [ "$DRY" = 1 ]; then say "DRY would run: $*"; return 0; else "$@"; fi; }
e3_state() {   # DONE | FAIL | RUNNING   -- read from ARTIFACTS (sup_refcv7.sh: DONE_MARKER = <out>/summary.json, G5 zerograd_gate record)
  [ -f "$E3RUN/ZEROGRAD_FAIL.json" ] && { echo FAIL; return; }
  if [ -f "$E3RUN/summary.json" ] && grep -q '"done"[[:space:]]*:[[:space:]]*true' "$E3RUN/summary.json" && grep -q '"zerograd_gate"' "$E3RUN/summary.json"; then echo DONE; else echo RUNNING; fi; }

# ---- W: wait for E3 (never start while it trains; the GPU lock is also held by E3 via inherited fd 9, so gpu_take would block anyway)
if [ "$DRY" = 1 ]; then say "DRY: E3 state now = $(e3_state) ($E3RUN)"; else
  while :; do s="$(e3_state)"; [ "$s" = DONE ] && break
    [ "$s" = FAIL ] && { say "E3 FAILED its zero-grad gate ($E3RUN/ZEROGRAD_FAIL.json): NOT starting A1X-C"; exit 5; }
    sleep 120; done; say "E3 done-marker present: starting"; fi
# ---- D: disk (this host's / had ~23 GB free on 2026-12-03; A1X-C ~8 GB; E3's own outputs and anything else queued also land here)
FREE="$(df -BG --output=avail "$NT" 2>/dev/null | tail -1 | tr -dc 0-9)"; say "free on $NT: ${FREE:-?} GB (floor $MIN_FREE_G)"
[ "${FREE:-0}" -ge "$MIN_FREE_G" ] || { [ "$DRY" = 1 ] && say "DRY: WOULD REFUSE (disk)" || { say "REFUSED: disk below floor"; exit 6; }; }
[ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && { say "REFUSED: $OUT is not empty before staging"; [ "$DRY" = 1 ] || exit 7; }
for f in "$TOOLS/a1x_stage.sh" "$TOOLS/a1x_r2_check.py" "$TOOLS/a1x_r3_check.py" "$CODE/stack/scripts/a1x_prelaunch.sh" "$PICOST" "$A1/ckpt.pt" "$A1/model_ema.pt"; do
  [ -e "$f" ] && say "present: $f" || { say "MISSING: $f"; [ "$DRY" = 1 ] || exit 7; }; done
# ---- bind -> gate -> fire (a1x_prelaunch.sh = nt_prelaunch.sh with arm/profile/disk/stage edits; verdicts are read from artifacts inside)
if [ "$DRY" = 1 ]; then for m in bind gate fire; do "${PRE[@]}" --dry-run "$m" "${PRE_ARGS[@]}" 2>&1 | tail -3 | sed "s/^/  [dry $m] /"; done
else
  "${PRE[@]}" bind "${PRE_ARGS[@]}" > "$NT/a1x_bind.out" 2>&1 || true;  grep -q ZZNTBIND-OKZZ "$NT/a1x_bind.out" || { say "bind refused: $NT/a1x_bind.out"; exit 7; }
  # ---- MM 2026-12-05 (a1x_chain_cf85_waitev.sh, the ONLY change vs the tool a1x_chain.sh): bind runs on the idle GPU while the
  # dev-box half runs; wait here (<= 6 h) for its evidence before gate. A FAIL status exits 7 at once (the gate would refuse it anyway).
  w=0; while :; do
    st="$(/usr/bin/python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status",""))' "$DEVEV/evidence/G-SUITE-PINNED.json" 2>/dev/null < /dev/null)"
    [ "$st" = PASS ] && { say "dev-box evidence PASS: $DEVEV"; break; }
    [ -n "$st" ] && { say "dev-box evidence status $st: NOT gating ($DEVEV)"; exit 7; }
    [ "$w" -ge 21600 ] && { say "dev-box evidence absent after 6 h: NOT gating ($DEVEV)"; exit 7; }
    sleep 120; w=$((w+120)); done
  GA=(gate "${PRE_ARGS[@]}" --pi-cost-approval "$PICOST"); [ -n "$DEVEV" ] && GA+=(--devbox-evidence "$DEVEV"); [ -n "$SUITE" ] && GA+=(--suite-verdict "$SUITE")
  "${PRE[@]}" "${GA[@]}" > "$NT/a1x_gate.out" 2>&1 || true;              grep -q ZZNTGATE-PASSZZ "$NT/a1x_gate.out" || { say "gate not PASS: $NT/a1x_gate.out"; exit 7; }
  "${PRE[@]}" fire "${PRE_ARGS[@]}" > "$NT/a1x_fire.out" 2>&1 || true;   grep -q ZZNTFIRE-OKZZ "$NT/a1x_fire.out" || { say "fire refused: $NT/a1x_fire.out"; exit 7; }
fi
# ---- R3: the first logged row after step 12,478 is step 12,500 (log_every 50): ~22 steps x 9.1 s ~ 3.5 min after the resume + startup
say "R3: waiting for a logged row with step > 12478 in $OUT/metrics.jsonl"
if [ "$DRY" = 1 ]; then say "DRY would run: python $TOOLS/a1x_r3_check.py --run-dir $OUT --a1-metrics $A1/metrics.jsonl --out $OUT/../a1x_r3.json (poll 60 s, <= 40 min)"; exit 0; fi
PY=/home/nvidia/venvs/tanitad-train/bin/python; rc=3; t=0
while [ "$rc" = 3 ] && [ "$t" -lt 2400 ]; do sleep 60; t=$((t+60)); "$PY" "$TOOLS/a1x_r3_check.py" --run-dir "$OUT" --a1-metrics "$A1/metrics.jsonl" --out "$NT/a1x_r3.json" > "$NT/a1x_r3.out" 2>&1; rc=$?; done
if [ "$rc" = 0 ]; then say "R3_PASS: $(cat "$NT/a1x_r3.out")"; exit 0; fi
say "R3 rc=$rc (FAIL or no row in 40 min): STOPPING the run. $(cat "$NT/a1x_r3.out")"
SP="$(grep -o 'supervisor pid [0-9]*' "$OUT/sup_$ARM.log" 2>/dev/null | tail -1 | tr -dc 0-9)"; TP="$(cat "$OUT/train.pid" 2>/dev/null | tr -dc 0-9)"
[ -n "$SP" ] && kill "$SP"; sleep 3; [ -n "$TP" ] && kill "$TP"       # supervisor FIRST (else it relaunches), then the trainer: by pid file, never pkill -f
touch "$OUT/R3_FAIL_STOPPED"; exit 8
