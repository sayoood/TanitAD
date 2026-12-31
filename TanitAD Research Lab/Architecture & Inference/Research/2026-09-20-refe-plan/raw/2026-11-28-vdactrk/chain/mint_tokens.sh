#!/bin/bash
# Mint the three launch-gate PASS tokens (refe_vdt_s0, refe_vdt_shuf, refe_vdt_s1) on a shipped export of $LANDED, under driverl-eval.
# Output: $RUN/gate_<arm>/PASS_*.json + $RUN/gate_<arm>.log ; markers $RUN/markers/MINT_<arm>.{DONE,FAILED} ; $RUN/markers/MINT.DONE when all 3 pass.
# Never edits a token or a shipped file. A gate that is not PASS leaves MINT_<arm>.FAILED and the chain below never trains that arm.
source E:/Projects/TanitAD-artifacts/vdactrk/chain/vdt_env.sh
set -u
export CUDA_VISIBLE_DEVICES=-1
M=$RUN/markers
say "MINT start pid $$ commit $LANDED"
if [ ! -f "$PKG/SHIP_MANIFEST.json" ]; then
  memgate mint_export
  mkdir -p "$TIP"
  git -C $MIRROR -c core.autocrlf=false archive $LANDED "$PKR/refe" "$PKR/splits" "$PKR/code" "$PKR/eval" "$PKR/raw/2026-11-28-vdactrk" | tar -x -C "$TIP" || { say "MINT export failed"; echo fail > $M/MINT.FAILED; exit 1; }
  cd "$PKG/refe" || exit 1
  $PYD launch_gate.py ship-manifest --pkg "$PKG" --commit $LANDED --git-dir $MIRROR/.git --repo-prefix "$PKR/" --out "$PKG/SHIP_MANIFEST.json" > $RUN/logs/ship.log 2>&1
  grep -q ZZSHIP_OK $RUN/logs/ship.log || { say "MINT ship-manifest not ZZSHIP_OK: $(tail -2 $RUN/logs/ship.log | tr '\n' ' ' | cut -c1-300)"; echo fail > $M/MINT.FAILED; exit 1; }
  say "ship-manifest: $(grep -o 'ZZSHIP_OK.*' $RUN/logs/ship.log | head -1 | cut -c1-120)"
fi
cd "$PKG/refe" || exit 1
rc_all=0
for arm in s0 shuf s1; do
  P=$(prof_for $arm); G=$RUN/gate_$arm
  if ls $G/PASS_*.json > /dev/null 2>&1; then say "MINT $arm: token exists, skip"; continue; fi
  ARGS=$(args_for $arm)
  memgate mint_$arm
  $PYD launch_gate.py refusals --profile $P --args "$ARGS" > $G.refusals.log 2>&1; say "MINT $arm refusals rc $?"
  say "MINT $arm gate run start"
  $PYD launch_gate.py run --profile $P --pkg "$PKG" --args "$ARGS" --out-dir "$G" > $G.log 2>&1
  rc=$?
  if ls $G/PASS_*.json > /dev/null 2>&1; then
    say "MINT $arm PASS: $(ls $G/PASS_*.json | head -1) (run rc $rc)"; date -u +%FT%TZ > $M/MINT_$arm.DONE
  else
    say "MINT $arm NOT PASS (rc $rc): see $G.log"; echo "rc $rc" > $M/MINT_$arm.FAILED; rc_all=1
  fi
done
[ $rc_all -eq 0 ] && { date -u +%FT%TZ > $M/MINT.DONE; say "MINT DONE: three tokens"; } || say "MINT finished with a non-PASS gate"
