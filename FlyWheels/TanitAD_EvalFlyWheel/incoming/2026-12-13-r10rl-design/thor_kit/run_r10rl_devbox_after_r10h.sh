#!/bin/bash
# run_r10rl_devbox_after_r10h.sh -- MM 4a3d05, 2026-12-17. Runs R10-RL's dev-box half (G-SUITE-PINNED of the pin commit d3e50e9a, profile r10rl)
# right AFTER R10-H's dev-box half, never beside it, and never beside REFe's l2_train.py:
#   (a) R10H_DEVBOX_RELEASED.txt was rewritten AFTER this script started, saying "R10-H dev-box half over" or "deadline passed";
#   (b) then the same readiness as rerun_r10h.sh, held for 6 reads 2 min apart (10+ min): F:/ntgate/gsw empty, no evidence dir of this run,
#       F: >= 22 GB, no python l2_train.py, free commit >= 8.5 GB.
# Claims the dev box exactly as rerun_r10h.sh does: deletes the release file when it STARTS, rewrites it when the half ends (REFe's starter holds on it).
# Gives up at the deadline (epoch seconds, arg 1). Last line: ZZR10RLDEVQ-<WHAT>.
DEADLINE="${1:?deadline epoch seconds}"
C=d3e50e9a36669aab680565f91c0c5dd69e46eb94; ARM=nt-r10rl-s0
D=C:/Users/Admin/r10rl_a2/tree/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-r10rl-design/thor_kit/r10rl_devbox_pinned.sh
ARGV=C:/Users/Admin/r10rl_wip/final_d3e/nt-r10rl-s0.argv.json
WANT_ARGV=de28e80ef25a214c56a9e0631f1134219cf1b2ba5120ac3df2d9aa6e6f07d743
export R10RLDEV_CAPPED=C:/Users/Admin/r10s3_gate/kit_c/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-14-r10s3-gate-suites/capped2.py
REL=C:/Users/Admin/r10s3_gate/R10H_DEVBOX_RELEASED.txt
L=C:/Users/Admin/r10rl_wip/r10rl_devbox_d3e.log
START=$(date +%s)
[ "$(sha256sum < "$ARGV" | cut -c1-64)" = "$WANT_ARGV" ] || { echo "ZZR10RLDEVQ-REFUSED the argv is not the Thor-filled final argv (sha256 $WANT_ARGV)"; exit 3; }
# (a) R10-H's dev-box half is over
while :; do
  [ "$(date +%s)" -ge "$DEADLINE" ] && { echo "ZZR10RLDEVQ-DEADLINE waiting for R10-H, nothing started"; exit 0; }
  if [ -f "$REL" ] && [ "$(stat -c %Y "$REL")" -gt "$START" ] && grep -q -E "R10-H dev-box half over|deadline passed" "$REL"; then break; fi
  sleep 120
done
echo "$(date -u +%FT%TZ) R10-H released: $(head -c 120 "$REL")" >> "$L"
# (b) readiness, 10+ min continuous
ok=0
while :; do
  [ "$(date +%s)" -ge "$DEADLINE" ] && { echo "ZZR10RLDEVQ-DEADLINE after R10-H, nothing started"; exit 0; }
  ready=1
  [ -z "$(ls -A /f/ntgate/gsw 2>/dev/null)" ] || ready=0
  [ -e "/f/ntgate/ntev/devbox_evidence_${C:0:12}_$ARM" ] && ready=0
  ffree=$(df -BG --output=avail /f | tail -n 1 | tr -dc 0-9); [ -n "$ffree" ] && [ "$ffree" -ge 22 ] || ready=0
  powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'l2_train\.py' }) { exit 1 } else { exit 0 }" || ready=0
  f=$(bash C:/Users/Admin/r10scr_gate/memguard.sh 0.1 2>&1 | grep -oE 'commit free [0-9.]+' | grep -oE '[0-9.]+$' | tail -n 1)
  if [ "$ready" = 1 ] && [ -n "$f" ] && awk -v f="$f" 'BEGIN{exit !(f >= 8.5)}'; then ok=$((ok + 1)); else ok=0; fi
  [ $ok -ge 6 ] && break
  sleep 120
done
rm -f "$REL"   # claim the dev box (REFe's starter holds while the file is absent)
echo "$(date -u +%FT%TZ) R10-RL DEV-BOX START free ${f} GB F ${ffree} GB" >> "$L"
bash "$D" "$C" "$ARM" "$ARGV" >> "$L" 2>&1; rc=$?
echo "$(date -u +%FT%TZ) R10-RL dev-box half over, rc $rc" > "$REL"
echo "ZZR10RLDEVQ-END rc $rc: $(tail -n 1 "$L" | cut -c1-200)"
