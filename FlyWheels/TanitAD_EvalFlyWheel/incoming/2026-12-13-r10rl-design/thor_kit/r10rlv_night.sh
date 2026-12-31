#!/bin/bash
# PI "Yes, tonight" (2026-12-22): Windows half of the launch gate at 01:00 local on 12-23; on PASS the Thor chain of b941030d starts again (gate, then fire: PI go 12-22 for nt-r10rl-veto-s0).
# usage: dev_night.sh [dry]   dry = only the waits are skipped and nothing is started
C=b941030da7dcb55e6b51c880ff1147dc34fa0c50; ARM=nt-r10rl-veto-s0; V=C:/Users/Admin/r10rl_s2_1221/veto; I=$V/kit_b941030da7dc/FlyWheels/TanitAD_EvalFlyWheel/incoming
KIT="$I/2026-12-13-r10rl-design/thor_kit/r10rl_devbox_pinned.sh"; ARGV="$V/final_b941030da7dc/$ARM.argv.json"; L=$V/devnight_b941030da7dc.log; TH=tanitad-thor-wifi
K=/home/nvidia/r8ns/nt/r10rl_kit; STAT=$K/b941030da7dc/STATUS.txt
say() { echo "$(date +%FT%T) $*"; }
start=$(date -d "2026-12-23 01:00:00" +%s); now=$(date +%s); w=$((start - now))
[ -s "$KIT" ] && [ -s "$ARGV" ] && [ -z "$(ls -A F:/ntgate/gsw)" ] && [ ! -e "F:/ntgate/ntev/devbox_evidence_b941030da7dc_$ARM" ] || { say "ZZNIGHT-STOP not ready"; exit 3; }
[ "$w" -gt -3600 ] || { say "ZZNIGHT-STOP past the agreed window"; exit 3; }
say "wait ${w}s"; if [ "${1:-}" = dry ]; then say "ZZNIGHT-DRY-OK"; exit 0; fi
while [ "$(date +%s)" -lt "$start" ]; do sleep 30; done
say "start; free C $(df -Pk /c | awk 'NR==2{print int($4/1048576)}') GB, F $(df -Pk /f | awk 'NR==2{print int($4/1048576)}') GB"
# at most 60 polls of one minute for free memory: the check starts by about 02:00 or not at all
export R10RLDEV_MIN_C_GB=7 R10RLDEV_MIN_COMMIT_GB=13 R10RLDEV_MAX_POLLS=60 R10RLDEV_CAPPED=$I/2026-12-14-r10s3-gate-suites/capped2.py
bash "$KIT" $C $ARM "$ARGV" > "$L" 2>&1
if ! tail -n 1 "$L" | grep -q "^ZZR10RLDEV-SHIP-OK"; then say "ZZNIGHT-STOP Windows check: $(tail -n 2 "$L" | tr '\n' ' ' | cut -c1-400)"; exit 4; fi
say "Windows check PASS, evidence on Thor"
b=$(timeout 60 ssh -n -o BatchMode=yes -o ConnectTimeout=20 $TH "wc -l < $STAT" | tr -dc 0-9); [ -n "$b" ] || { say "ZZNIGHT-STOP Thor not reachable, chain not started"; exit 5; }
timeout 60 ssh -n -o BatchMode=yes -o ConnectTimeout=20 $TH "nohup setsid bash $K/r10rlv_thor_b941030da7dc.sh chain $C > $K/b941030da7dc/chain2.out 2>&1 < /dev/null & sleep 2; echo started"
for i in $(seq 1 180); do sleep 60
  s=$(timeout 60 ssh -n -o BatchMode=yes -o ConnectTimeout=20 $TH "tail -n +$((b + 1)) $STAT" 2>/dev/null)
  m=$(echo "$s" | grep -E "ZZR10RLV-(FIRED|STOP)" | tail -n 1); [ -n "$m" ] && { say "ZZNIGHT-THOR $m"; exit 0; }
done
say "ZZNIGHT-STOP no gate result after 3 h; last: $(echo "$s" | tail -n 1)"; exit 6
