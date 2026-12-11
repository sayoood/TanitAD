#!/usr/bin/env bash
# pull_acfam.sh -- steps 5 and 6 of drive_acfam.sh, run by hand 2026-12-06 after the driver stopped on its 8 GB C: floor (11 runs are ~270 MB; floor here 1 GB).
# drive_acfam.sh -- ADD156 + ADD174 four-family T1-kin rollouts on box 2 (11 runs, one queue job), queued BEHIND C:/Users/Admin/box2_ship/BOX2_BUSY.txt. Script polling only.
# Steps: (1) wait until mk_acfam_sha.py succeeds (all 11 evaluated checkpoints exist and hash to INPUTS_LIST.json); (2) wait until BOX2_BUSY.txt is absent 15 consecutive minutes;
# (3) take it with noclobber, ship ckpts + queue + job file, verify sha256 on box 2, release it; (4) chain_rhacc.sh acfam_q (takes the lock itself, telemetry + temperature guard);
# (5) pull each run to FAM/pull, sha256-verify against box 2, delete the box-2 copy by literal path (logged), then the 11 shipped ckpt dirs; (6) reads_acfam.sh (engines, best effort).
# Markers on stdout: ZZACFAM-STOP <why> | ZZACFAM-DONE. Never touches the lock while another card holds it.
set -u
V=/f/TanitAD-scratch/v8proof; B=$V/anticopy/b2fam; CH=$V/rhacc10k/chain; HK=$V/rulefc/hk
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 tanitad-box2"
M=/c/Users/Admin/box2_ship/BOX2_BUSY.txt
RD=/c/Users/Admin/v8proof_reads; FAM=$RD/fam; mkdir -p $FAM/pull
SB=$FAM/sb.txt; DEL=$B/DELETIONS.log
RUNS="RKHI_s0 CTL_s0 AXRK_s0 AX1_s0 CTLb_s0 RKLO_s0 RKHI_s1 CTL_s1 AXRK_s1 AX1_s1 RKLO_s1"
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
stop() { echo "ZZACFAM-STOP $1 $(ts)"; exit 2; }
T0=$(date +%s); LIMIT=86400
key() { local r=$1; echo "ACX_${r%_s*}_s${r##*_s}"; }
akey() { local r=$1; echo "AC_${r%_s*}_s${r##*_s}"; }
cki() { $PY -I -B -c "import json,sys;print(json.load(open('C:/Users/Admin/v8proof_reads/INPUTS_LIST.json'))[sys.argv[1]]['ckpt'])" "$1"; }
# (5) pull + verify + delete box-2 copies (own temp, re-creatable from the banked checkpoints)
b2hash() { $SSH "powershell -NoProfile -Command \"\$r='$1'; Get-ChildItem -LiteralPath \$r -Recurse -File | ForEach-Object { (Get-FileHash -Algorithm SHA256 -LiteralPath \$_.FullName).Hash.ToLower() + ' ' + \$_.FullName.Substring(\$r.Length + 1).Replace('\\','/') }\"" 2>/dev/null | tr -d '\r'; }
for r in $RUNS; do
  a=$(akey $r); dst=$FAM/pull; [ -e "$dst/$a" ] && stop "exists $dst/$a"
  df=$(df -k /c | awk 'NR==2{print int($4/1048576)}'); [ "$df" -ge 1 ] || stop "C: free ${df} GB"
  printf 'get -r /D:/tanitad/rhacc10k/runs/%s %s/%s\n' "$a" "$dst" "$a" > $SB
  sftp -b $SB -o BatchMode=yes tanitad-box2 > /dev/null 2>&1 || stop "pull $a"
  b2hash "D:\\tanitad\\rhacc10k\\runs\\$a" > "$dst/$a.box2sha.txt"
  v=$($PY -I -B $HK/verify_pull.py "$dst/$a.box2sha.txt" "$dst/$a"); echo "$(ts) $a $v"
  [[ "$v" == VERIFY-OK* ]] || stop "verify $a"
  o=$($SSH "powershell -NoProfile -Command \"\$p='D:\\tanitad\\rhacc10k\\runs\\$a'; \$s=(Get-ChildItem -LiteralPath \$p -Recurse -File | Measure-Object -Sum Length).Sum; Remove-Item -LiteralPath \$p -Recurse -Force; \$p + ' ' + \$s + ' bytes removed=' + (-not (Test-Path -LiteralPath \$p))\"" 2>/dev/null | tr -d '\r' | tail -n1)
  echo "$(ts) DELETED-ON-BOX2 $o"; echo "$(ts) $o (pulled + sha-verified to $dst/$a)" >> $DEL
done
for r in $RUNS; do
  k=$(key $r)
  o=$($SSH "powershell -NoProfile -Command \"\$p='D:\\tanitad\\rhacc10k\\inputs\\$k'; \$s=(Get-ChildItem -LiteralPath \$p -Recurse -File | Measure-Object -Sum Length).Sum; Remove-Item -LiteralPath \$p -Recurse -Force; \$p + ' ' + \$s + ' bytes removed=' + (-not (Test-Path -LiteralPath \$p))\"" 2>/dev/null | tr -d '\r' | tail -n1)
  echo "$(ts) DELETED-ON-BOX2 $o"; echo "$(ts) $o (shipped copy; source on C: exports/stripped, banked on HF)" >> $DEL
done
echo "ZZACFAM-DONE $(ts)"
bash $B/reads_acfam.sh > $B/reads_acfam.out 2>&1; tail -n 5 $B/reads_acfam.out
