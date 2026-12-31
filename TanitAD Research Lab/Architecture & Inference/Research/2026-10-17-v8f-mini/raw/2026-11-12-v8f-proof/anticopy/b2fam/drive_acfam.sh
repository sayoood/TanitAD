#!/usr/bin/env bash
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
echo "$(ts) drive_acfam start pid $$"
# (1) all 11 checkpoints evaluated-form ready
until $PY -I -B $B/mk_acfam_sha.py > $FAM/mk_sha.out 2>&1; do
  [ $(( $(date +%s) - T0 )) -gt $LIMIT ] && stop "gave-up-waiting-ckpts $(cat $FAM/mk_sha.out)"; sleep 120
done
echo "$(ts) $(cat $FAM/mk_sha.out) ACFAM_SHA.json written"
# (2) box 2 free 15 consecutive minutes
waitfree() {
  local free=0
  while [ "$free" -lt "$1" ]; do
    [ $(( $(date +%s) - T0 )) -gt $LIMIT ] && stop "gave-up-waiting-box2"
    if [ -f "$M" ]; then free=0; else free=$((free + 1)); fi
    sleep 60
  done
}
# (3) ship under our own noclobber lock
ship() {
  ( set -C; echo "v8proof fork cards ADD156/ADD174 family reads: SHIPPING checkpoints since $(ts). Do NOT launch box 2 jobs while this file exists." > $M ) 2>/dev/null || return 1
  local rc=0
  free=$($SSH "powershell -NoProfile -Command \"[math]::Floor((Get-PSDrive D).Free/1GB)\"" 2>/dev/null | tr -d '\r' | tail -n1)
  [[ "$free" =~ ^[0-9]+$ ]] && [ "$free" -ge 6 ] || { echo "$(ts) box2 D: free '$free' GB < 6"; rm -f $M; stop "box2-disk"; }
  for r in $RUNS; do
    k=$(key $r); src=$(cki $r)
    $SSH "powershell -NoProfile -Command \"New-Item -ItemType Directory -Force D:/tanitad/rhacc10k/inputs/$k | Out-Null\"" > /dev/null 2>&1 || rc=1
    printf 'put "%s" /D:/tanitad/rhacc10k/inputs/%s/ckpt_last.pt\n' "$src" "$k" > $SB
    sftp -b $SB -o BatchMode=yes tanitad-box2 > /dev/null 2>&1 || rc=1
    want=$(sha256sum "$src" | cut -d' ' -f1)
    got=$($SSH "powershell -NoProfile -Command \"(Get-FileHash -Algorithm SHA256 D:/tanitad/rhacc10k/inputs/$k/ckpt_last.pt).Hash.ToLower()\"" 2>/dev/null | tr -d '\r' | tail -n1)
    [ "$got" = "$want" ] && echo "$(ts) shipped $k sha ok" || { echo "$(ts) SHIP-SHA-MISMATCH $k"; rc=1; }
  done
  printf 'put "F:/TanitAD-scratch/v8proof/anticopy/b2fam/box2_acfam_queue.py" /D:/tanitad/rhacc10k/kit/box2_acfam_queue.py\nput "F:/TanitAD-scratch/v8proof/anticopy/b2fam/ACFAM_SHA.json" /D:/tanitad/rhacc10k/kit/ACFAM_SHA.json\nput "F:/TanitAD-scratch/v8proof/anticopy/b2fam/acfam_q.cmd" /D:/tanitad/jobs/acfam_q.cmd\n' > $SB
  sftp -b $SB -o BatchMode=yes tanitad-box2 > /dev/null 2>&1 || rc=1
  for f in kit/box2_acfam_queue.py kit/ACFAM_SHA.json jobs/acfam_q.cmd; do
    l=$(sha256sum $B/$(basename $f) | cut -d' ' -f1); g=$($SSH "powershell -NoProfile -Command \"(Get-FileHash -Algorithm SHA256 D:/tanitad/$( [ $f = jobs/acfam_q.cmd ] && echo jobs/acfam_q.cmd || echo rhacc10k/$f)).Hash.ToLower()\"" 2>/dev/null | tr -d '\r' | tail -n1)
    [ "$g" = "$l" ] || { echo "$(ts) SHIP-SHA-MISMATCH $f"; rc=1; }
  done
  rm -f $M; return $rc
}
while :; do
  waitfree 15
  if ship; then break; else rc=$?; [ -f $M ] && grep -q "SHIPPING" $M && rm -f $M; echo "$(ts) ship failed or lock held (rc $rc), retry"; [ $(( $(date +%s) - T0 )) -gt $LIMIT ] && stop ship-failed; sleep 300; fi
done
# (4) the queue (chain_rhacc.sh takes the lock with noclobber; busy-held -> wait again)
while :; do
  waitfree 2
  bash $CH/chain_rhacc.sh acfam_q rhacc10k > $B/chain_acfam_q.out 2>&1
  last=$(tail -n 1 $B/chain_acfam_q.out); echo "$(ts) acfam_q: $last"
  case "$last" in *busy-held*) sleep 120 ;; *queue-end*) break ;; *) stop "acfam_q $last" ;; esac
done
s=$($SSH "powershell -NoProfile -Command \"if (Test-Path D:/tanitad/rhacc10k/STOP.txt) { 'STOP ' + (Get-Content D:/tanitad/rhacc10k/STOP.txt) } else { 'NOSTOP' }\"" 2>/dev/null | tr -d '\r' | tail -n1)
[ "$s" = "NOSTOP" ] || stop "queue $s"
# (5) pull + verify + delete box-2 copies (own temp, re-creatable from the banked checkpoints)
b2hash() { $SSH "powershell -NoProfile -Command \"\$r='$1'; Get-ChildItem -LiteralPath \$r -Recurse -File | ForEach-Object { (Get-FileHash -Algorithm SHA256 -LiteralPath \$_.FullName).Hash.ToLower() + ' ' + \$_.FullName.Substring(\$r.Length + 1).Replace('\\','/') }\"" 2>/dev/null | tr -d '\r'; }
for r in $RUNS; do
  a=$(akey $r); dst=$FAM/pull; [ -e "$dst/$a" ] && stop "exists $dst/$a"
  df=$(df -k /c | awk 'NR==2{print int($4/1048576)}'); [ "$df" -ge 8 ] || stop "C: free ${df} GB"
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
