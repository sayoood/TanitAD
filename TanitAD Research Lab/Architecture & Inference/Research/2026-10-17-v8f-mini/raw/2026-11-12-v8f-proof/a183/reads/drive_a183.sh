#!/usr/bin/env bash
# drive_a183.sh -- ADD183 four-family T1-kin rollouts on box 2 (4 runs, one queue job; labels AC_<RUN> and ACX_<RUN>), queued BEHIND C:/Users/Admin/box2_ship/BOX2_BUSY.txt. Script polling only.
# Steps: (1) wait until mk_a183_sha.py succeeds (the four evaluated (cfg-stripped export of each pulled run) checkpoints exist and hash to A183_SHA.json); content-check a183_q.cmd locally (check_cmd.py: no control byte, CRLF, literal backslash path); (2) wait until BOX2_BUSY.txt is absent 15 consecutive minutes;
# (3) take it with noclobber, ship ckpts + queue + job file, verify sha256 on box 2 AND the content of what arrived (job file fetched back and re-checked, queue --dry run on box 2 must list 4 runs with 0 checkpoints missing), release it; (4) chain_rhacc.sh a183_q (takes the lock itself, telemetry + temperature guard);
# Markers on stdout: ZZA183-STOP <why> | ZZA183-DONE. Never touches the lock while another card holds it.
set -u
V=/f/TanitAD-scratch/v8proof; B=$V/a183/reads; CH=$V/rhacc10k/chain; HK=$V/rulefc/hk
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
B2H=$(awk '/^Host / && /box2/ {print $2; exit}' ~/.ssh/config)   # the ssh alias of the second computer is read from the local ssh config at run time, never written into a file
[ -n "$B2H" ] || { echo "ZZA183-STOP no-box2-alias-in-ssh-config"; exit 2; }
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 $B2H"
M=/c/Users/Admin/box2_ship/BOX2_BUSY.txt
RD=/c/Users/Admin/v8proof_reads_a183; FAM=$RD/fam; mkdir -p $FAM/pull
SB=$FAM/sb.txt; DEL=$B/DELETIONS_A183.log
RUNS="INTW_s0 CTLrW_s0 INTW_s1 CTLrW_s1"
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
stop() { echo "ZZA183-STOP $1 $(ts)"; exit 2; }
T0=$(date +%s); LIMIT=86400
key() { local r=$1; echo "ACX_${r%_s*}_s${r##*_s}"; }
akey() { local r=$1; echo "AC_${r%_s*}_s${r##*_s}"; }
cki() { echo "C:/Users/Admin/v8proof_reads_a183/exports/$1/ckpt_cfgstripped.pt"; }
echo "$(ts) drive_a183 start pid $$"
# (1) both checkpoints evaluated-form ready
# the sha table is WRITTEN here (mk_a183_sha.py --write; idempotent, refuses to overwrite a differing table) and then asserted to exist and verify: ADD181 stalled 1.5 h on NO-TABLE because nobody ran --write after the pull
until $PY -I -B $B/mk_a183_sha.py --write > $FAM/mk_a183_sha.out 2>&1; do
  [ $(( $(date +%s) - T0 )) -gt $LIMIT ] && stop "gave-up-waiting-ckpts $(cat $FAM/mk_a183_sha.out)"; sleep 120
done
echo "$(ts) $(cat $FAM/mk_a183_sha.out)"
[ -s $B/A183_SHA.json ] || stop "A183_SHA.json absent after --write"
$PY -I -B $B/mk_a183_sha.py > $FAM/mk_a183_sha.out 2>&1 || stop "A183_SHA.json does not verify: $(cat $FAM/mk_a183_sha.out)"
echo "$(ts) A183_SHA.json present and verified: $(cat $FAM/mk_a183_sha.out)"
LIT='D:\tanitad\rhacc10k\kit\box2_a183_queue.py'
c=$($PY -I -B $B/check_cmd.py $B/a183_q.cmd "$LIT"); [ "$c" = OK ] || stop "a183_q.cmd content check failed: $c"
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
  ( set -C; echo "v8proof fork card ADD183 INT/CTLr family reads: SHIPPING checkpoints since $(ts). Do NOT launch box 2 jobs while this file exists." > $M ) 2>/dev/null || return 1
  local rc=0
  free=$($SSH "powershell -NoProfile -Command \"[math]::Floor((Get-PSDrive D).Free/1GB)\"" 2>/dev/null | tr -d '\r' | tail -n1)
  [[ "$free" =~ ^[0-9]+$ ]] && [ "$free" -ge 14 ] || { echo "$(ts) box2 D: free '$free' GB < 14"; rm -f $M; stop "box2-disk"; }
  for r in $RUNS; do
    k=$(key $r); src=$(cki $r)
    $SSH "powershell -NoProfile -Command \"New-Item -ItemType Directory -Force D:/tanitad/rhacc10k/inputs/$k | Out-Null\"" > /dev/null 2>&1 || rc=1
    printf 'put "%s" /D:/tanitad/rhacc10k/inputs/%s/ckpt_last.pt\n' "$src" "$k" > $SB
    sftp -b $SB -o BatchMode=yes $B2H > /dev/null 2>&1 || rc=1
    want=$(sha256sum "$src" | cut -d' ' -f1)
    got=$($SSH "powershell -NoProfile -Command \"(Get-FileHash -Algorithm SHA256 D:/tanitad/rhacc10k/inputs/$k/ckpt_last.pt).Hash.ToLower()\"" 2>/dev/null | tr -d '\r' | tail -n1)
    [ "$got" = "$want" ] && echo "$(ts) shipped $k sha ok" || { echo "$(ts) SHIP-SHA-MISMATCH $k"; rc=1; }
  done
  # files: local path | remote path under D:/tanitad (the encode script and its core sit in the kit folder so the temperature rule's 'rhacc10k' match covers the encode too)
  FILES="$B/box2_a183_queue.py|rhacc10k/kit/box2_a183_queue.py $B/A183_SHA.json|rhacc10k/kit/A183_SHA.json $B/add176_eval_reencode.py|rhacc10k/kit/add176_eval_reencode.py $V/add176/add176_core.py|rhacc10k/kit/add176_core.py $B/a183_q.cmd|jobs/a183_q.cmd"
  : > $SB
  for fr in $FILES; do printf 'put "%s" /D:/tanitad/%s\n' "${fr%%|*}" "${fr##*|}" >> $SB; done
  sftp -b $SB -o BatchMode=yes $B2H > /dev/null 2>&1 || rc=1
  for fr in $FILES; do
    l=$(sha256sum "${fr%%|*}" | cut -d' ' -f1); g=$($SSH "powershell -NoProfile -Command \"(Get-FileHash -Algorithm SHA256 D:/tanitad/${fr##*|}).Hash.ToLower()\"" 2>/dev/null | tr -d '\r' | tail -n1)
    [ "$g" = "$l" ] && echo "$(ts) shipped ${fr##*|} sha ok" || { echo "$(ts) SHIP-SHA-MISMATCH ${fr##*|}"; rc=1; }
  done
  # content of what arrived: the job file fetched back from box 2 must pass the same byte check as the local one (a control byte or a lost backslash is invisible to sha equality)
  printf 'get /D:/tanitad/jobs/a183_q.cmd %s/a183_q.cmd.back\n' "$FAM" > $SB
  sftp -b $SB -o BatchMode=yes $B2H > /dev/null 2>&1 || rc=1
  c=$($PY -I -B $B/check_cmd.py $FAM/a183_q.cmd.back "$LIT"); [ "$c" = OK ] || { echo "$(ts) SHIP-CONTENT-BAD a183_q.cmd on box 2: $c"; rc=1; }
  rm -f $FAM/a183_q.cmd.back; echo "$(ts) removed own temp $FAM/a183_q.cmd.back" >> $DEL
  # the queue run as --dry on box 2 (lists, executes nothing): 4 runs, 0 checkpoints missing
  dr=$($SSH 'D:\tanitad\venv\Scripts\python.exe D:\tanitad\rhacc10k\kit\box2_a183_queue.py --dry' 2>/dev/null | tr -d '\r' | grep '^DRY:' | tail -n1)
  case "$dr" in *"4 runs listed"*"checkpoints missing: 0"*) echo "$(ts) box2 dry ok: $dr" ;; *) echo "$(ts) SHIP-CONTENT-BAD box2 queue dry: '$dr'"; rc=1 ;; esac
  rm -f $M; return $rc
}
while :; do
  waitfree 15
  if ship; then break; else rc=$?; [ -f $M ] && grep -q "SHIPPING" $M && rm -f $M; echo "$(ts) ship failed or lock held (rc $rc), retry"; [ $(( $(date +%s) - T0 )) -gt $LIMIT ] && stop ship-failed; sleep 300; fi
done
# (4) the queue (chain_rhacc.sh takes the lock with noclobber; busy-held -> wait again)
while :; do
  waitfree 2
  bash $CH/chain_rhacc.sh a183_q rhacc10k > $B/chain_a183_q.out 2>&1
  last=$(tail -n 1 $B/chain_a183_q.out); echo "$(ts) a183_q: $last"
  case "$last" in *busy-held*) sleep 120 ;; *queue-end*) break ;; *) stop "a183_q $last" ;; esac
done
s=$($SSH "powershell -NoProfile -Command \"if (Test-Path D:/tanitad/rhacc10k/STOP.txt) { 'STOP ' + (Get-Content D:/tanitad/rhacc10k/STOP.txt) } else { 'NOSTOP' }\"" 2>/dev/null | tr -d '\r' | tail -n1)
[ "$s" = "NOSTOP" ] || stop "queue $s"
# (5) pull + verify + delete box-2 copies (own temp, re-creatable from the banked checkpoints)
b2hash() { $SSH "powershell -NoProfile -Command \"\$r='$1'; Get-ChildItem -LiteralPath \$r -Recurse -File | ForEach-Object { (Get-FileHash -Algorithm SHA256 -LiteralPath \$_.FullName).Hash.ToLower() + ' ' + \$_.FullName.Substring(\$r.Length + 1).Replace('\\','/') }\"" 2>/dev/null | tr -d '\r'; }
for r in $RUNS; do
  a=$(akey $r); dst=$FAM/pull; [ -e "$dst/$a" ] && stop "exists $dst/$a"
  df=$(df -k /c | awk 'NR==2{print int($4/1048576)}'); [ "$df" -ge 1 ] || stop "C: free ${df} GB"
  printf 'get -r /D:/tanitad/rhacc10k/runs/%s %s/%s\n' "$a" "$dst" "$a" > $SB
  sftp -b $SB -o BatchMode=yes $B2H > /dev/null 2>&1 || stop "pull $a"
  b2hash "D:\\tanitad\\rhacc10k\\runs\\$a" > "$dst/$a.box2sha.txt"
  v=$($PY -I -B $HK/verify_pull.py "$dst/$a.box2sha.txt" "$dst/$a"); echo "$(ts) $a $v"
  [[ "$v" == VERIFY-OK* ]] || stop "verify $a"
  o=$($SSH "powershell -NoProfile -Command \"\$p='D:\\tanitad\\rhacc10k\\runs\\$a'; \$s=(Get-ChildItem -LiteralPath \$p -Recurse -File | Measure-Object -Sum Length).Sum; Remove-Item -LiteralPath \$p -Recurse -Force; \$p + ' ' + \$s + ' bytes removed=' + (-not (Test-Path -LiteralPath \$p))\"" 2>/dev/null | tr -d '\r' | tail -n1)
  echo "$(ts) DELETED-ON-BOX2 $o"; echo "$(ts) $o (pulled + sha-verified to $dst/$a)" >> $DEL
done
# the two eval-cache identity files (arm, lora sha256, per-clip md5, pool4x10 stats, c5) are the evidence the reads gate on; the caches (2.9 GB each) stay on box 2 until row 256 lands (re-encode = ~20 min GPU each)
for e in E0 E1_s0; do
  printf 'get /D:/tanitad/add176/cache_%s/ADD176_EVAL_CACHE.json %s/pull/cache_%s.ADD176_EVAL_CACHE.json\n' "$e" "$FAM" "$e" > $SB
  sftp -b $SB -o BatchMode=yes $B2H > /dev/null 2>&1 || stop "pull identity file $e"
  want=$($SSH "powershell -NoProfile -Command \"(Get-FileHash -Algorithm SHA256 D:/tanitad/add176/cache_$e/ADD176_EVAL_CACHE.json).Hash.ToLower()\"" 2>/dev/null | tr -d '\r' | tail -n1)
  [ "$(sha256sum $FAM/pull/cache_$e.ADD176_EVAL_CACHE.json | cut -d' ' -f1)" = "$want" ] || stop "identity file $e sha differs"
  echo "$(ts) pulled identity file cache_$e sha ok"
done
for r in $RUNS; do
  k=$(key $r)
  o=$($SSH "powershell -NoProfile -Command \"\$p='D:\\tanitad\\rhacc10k\\inputs\\$k'; \$s=(Get-ChildItem -LiteralPath \$p -Recurse -File | Measure-Object -Sum Length).Sum; Remove-Item -LiteralPath \$p -Recurse -Force; \$p + ' ' + \$s + ' bytes removed=' + (-not (Test-Path -LiteralPath \$p))\"" 2>/dev/null | tr -d '\r' | tail -n1)
  echo "$(ts) DELETED-ON-BOX2 $o"; echo "$(ts) $o (shipped copy; source = the cfg-stripped export on C: v8proof_reads_a183/exports, re-creatable from the checkpoint banked on HF by pull_a183.sh)" >> $DEL
done
echo "ZZA183-DONE $(ts)"

