#!/usr/bin/env bash
# drive_a187_fam.sh -- ADD187 four-family T1-kin rollouts on box 2 (TWO runs, one queue job; labels AC_<RUN> and ACX_<RUN>), queued BEHIND C:/Users/Admin/box2_ship/BOX2_BUSY.txt. Script polling only.
# The two checkpoints are ALREADY on box 2 (the chain trained them there): this script ships NO checkpoint and deletes none; it ships only the queue, the sha table and the job file (a few KB), and the queue re-hashes the in-place checkpoints.
# Steps: (1) wait until mk_a187_sha.py succeeds (both PULLED checkpoints exist and hash to A187_SHA.json = their RUN_RECORD shas); content-check a187_q.cmd locally (check_cmd.py: no control byte, CRLF, literal backslash path); (2) wait until BOX2_BUSY.txt is absent 15 consecutive minutes
# (the training chain's drive_a187.sh holds it until A187_CHAIN.DONE); (3) take it with noclobber, ship queue + sha table + job file, verify sha256 on box 2 AND the content of what arrived (job file fetched back and re-checked; queue --dry run on box 2 must list 2 runs with 0 checkpoints missing), release it;
# (4) chain_rhacc.sh a187_q (takes the lock itself, telemetry + temperature guard); (5) pull the two dump folders, verify, delete the box-2 dump copies (re-creatable from the checkpoints; logged).
# Fixes of the installed ADD186 copy kept: `cygpath -u` on the kit root, %s arguments in the sftp printf. The box-2 D: floor for this driver is 2 GB (two dump folders are ~50 MB in total). Markers on stdout: ZZA187-STOP <why> | ZZA187-DONE. Never touches the lock while another card holds it.
set -u
V=${A187_KIT:-/f/TanitAD-scratch/v8proof}; V=$(cygpath -u "$V"); B=$V/anticopy/b2fam; CH=$V/rhacc10k/chain; HK=$V/rulefc/hk
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
B2H=$(awk '/^Host / && /box2/ {print $2; exit}' ~/.ssh/config)   # the ssh alias of the second computer is read from the local ssh config at run time, never written into a file
[ -n "$B2H" ] || { echo "ZZA187-STOP no-box2-alias-in-ssh-config"; exit 2; }
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 $B2H"
M=/c/Users/Admin/box2_ship/BOX2_BUSY.txt
RD=/c/Users/Admin/v8proof_reads_a187; FAM=$RD/fam; mkdir -p $FAM/pull
SB=$FAM/sb.txt; DEL=$B/DELETIONS_A187.log
RUNS="C0R0Bc_s0 V2Fc_s0"
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
stop() { echo "ZZA187-STOP $1 $(ts)"; exit 2; }
T0=$(date +%s); LIMIT=86400
key() { local r=$1; echo "ACX_${r%_s*}_s${r##*_s}"; }
akey() { local r=$1; echo "AC_${r%_s*}_s${r##*_s}"; }
echo "$(ts) drive_a187_fam start pid $$"
# (1) both checkpoints pulled and verified
# the sha table is WRITTEN here (mk_a187_sha.py --write; idempotent, refuses to overwrite a differing table) and then asserted to exist and verify: ADD181 stalled 1.5 h on NO-TABLE because nobody ran --write after the pull
until $PY -I -B $B/mk_a187_sha.py --write > $FAM/mk_a187_sha.out 2>&1; do
  [ $(( $(date +%s) - T0 )) -gt $LIMIT ] && stop "gave-up-waiting-ckpts $(cat $FAM/mk_a187_sha.out)"; sleep 120
done
echo "$(ts) $(cat $FAM/mk_a187_sha.out)"
[ -s $B/A187_SHA.json ] || stop "A187_SHA.json absent after --write"
$PY -I -B $B/mk_a187_sha.py > $FAM/mk_a187_sha.out 2>&1 || stop "A187_SHA.json does not verify: $(cat $FAM/mk_a187_sha.out)"
echo "$(ts) A187_SHA.json present and verified: $(cat $FAM/mk_a187_sha.out)"
LIT='D:\tanitad\rhacc10k\kit\box2_a187_queue.py'
c=$($PY -I -B $B/check_cmd.py $B/a187_q.cmd "$LIT"); [ "$c" = OK ] || stop "a187_q.cmd content check failed: $c"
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
  ( set -C; echo "v8proof fork card ADD187 family reads: SHIPPING queue files (no checkpoint) since $(ts). Do NOT launch box 2 jobs while this file exists." > $M ) 2>/dev/null || return 1
  local rc=0
  free=$($SSH "powershell -NoProfile -Command \"[math]::Floor((Get-PSDrive D).Free/1GB)\"" 2>/dev/null | tr -d '\r' | tail -n1)
  [[ "$free" =~ ^[0-9]+$ ]] && [ "$free" -ge 2 ] || { echo "$(ts) box2 D: free $free GB < 2"; rm -f $M; stop "box2-disk"; }
  printf 'put "%s" /D:/tanitad/rhacc10k/kit/box2_a187_queue.py\nput "%s" /D:/tanitad/rhacc10k/kit/A187_SHA.json\nput "%s" /D:/tanitad/jobs/a187_q.cmd\n' "$B/box2_a187_queue.py" "$B/A187_SHA.json" "$B/a187_q.cmd" > $SB
  sftp -b $SB -o BatchMode=yes $B2H > /dev/null 2>&1 || rc=1
  for f in kit/box2_a187_queue.py kit/A187_SHA.json jobs/a187_q.cmd; do
    l=$(sha256sum $B/$(basename $f) | cut -d' ' -f1); g=$($SSH "powershell -NoProfile -Command \"(Get-FileHash -Algorithm SHA256 D:/tanitad/$( [ $f = jobs/a187_q.cmd ] && echo jobs/a187_q.cmd || echo rhacc10k/$f)).Hash.ToLower()\"" 2>/dev/null | tr -d '\r' | tail -n1)
    [ "$g" = "$l" ] || { echo "$(ts) SHIP-SHA-MISMATCH $f"; rc=1; }
  done
  # content of what arrived: the job file fetched back from box 2 must pass the same byte check as the local one (a control byte or a lost backslash is invisible to sha equality)
  printf 'get /D:/tanitad/jobs/a187_q.cmd %s/a187_q.cmd.back\n' "$FAM" > $SB
  sftp -b $SB -o BatchMode=yes $B2H > /dev/null 2>&1 || rc=1
  c=$($PY -I -B $B/check_cmd.py $FAM/a187_q.cmd.back "$LIT"); [ "$c" = OK ] || { echo "$(ts) SHIP-CONTENT-BAD a187_q.cmd on box 2: $c"; rc=1; }
  rm -f $FAM/a187_q.cmd.back; echo "$(ts) removed own temp $FAM/a187_q.cmd.back" >> $DEL
  # the queue run as --dry on box 2 (lists, executes nothing): 2 runs, 0 checkpoints missing (the in-place trainer checkpoints)
  dr=$($SSH 'D:\tanitad\venv\Scripts\python.exe D:\tanitad\rhacc10k\kit\box2_a187_queue.py --dry' 2>/dev/null | tr -d '\r' | grep '^DRY:' | tail -n1)
  case "$dr" in *"2 runs listed"*"checkpoints missing: 0"*) echo "$(ts) box2 dry ok: $dr" ;; *) echo "$(ts) SHIP-CONTENT-BAD box2 queue dry: '$dr'"; rc=1 ;; esac
  rm -f $M; return $rc
}
while :; do
  waitfree 15
  if ship; then break; else rc=$?; [ -f $M ] && grep -q "SHIPPING" $M && rm -f $M; echo "$(ts) ship failed or lock held (rc $rc), retry"; [ $(( $(date +%s) - T0 )) -gt $LIMIT ] && stop ship-failed; sleep 300; fi
done
# (4) the queue (chain_rhacc.sh takes the lock with noclobber; busy-held -> wait again)
while :; do
  waitfree 2
  bash $CH/chain_rhacc.sh a187_q rhacc10k > $B/chain_a187_q.out 2>&1
  last=$(tail -n 1 $B/chain_a187_q.out); echo "$(ts) a187_q: $last"
  case "$last" in *busy-held*) sleep 120 ;; *queue-end*) break ;; *) stop "a187_q $last" ;; esac
done
s=$($SSH "powershell -NoProfile -Command \"if (Test-Path D:/tanitad/rhacc10k/STOP.txt) { 'STOP ' + (Get-Content D:/tanitad/rhacc10k/STOP.txt) } else { 'NOSTOP' }\"" 2>/dev/null | tr -d '\r' | tail -n1)
[ "$s" = "NOSTOP" ] || stop "queue $s"
# (5) pull + verify + delete the box-2 DUMP copies (own temp, re-creatable from the checkpoints, which stay where they are)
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
echo "ZZA187-DONE $(ts)"

