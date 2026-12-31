#!/usr/bin/env bash
# drive_headconst.sh -- card ADD154 with amendment 1, the whole box-2 sequence by script (no model turns):
#  1. wait until C:/Users/Admin/box2_ship/BOX2_BUSY.txt is absent 15 consecutive minutes (2 minutes between this card's own jobs; a busy-held refusal restarts 15);
#  2. job headconst_heldout (mk_heldout_const.py) -> pull HELDOUT.json, controls must pass;
#  3. dev box: mk_am1_tables.py, mk_headconst.py with the three pins, the card's tests, ship the tables and the queue, box-2 dry = 18 runs, 0 checkpoints missing;
#  4. chunks headconst_q6 / q12 / q18 (one model seed each): pull the chunk's six run folders, verify every file by sha256 against box 2, then delete the box-2 copies
#     by literal path (re-creatable: the rig is deterministic, row 218 t2/t3), logging path and bytes.
# Markers: ZZDRIVE-STOP <why>, ZZDRIVE-DONE. Gives up waiting after 14 h.
set -u
CH=/f/TanitAD-scratch/v8proof/rhacc10k/chain
HK=/f/TanitAD-scratch/v8proof/rulefc/hk
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 tanitad-box2"
M=/c/Users/Admin/box2_ship/BOX2_BUSY.txt
SB=/c/Users/Admin/AppData/Local/Temp/claude/4ac3a056b343bb35/45c4355c-2638-43ea-b0d4-0de804f005e0/scratchpad/sb_drive.txt
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
stop() { echo "ZZDRIVE-STOP $1 $(ts)"; exit 2; }
T0=$(date +%s)
waitfree() {  # $1 minutes of continuous absence
  local free=0
  while [ "$free" -lt "$1" ]; do
    [ $(( $(date +%s) - T0 )) -gt 50400 ] && stop "gave-up-waiting"
    if [ -f "$M" ]; then free=0; else free=$((free + 1)); fi
    sleep 60
  done
}
runjob() {  # $1 job name, $2 first wait minutes
  local w=$2
  while :; do
    waitfree "$w"
    echo "$(ts) launch $1"
    bash "$CH/chain_rhacc.sh" "$1" rhacc10k > "$CH/chain_$1.out" 2>&1
    local last; last=$(tail -n 1 "$CH/chain_$1.out")
    echo "$(ts) $1: $last"
    case "$last" in *busy-held*) w=15 ;; *queue-end*) return 0 ;; *) stop "$1 $last" ;; esac
  done
}
b2hash() {  # $1 box-2 dir -> "<sha> <relative path>" lines
  $SSH "powershell -NoProfile -Command \"\$r='$1'; Get-ChildItem -LiteralPath \$r -Recurse -File | ForEach-Object { (Get-FileHash -Algorithm SHA256 -LiteralPath \$_.FullName).Hash.ToLower() + ' ' + \$_.FullName.Substring(\$r.Length + 1).Replace('\\','/') }\"" 2>/dev/null | tr -d '\r'
}

# ---- 1-2 held-out constant
runjob headconst_heldout 15
mkdir -p "$HK/heldout"
printf 'get /D:/tanitad/rhacc10k/inputs/headconst/HELDOUT.json %s/heldout/HELDOUT.json\nget /D:/tanitad/logs/headconst_heldout.log %s/heldout/headconst_heldout.log\n' "$HK" "$HK" > "$SB"
sftp -b "$SB" -o BatchMode=yes tanitad-box2 > /dev/null 2>&1 || stop "pull-heldout"
"$PY" -I -B -c "import json,sys; d=json.load(open(sys.argv[1])); print('HELDOUT', d.get('controls_all_pass'), d.get('constants')); sys.exit(0 if d.get('controls_all_pass') is True else 2)" "$HK/heldout/HELDOUT.json" || stop "heldout-controls"

# ---- 3 tables, queue, tests, ship
line=$("$PY" -I -B "$HK/mk_am1_tables.py" --head "$HK/../hc/table/HEAD_TABLE.npz" --heldout "$HK/heldout/HELDOUT.json" --out "$HK/table") || stop "tables"
echo "$(ts) $line"
set -- $line
( cd "$HK" && "$PY" -I -B mk_headconst.py --shas "$2,$3,$4" ) || stop "queue-gen"
( cd "$HK" && CUDA_VISIBLE_DEVICES=-1 "$PY" -I -B -m pytest -q -p no:cacheprovider --basetemp "C:/Users/Admin/AppData/Local/Temp/claude/4ac3a056b343bb35/45c4355c-2638-43ea-b0d4-0de804f005e0/scratchpad/bt_drive" test_headconst.py test_mk_const_table.py test_mk_heldout_const.py > "$HK/dev_pytest_am1.out" 2>&1 ); rc=$?
rm -rf -- "C:/Users/Admin/AppData/Local/Temp/claude/4ac3a056b343bb35/45c4355c-2638-43ea-b0d4-0de804f005e0/scratchpad/bt_drive"
[ "$rc" = 0 ] || stop "tests"
printf 'put %s/table/KHO_TABLE.npz /D:/tanitad/rhacc10k/inputs/headconst/KHO_TABLE.npz\nput %s/table/KM1_TABLE.npz /D:/tanitad/rhacc10k/inputs/headconst/KM1_TABLE.npz\nput %s/table/HB_TABLE.npz /D:/tanitad/rhacc10k/inputs/headconst/HB_TABLE.npz\nput %s/box2_headconst_queue.py /D:/tanitad/rhacc10k/kit/box2_headconst_queue.py\n' "$HK" "$HK" "$HK" "$HK" > "$SB"
sftp -b "$SB" -o BatchMode=yes tanitad-box2 > /dev/null 2>&1 || stop "ship"
d=$($SSH "cmd /c \"D:\\tanitad\\venv\\Scripts\\python.exe D:\\tanitad\\rhacc10k\\kit\\box2_headconst_queue.py --dry\"" 2>/dev/null | tr -d '\r' | grep DRY | tr '\n' ' ')
echo "$(ts) box-2 dry: $d"
[[ "$d" == *"18 runs"*"missing: 0"* ]] || stop "dry"
for f in KHO KM1 HB; do
  r=$(b2hash D:\\tanitad\\rhacc10k\\inputs\\headconst | grep " ${f}_TABLE.npz" | cut -d' ' -f1); l=$(sha256sum "$HK/table/${f}_TABLE.npz" | cut -d' ' -f1)
  [ "$r" = "$l" ] || stop "table-sha-$f"
done

# ---- 4 chunks
mkdir -p "$HK/pull" "$HK/pullp30"
for N in 6 12 18; do
  runjob "headconst_q$N" 2
  s=$($SSH "powershell -NoProfile -Command \"if (Test-Path D:/tanitad/rhacc10k/STOP.txt) { 'STOP ' + (Get-Content D:/tanitad/rhacc10k/STOP.txt) } else { 'NOSTOP' }\"" 2>/dev/null | tr -d '\r')
  [ "$s" = "NOSTOP" ] || stop "queue $s"
  m=$((N / 6 - 1))
  for arm in H_RQ50KKH H_RQ50KKH_P30 H_RQ50KM1 H_RQ50KM1_P30 H_RQ50KHB H_RQ50KHB_P30; do
    k="${arm}_s$m"; dst="$HK/pull"; [[ "$arm" == *_P30 ]] && dst="$HK/pullp30"
    printf 'get -r /D:/tanitad/rhacc10k/runs/%s %s/%s\n' "$k" "$dst" "$k" > "$SB"
    sftp -b "$SB" -o BatchMode=yes tanitad-box2 > /dev/null 2>&1 || stop "pull $k"
    b2hash "D:\\tanitad\\rhacc10k\\runs\\$k" > "$dst/$k.box2sha.txt"
    v=$("$PY" -I -B "$HK/verify_pull.py" "$dst/$k.box2sha.txt" "$dst/$k"); echo "$(ts) $k $v"
    [[ "$v" == VERIFY-OK* ]] || stop "verify $k"
    o=$($SSH "powershell -NoProfile -Command \"\$p='D:\\tanitad\\rhacc10k\\runs\\$k'; \$s=(Get-ChildItem -LiteralPath \$p -Recurse -File | Measure-Object -Sum Length).Sum; Remove-Item -LiteralPath \$p -Recurse -Force; \$p + ' ' + \$s + ' bytes removed=' + (-not (Test-Path -LiteralPath \$p))\"" 2>/dev/null | tr -d '\r')
    echo "$(ts) DELETED-ON-BOX2 $o"
  done
done
echo "ZZDRIVE-DONE $(ts)"
