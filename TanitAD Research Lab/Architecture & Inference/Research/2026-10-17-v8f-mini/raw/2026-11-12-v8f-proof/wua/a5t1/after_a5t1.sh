#!/usr/bin/env bash
# after_a5t1.sh -- card ADD160 part A, after the box-2 chain: waits for ZZRHACC-END in the chain's output, pulls the 9 run folders,
# verifies every file by sha256 against a box-2 list, deletes each box-2 run folder only after its pull verified, then runs the read.
# Markers: ZZA5T1-DONE / ZZA5T1-FAIL <why>. Script polling, not model turns.
set -u
V=/f/TanitAD-scratch/v8proof/wua/a5t1
CH=$V/chain_a5t1_q.out
PULL=$V/pull
LOGD=$V/deleted_box2.txt
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 tanitad-box2"
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
until grep -q ZZRHACC-END "$CH" 2>/dev/null; do sleep 60; done
st=$(grep ZZRHACC-END "$CH" | awk '{print $2}')
echo "$(ts) chain ended: $st"
[ "$st" = "queue-end" ] || { echo "ZZA5T1-FAIL chain-$st"; exit 1; }
q=$($SSH "powershell -NoProfile -Command \"Get-Content D:/tanitad/logs/a5t1_q.log -Tail 3\"" 2>/dev/null | tr -d '\r')
echo "$q"
echo "$q" | grep -q QUEUE-COMPLETE || { echo "ZZA5T1-FAIL queue-not-complete"; exit 1; }
mkdir -p "$PULL"
for k in 0 1 2; do for arm in A5T_M0 A5T_ML A5T_MC; do
  key=${arm}_s$k
  [ -f "$PULL/$key/VERIFY_OK" ] && { echo "skip $key (verified)"; continue; }
  rm -rf "/f/TanitAD-scratch/v8proof/wua/a5t1/pull/$key"
  scp -q -r -o BatchMode=yes "tanitad-box2:D:/tanitad/a5t1/runs/$key" "$PULL/" 2>/dev/null || { echo "ZZA5T1-FAIL scp $key"; exit 1; }
  $SSH "powershell -NoProfile -Command \"\$b = (Resolve-Path D:/tanitad/a5t1/runs/$key).Path; Get-ChildItem -Recurse -File D:/tanitad/a5t1/runs/$key | ForEach-Object { (Get-FileHash \$_.FullName).Hash.ToLower() + ' ' + \$_.FullName.Substring(\$b.Length + 1).Replace('\\', '/') }\"" 2>/dev/null | tr -d '\r' | sort -k2 > "$PULL/$key.box2sha"
  (cd "$PULL/$key" && find . -type f ! -name VERIFY_OK -printf '%P\n' | sort | while read -r f; do echo "$(sha256sum "$f" | cut -d' ' -f1) $f"; done) | sort -k2 > "$PULL/$key.localsha"
  n=$(wc -l < "$PULL/$key.box2sha")
  if [ "$n" -gt 0 ] && cmp -s "$PULL/$key.box2sha" "$PULL/$key.localsha"; then
    touch "$PULL/$key/VERIFY_OK"
    sz=$($SSH "powershell -NoProfile -Command \"(Get-ChildItem -Recurse -File D:/tanitad/a5t1/runs/$key | Measure-Object -Sum Length).Sum\"" 2>/dev/null | tr -d '\r')
    $SSH "powershell -NoProfile -Command \"Remove-Item -Recurse -Force -LiteralPath D:/tanitad/a5t1/runs/$key; Test-Path D:/tanitad/a5t1/runs/$key\"" 2>/dev/null | tr -d '\r' | grep -q False \
      && echo "$(ts) deleted on box 2 D:/tanitad/a5t1/runs/$key ($sz bytes; $n files sha256-equal to the dev-box pull)" | tee -a "$LOGD"
  else
    echo "ZZA5T1-FAIL verify $key ($n files listed)"; exit 1
  fi
done; done
cd /c/Users/Admin
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 $PY -I $V/a5t1_read.py --pull F:/TanitAD-scratch/v8proof/wua/a5t1/pull --read-dir F:/TanitAD-scratch/v8proof/wua/a5t1/read --out F:/TanitAD-scratch/v8proof/wua/a5t1/RESULT_A5T1.json > $V/read.log 2>&1 \
  && echo "ZZA5T1-DONE $(ts)" || echo "ZZA5T1-FAIL read rc (see read.log) $(ts)"
