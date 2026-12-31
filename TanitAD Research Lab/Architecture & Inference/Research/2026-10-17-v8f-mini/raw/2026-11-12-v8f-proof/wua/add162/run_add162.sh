#!/usr/bin/env bash
# run_add162.sh -- card ADD162 end to end on the dev-box CPU: arm U60 (A1 + lead_gap permutation), then arm TRAIN-B (select, inputs, kT1, extraction,
# labels, A1, permutation on lead_gap and lead_present), then the card. Every heavy step waits for >= 5.5 GiB free commit (FreeVirtualMemory) and is
# never started below it; at most three jobs at once, 60 s between launches. Markers: ZZ162-DONE / ZZ162-STOP <step>. Script, not model turns.
set -u
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
P=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
D=F:/TanitAD-scratch/v8proof/wua/add162
LG=/c/Users/Admin/wua_work/add162/logs
mkdir -p $LG
cd /c/Users/Admin
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
gate() {
  while :; do
    f=$(powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1024)" | tr -d '\r ')
    if [ -n "$f" ] && [ "$f" -ge 5632 ] 2>/dev/null; then echo "$(ts) gate open ${f} MiB: $1"; return 0; fi
    echo "$(ts) gate pause ${f} MiB: $1"; sleep 60
  done
}
stop() { echo "ZZ162-STOP $1 $(ts)"; exit 1; }
echo "$(ts) start"
# ---- arm U60
$P -I $D/u60_labels.py > $LG/u60_labels.log 2>&1 || stop u60_labels
for s in 0 1 2; do
  gate "a1 u60 s$s"
  ( $P -I $D/a1_add162.py a1 --arm u60 --seed $s > $LG/a1_u60_s$s.log 2>&1 || echo "a1 u60 s$s" >> $LG/stop.txt ) &
  sleep 60
done; wait
[ -f $LG/stop.txt ] && stop "a1_u60 $(tr '\n' ';' < $LG/stop.txt)"
echo "$(ts) a1 u60 done"
for s in 0 1 2; do
  gate "perm u60 s$s"
  ( $P -I $D/a1_add162.py perm --arm u60 --seed $s --target lead_gap > $LG/perm_u60_s${s}_lead_gap.log 2>&1 || echo "perm u60 s$s" >> $LG/stop.txt ) &
  sleep 60
done; wait
[ -f $LG/stop.txt ] && stop "perm_u60 $(tr '\n' ';' < $LG/stop.txt)"
echo "$(ts) perm u60 done"
# ---- arm TRAIN-B
$P -I $D/trainb.py select > $LG/trainb_select.log 2>&1 || stop trainb_select
$P -I $D/trainb.py inputs > $LG/trainb_inputs.log 2>&1 || stop trainb_inputs
gate "trainb kt1"
$P -I $D/trainb.py kt1 > $LG/trainb_kt1.log 2>&1 || stop trainb_kt1
gate "trainb extract"
$P -I $D/trainb.py extract > $LG/trainb_extract.log 2>&1 || stop trainb_extract
echo "$(ts) trainb extract done: $(tail -n 1 $LG/trainb_extract.log)"
$P -I $D/trainb.py labels > $LG/trainb_labels.log 2>&1
for s in 0 1 2; do
  gate "a1 trainb s$s"
  ( $P -I $D/a1_add162.py a1 --arm trainb --seed $s > $LG/a1_trainb_s$s.log 2>&1 || echo "a1 trainb s$s" >> $LG/stop.txt ) &
  sleep 60
done; wait
[ -f $LG/stop.txt ] && stop "a1_trainb $(tr '\n' ';' < $LG/stop.txt)"
echo "$(ts) a1 trainb done"
for s in 0 1 2; do
  gate "perm trainb s$s"
  ( $P -I $D/a1_add162.py perm --arm trainb --seed $s --target lead_gap > $LG/perm_trainb_s${s}_lead_gap.log 2>&1 \
    && $P -I $D/a1_add162.py perm --arm trainb --seed $s --target lead_present > $LG/perm_trainb_s${s}_lead_present.log 2>&1 ) \
    || echo "perm trainb s$s" >> $LG/stop.txt &
  sleep 60
done; wait
[ -f $LG/stop.txt ] && stop "perm_trainb $(tr '\n' ';' < $LG/stop.txt)"
echo "$(ts) perm trainb done"
$P -I $D/a1_add162.py card > $LG/card.log 2>&1 || stop card
echo "ZZ162-DONE $(ts)"
