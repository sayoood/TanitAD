#!/usr/bin/env bash
# run_add161.sh -- card ADD161 (+ AM1) end to end on the dev box CPU: TRAIN-200 extraction, A1 on both splits, the permutation reference on both
# splits, the card. Three jobs at a time. Markers: ZZ161-DONE / ZZ161-FAIL <step>. Script, not model turns.
set -u
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
P=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
T=F:/TanitAD-scratch/v8proof/wua/train
LG=/c/Users/Admin/wua_work/train/logs
mkdir -p $LG
cd /c/Users/Admin
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
echo "$(ts) start"
$P -I $T/wua_train_extract.py run > $LG/extract.log 2>&1 || { echo "ZZ161-FAIL extract $(ts)"; exit 1; }
echo "$(ts) extract done: $(tail -n 1 $LG/extract.log)"
fail=0
for s in 0 1 2; do
  $P -I $T/wua_train_a1.py a1 --split train --seed $s > $LG/a1_train_s$s.log 2>&1 || echo "a1 train s$s rc $?" >> $LG/fail.txt &
done; wait
for s in 0 1 2; do
  $P -I $T/wua_train_a1.py a1 --split evalv9 --seed $s > $LG/a1_evalv9_s$s.log 2>&1 || echo "a1 evalv9 s$s rc $?" >> $LG/fail.txt &
done; wait
[ -f $LG/fail.txt ] && { echo "ZZ161-FAIL a1 $(cat $LG/fail.txt | tr '\n' ';') $(ts)"; exit 1; }
echo "$(ts) a1 done"
for sp in train evalv9; do
  for s in 0 1 2; do
    ( $P -I $T/wua_train_a1.py perm --split $sp --seed $s --target lead_gap > $LG/perm_${sp}_s${s}_lead_gap.log 2>&1 \
      && $P -I $T/wua_train_a1.py perm --split $sp --seed $s --target lead_present > $LG/perm_${sp}_s${s}_lead_present.log 2>&1 ) \
      || echo "perm $sp s$s rc $?" >> $LG/fail.txt &
  done; wait
  echo "$(ts) perm $sp done"
done
[ -f $LG/fail.txt ] && { echo "ZZ161-FAIL perm $(cat $LG/fail.txt | tr '\n' ';') $(ts)"; exit 1; }
$P -I $T/wua_train_a1.py card > $LG/card.log 2>&1 || { echo "ZZ161-FAIL card $(ts)"; exit 1; }
echo "ZZ161-DONE $(ts)"
