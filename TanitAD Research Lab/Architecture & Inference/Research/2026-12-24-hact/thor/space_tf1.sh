#!/bin/bash
# After the second seed Tf1 is read (ZZOWN_DONE and all its files are there): take away the 13 GB of picture numbers that only its reading needed. They can be made again (hact2_data.py feats --eyes runs2/Tf1/final.pt).
H=/home/nvidia/hact; L=$H/sim/DELETIONS.log; say() { echo "$(date -u +%FT%TZ) $*"; }; say ZZSPACE_START
until grep -qs "ZZOWN_DONE\|ZZOWN_FAIL\|ZZHACT2_FAIL" <(tail -n 6 $H/chain_own.out) && ! pgrep -f "^bash ([^ ]*/)?chain_own3.sh" > /dev/null; do sleep 20; done
for f in infer/Tf1_d.npz infer/Tf1_r1s0.npz infer/Tf1_d_swap.npz wm_Tf1.json; do [ -s $H/work2/$f ] || { say "ZZSPACE_FAIL $f is not there, nothing taken away"; exit 1; }; done
for f in /home/nvidia/hact/work2/p1_Tf1/cells.npy /home/nvidia/hact/work2/p_r1_Tf1/cells.npy; do [ -f "$f" ] || continue; s=$(stat -c %s "$f"); rm -- "$f" && echo "$(date -u +%FT%TZ) $f $s bytes, picture numbers of Tf1, its reading is done, can be made again" >> $L; done
say "ZZSPACE_DONE free $(df --output=avail -BG /home | tail -n 1 | tr -dc 0-9) GB"
