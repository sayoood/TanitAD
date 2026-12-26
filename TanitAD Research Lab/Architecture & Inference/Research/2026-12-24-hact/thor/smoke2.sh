#!/bin/bash
# development smoke (weights thrown away): smoke2.sh STEPS FUTURE [PACKS] [OUT]
H=/home/nvidia/hact; W2=$H/work2; cd $H/tree_dev/stack/scripts; o=${4:-$H/smoke2_$2}; rm -rf "${o:?}"
exec /home/nvidia/venvs/tanitad-train/bin/python hact2_train.py --packs ${3:-$W2/trial/pack.npz} --cells ${CE:-$W2/trial/cells.npy} --out $o --yield-file /nonexistent --future $2 --d 160 --wm-depth 2 --enc-depth 4 --p-cmd 0.05 --p-dir 0.05 --p-hum 0.01 --base-drop 0.5 \
 --w-haz 0.2 --w-occ 0.5 --w-jepa 0.1 --w-goal 0.1 --w-ref 0.05 --w-sig 0.0005 --w-idm 1.0 --tap 14 --seed 0 --passes 10 --batch 32 --k-top 16 --k-rand 32 --lr 0.0003 --wd 0.02 --warmup 300 --clip 1.0 --ema 0.999 --precision bf16 --device cuda --probe-steps $1
