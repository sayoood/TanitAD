W=F:/TanitAD-scratch/bevtrial/wps; K=F:/TanitAD-scratch/bevtrial
export TANITAD_REPO=$W/tree R8_LAUNCH_TREE=$W/tree R8_EVAL_KIT=C:/Users/Admin/l6smoke/kit R8_BATTERY_CODE=$W/batt_loc CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$W/tree/stack;$W/tree/taniteval"
C:/Users/Admin/venvs/tanitad/Scripts/python.exe $K/r10_reach_thor.py --arm r10wps --pkg-code C:/Users/Admin/l7ns2_work/gpu/pkg/code --ckpt $W/in/ckpt_ema_21837.pt --config $W/in/config.json --expect-tree $W/tree --out $W/r10_reach.json > $W/reach.out 2>&1
echo "rc $?"; grep -E "ZZR10REACH" $W/reach.out | cut -c1-300
