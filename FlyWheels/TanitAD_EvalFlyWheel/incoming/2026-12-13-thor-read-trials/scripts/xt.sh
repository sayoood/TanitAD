# dev-box CPU trial of thor_xtac.sh's chain on 4 real sample clips: finds build defects, NEVER a reading (no PDMS is computed here)
W=F:/TanitAD-scratch/bevtrial; X=$W/xt/o; K=C:/Users/Admin/r10scr_gate/audit/thor_kit2; XK=$K/xtac; T=$W/tree_old; S=C:/Users/Admin/l7ns2_work/sample; P=C:/Users/Admin/l7ns2_work/gpu/pkg/code; PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
INC=$T/FlyWheels/TanitAD_EvalFlyWheel/incoming; INP=$S/inputs/navtrain_sample_inputs.json.gz; SAMPLE=C:/Users/Admin/l6inputs/sample_tok.json; CK=$W/xt/in/runs/nt-a1-s0/ckpt_ema_12478.pt
export TANITAD_REPO=$T R8_LAUNCH_TREE=$T R8_EVAL_KIT=C:/Users/Admin/l6smoke/kit R8_BATTERY_CODE=E:/Projects/TanitAD-artifacts/mm/x2pod/l7ns2_build/code/r8batt_ef CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$T/stack;$T/taniteval;$INC/2026-09-28-refcv7-standard-tests/navsim/code"
step() { local l=$1; shift; "$@" > $X/$l.log 2>&1; local rc=$?; echo "$l rc=$rc $(date +%H:%M:%S) | $(grep -vE 'Warning|warn\(' $X/$l.log | tail -n 1 | cut -c1-220)"; return $rc; }
MD5=$(md5sum $CK | cut -c1-32); echo "ckpt md5 $MD5"
[ -s $X/gt/xtac_gt.npz ] || { mkdir -p $X/gt; step gt $PY $XK/code/build_xtac_gt.py --inputs $INP --tokens-file $SAMPLE --out-dir $X/gt --tree $T || exit 1; }
$PY -c "import json; t=sorted(json.load(open('$SAMPLE'))['tokens'])[:4]; json.dump({'tokens': t}, open('$X/t4.json','w'))"
roll() { local a=$1 t=$2; shift 2; [ -s $X/roll_$t/bridge/xtac_record.json ] && { echo "have $t"; return; }; mkdir -p $X/roll_$t/bridge; step roll_$t $PY $XK/code/tac_probe.py $P --xtac-arm $a "$@" -- --split navtrain --arms R8_LEGAL,R8_LEGAL_s1 --inputs $INP --bank1 $S/frame_bank --bank1-kind navtest --logs-root $S/openscene/navsim_logs/trainval --road-plane $INC/2026-09-23-refcv6-standard-tests/navsim/raw/inputs/road_plane_navhard_warmup_logs.json --ckpt $CK --config C:/Users/Admin/l7ns2_work/gpu/config.json --ckpt-md5 $MD5 --label "X-TAC $a trial $t (dev-box build check, never a reading)" --device cpu --precision auto --threads 4 --out $X/roll_$t/bridge --tokens-file $X/t4.json; }
roll OWN own --gt $X/gt/xtac_gt.npz || exit 1
roll SELF self || exit 1
step ident $PY $K/x2x3/x3_identity_check.py --new $X/roll_self/bridge/rows_R8_LEGAL.jsonl --banked $X/roll_own/bridge/rows_R8_LEGAL.jsonl --tol 0 --out $X/id.json
B=$X/roll_own/bridge
step mkconst $PY $XK/code/xtac_read.py mkconst --own-dump $B/tac_OWN_s0.npz $B/tac_OWN_s1.npz --out $X/const.json
roll K-CUT kcut --hier-const $X/const.json
roll K-CUT kcutd1 --hier-const $X/const.json --d1-scale 2.0
roll K-SHUF kshuf --gt $X/gt/xtac_gt.npz --donor $B
roll O-SHARP osharp --donor $B
roll O-HYP ohyp --gt $X/gt/xtac_gt.npz
roll O-GOAL2 ogoal2 --gt $X/gt/xtac_gt.npz
roll O-ALL oall --gt $X/gt/xtac_gt.npz
echo XT_CHAIN_END
