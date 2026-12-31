# dev-box CPU trial of thor_scrrw_dump.sh's chain on 4 real sample clips: finds build defects, NEVER a reading
W=F:/TanitAD-scratch/bevtrial; X=$W/scr/o; K=C:/Users/Admin/r10scr_gate/audit/thor_kit2; H=$K/scrrw; T=$W/scr/tree; S=C:/Users/Admin/l7ns2_work/sample; P=C:/Users/Admin/l7ns2_work/gpu/pkg/code; PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
R=$W/scr/in/runs/nt-r10scr-s0; CK=$R/ckpt_ema_21837.pt; CFG=$R/config.json; INC=$T/FlyWheels/TanitAD_EvalFlyWheel/incoming; NV=C:/Users/Admin/navsim-crun/venv/Scripts/python.exe; V11=F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896
export TANITAD_REPO=$T R8_LAUNCH_TREE=$T R8_EVAL_KIT=C:/Users/Admin/l6smoke/kit R8_BATTERY_CODE=$W/scr/batt_loc CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 TANITAD_R10_EVAL_RANK=blended
export PYTHONPATH="$T/stack;$T/taniteval;$INC/2026-09-28-refcv7-standard-tests/navsim/code"
cd /f/TanitAD-scratch/bevtrial/scr
step() { local l=$1; shift; "$@" > $X/$l.log 2>&1; local rc=$?; echo "$l rc=$rc $(date +%H:%M:%S) | $(grep -vE 'Warning|warn\(' $X/$l.log | tail -n 1 | cut -c1-260)"; return $rc; }
step reach $PY $K/r10_reach_attr.py --pkg-code $P --ckpt $CK --config $CFG --expect-tree $T --out $X/r10_reach.json --out-attr $X/r10_reach_attr.json
$PY -c "import json; t=sorted(json.load(open('C:/Users/Admin/l6inputs/sample_tok.json'))['tokens'])[:4]; json.dump({'tokens': t}, open('$X/t4.json','w'))"
MD5=$(md5sum $CK | cut -c1-32); echo "md5 $MD5"
for D in off on; do mkdir -p $X/roll_$D/bridge; step roll_$D $PY $H/fan_dump_scr.py $P --fan-dump $D --expect-n 149 -- --split navtrain --arms R8_LEGAL,R8_LEGAL_s1 --inputs $S/inputs/navtrain_sample_inputs.json.gz --bank1 $S/frame_bank --bank1-kind navtest --logs-root $S/openscene/navsim_logs/trainval --road-plane $INC/2026-09-23-refcv6-standard-tests/navsim/raw/inputs/road_plane_navhard_warmup_logs.json --ckpt $CK --config $CFG --ckpt-md5 $MD5 --label "SCR trial $D (dev-box build check, never a reading)" --device cpu --precision auto --threads 4 --out $X/roll_$D/bridge --tokens-file $X/t4.json; done
step ident $PY $K/x2x3/x3_identity_check.py --new $X/roll_on/bridge/rows_R8_LEGAL.jsonl --banked $X/roll_off/bridge/rows_R8_LEGAL.jsonl --tol 0 --out $X/id.json
step dumpcheck $PY $H/scr_core.py dump-check --fan $X/roll_on/bridge/fan_R8_LEGAL.npz
PYTHONPATH="C:/Users/Admin/l6smoke/shim;$V11" OMP_NUM_THREADS=1 step score $NV $H/fan_headroom.py score --fan-npz $X/roll_on/bridge/fan_R8_LEGAL.npz --cache-dir $S/nsexp/r8sel_navtrain/metric_cache_navtrain_sample --refe-dir E:/Projects/TanitAD-artifacts/mm/x2pod/fanhead_build/ship/refe --bridge-py $T/taniteval/taniteval/bench/navsim/bridge.py --out $X/scores --workers 2
echo SCR_CHAIN_END
