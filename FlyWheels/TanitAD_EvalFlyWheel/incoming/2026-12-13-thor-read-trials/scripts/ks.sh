# K-SHUF needs its donors inside the rolled set: ground truth built from the same 4 clips
. <(sed -e '/^\[ -s \$X\/gt/,$d' F:/TanitAD-scratch/bevtrial/xt/xt.sh)
roll() { local a=$1 t=$2; shift 2; mkdir -p $X/roll_$t/bridge; step roll_$t $PY $XK/code/tac_probe.py $P --xtac-arm $a "$@" -- --split navtrain --arms R8_LEGAL,R8_LEGAL_s1 --inputs $INP --bank1 $S/frame_bank --bank1-kind navtest --logs-root $S/openscene/navsim_logs/trainval --road-plane $INC/2026-09-23-refcv6-standard-tests/navsim/raw/inputs/road_plane_navhard_warmup_logs.json --ckpt $CK --config C:/Users/Admin/l7ns2_work/gpu/config.json --ckpt-md5 $MD5 --label "X-TAC $a trial $t (dev-box build check, never a reading)" --device cpu --precision auto --threads 4 --out $X/roll_$t/bridge --tokens-file $X/t4.json; }
mkdir -p $X/gt4; step gt4 $PY $XK/code/build_xtac_gt.py --inputs $INP --tokens-file $X/t4.json --out-dir $X/gt4 --tree $T
roll K-SHUF kshuf4 --gt $X/gt4/xtac_gt.npz --donor $X/roll_own/bridge
