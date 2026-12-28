#!/bin/bash
# card H-HACT2-24: inputs, encoder numbers (3 parts), HAct 2 alone (3 parts), the echo, seams, the official scorer, the reading. Processor only. Y_REH=1 = rehearsal.
cd /home/nvidia/hact/p/y; . /home/nvidia/hact/env.sh; export SC TREE_LAUNCH PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1
W=full; [ "$Y_REH" = 1 ] && W=reh; mkdir -p $W/log; L=$W/log; N="nice -n 13"; say() { echo "$(date -u +%FT%TZ) $*"; }
die() { echo "ZZEGOY_FAIL $*"; exit 1; }
sha256sum -c PREREG_HACT2Y.md.sha256 || die "the card is not the sealed one"
free() { df --output=avail -BG /home | tail -n 1 | tr -dc 0-9; }; [ "$(free)" -ge 16 ] || die "disk $(free) GB free"
say "ZZY_START $W"
OMP_NUM_THREADS=3 $N env PYTHONPATH=/home/nvidia/navsim-thor/code/stubs $LPY -u y_setup.py > $L/setup.out 2>&1 || die "setup $(tail -n 1 $L/setup.out)"
[ -s $W/a.npz ] || OMP_NUM_THREADS=3 $N env PYTHONPATH=/home/nvidia/navsim-thor/code/stubs $LPY -u y_ina.py > $L/ina.out 2>&1 || die "inputs $(tail -n 1 $L/ina.out)"
[ -s $W/in.npz ] || OMP_NUM_THREADS=3 $N $PY -u y_in.py > $L/in.out 2>&1 || die "inputs $(tail -n 1 $L/in.out)"
grep -h "^Y_" $L/ina.out $L/in.out
[ -s ctl/picks.json ] || OMP_NUM_THREADS=9 $N $PY -u y_ctl.py > $L/ctl.out 2>&1 || die "navtest control $(tail -n 1 $L/ctl.out)"
grep -h ZZY_CTL $L/ctl.out
$PY -c "import json,sys; sys.exit(json.load(open('ctl/picks.json'))['same pick as the stored graphics-card read'] < 19)" || die "navtest control: the picks do not repeat"
say "ZZY_INPUTS"
three() { local tag=$1 ok=$2; shift 2; local p=(); for k in 0 1 2; do OMP_NUM_THREADS=3 $N $PY -u "$@" $k > $L/$tag$k.out 2>&1 & p[$k]=$!; done; for k in 0 1 2; do wait ${p[$k]} || die "$tag part $k $(tail -n 1 $L/$tag$k.out | cut -c1-300)"; grep -q "$ok" $L/$tag$k.out || die "$tag part $k has no end line"; done; }
three cells ZZY_CELLS y_cells.py; say "ZZY_CELLS_DONE"
three hact ZZY_HACT y_hact.py in; say "ZZY_HACT_DONE"
three swap ZZY_HACT y_hact.py swap; say "ZZY_SWAP_DONE"
OMP_NUM_THREADS=6 $N $PY -u y_echo.py > $L/echo.out 2>&1 || die "echo $(tail -n 1 $L/echo.out)"; grep -h ZZY_ECHOCTL $L/echo.out
OMP_NUM_THREADS=3 PYTHONPATH=/home/nvidia/r8ns/overlay_scipy:$PYTHONPATH $N $PY -u y_seams.py > $L/seams.out 2>&1 || die "seams $(tail -n 1 $L/seams.out)"; grep -h "swapped picture" $L/seams.out; say "ZZY_SEAMS"
B=/home/nvidia/r8ns/navtest_read/full/bridge_navhard/seam_PRIOR_ha0p.npz; D=/home/nvidia/hact/p/y/$W
$N $LPY -u y_official.py CTL:$B HACT:$D/seam_HACT.npz ECHO:$D/seam_ECHO.npz SWAP:$D/seam_SWAP.npz > $L/official.out 2>&1 || die "official $(grep -h FAIL $L/official.out | tail -n 1 | cut -c1-300)"; say "ZZY_OFFICIAL_DONE"
OMP_NUM_THREADS=3 $N $PY -u y_read.py > $L/read.out 2>&1 || die "read $(tail -n 1 $L/read.out | cut -c1-300)"
cat $L/read.out; say "ZZY_DONE"
