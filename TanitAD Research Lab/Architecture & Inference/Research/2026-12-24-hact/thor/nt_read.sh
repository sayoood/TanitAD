#!/bin/bash
# H-HACT-NAVTEST-1, steps 2 and 3 on Thor, detached: waits for the plans, then image features, packing, HAct's choice, official scorer, read. Resumable; gives the machine back when YIELD appears.
# NT_REHEARSAL=1: the held-out set R1 through the same code (tokens_nt.json, fan_sh and the official rows are laid out by rehearse_nt.sh); it must repeat the numbers of READ_PATH.json.
. /home/nvidia/hact/env_nt.sh
S=$TREE/stack/scripts; R=$H/runs; I=$WN/infer; F=$WN/p26x64/feats.npy; PF=$WN/p26x64/pfeats.npy; SITE=$WN/site.json; O=$WN/official; NX=/home/nvidia/r8ns/code/navtest_read; X=/home/nvidia/r8ns/navtest_read
export PYTHONPATH_FAN=$PYTHONPATH; export PYTHONDONTWRITEBYTECODE=1
[ $REH = 1 ] || until grep -q "ZZNT_FANS_DONE\|ZZNT_FAIL\|ZZNT_YIELD" $H/nt_fans.out; do pgrep -f "nt_fan[s].sh" > /dev/null || { sleep 5; grep -q ZZNT_FANS_DONE $H/nt_fans.out || stop "ZZNT_FAIL plans died"; }; sleep 20; done
[ -e $WN/nts0.done ] && [ -e $WN/nts1.done ] || stop ZZNT_FAIL_no_plans
say "ZZNT_READ start tree $(basename $TREE) set $(basename $WN)"
if [ ! -s $WN/RIGS_NT.json ]; then $PY $H/nt_rigs.py $SITE_IN $SITE_BANK $SITE_LOGS $WN/RIGS_NT.json 9>&- 2> $WN/log/rigs.err | grep ZZNT_RIGS || stop ZZNT_FAIL_rigs; fi
printf '{"inputs": "%s", "bank": "%s", "logs": "%s", "rigs": "%s"}\n' $SITE_IN $SITE_BANK $SITE_LOGS $WN/RIGS_NT.json > $SITE
# the frozen weights of the card
[ "$(sha256sum $R/PL0/final.pt | cut -c1-8) $(sha256sum $R/PL1/final.pt | cut -c1-8)" = "4c5a0c93 a46b5780" ] || stop ZZNT_FAIL_weights
if [ $REH = 1 ] && pgrep -f "nt_fan[s].sh" > /dev/null; then say "ZZNT_READ rehearsal beside nt_fans.sh, which holds the lock"; else gpu_take; say "ZZNT_READ lock held"; fi
$PY $S/hact_data.py feats --work $WN --site $SITE --basis $W/p26x64/basis.npz --out $WN/p26x64 --grid 4x10 --patches 96 --weights /home/nvidia/tanit-astra-research/models/dinov3_l --yield-file $YF >> $WN/log/feats.log 2>&1 9>&-; rc=$?
[ $rc = 7 ] && stop ZZNT_YIELD 7
grep -q ZZHACT_FEATS_DONE $WN/log/feats.log || { tail -n 4 $WN/log/feats.log; stop ZZNT_FAIL_feats; }; say "$(tail -n 1 $WN/log/feats.log)"
cp $WN/p26x64/feats_keys.json $WN/p26x64/feats_ts.npy $WN/
for s in nts0 nts1; do ( [ -s $WN/pack_$s.json ] || OMP_NUM_THREADS=1 $PY $S/hact_data.py pack --work $WN --set $s --site $SITE --probe-dir $SC --taniteval $TREE_LAUNCH/taniteval --metric-cache $SITE_MC 9>&- 2> $WN/log/pack_$s.err || { tail -n 4 $WN/log/pack_$s.err; stop ZZNT_FAIL_pack; } ) & done; wait; [ -s $WN/pack_nts0.json ] && [ -s $WN/pack_nts1.json ] || stop ZZNT_FAIL_no_pack
[ -s $WN/near.npz ] || $PY $S/hact_data.py near --work $WN --site $SITE --train-work $W 9>&- || stop ZZNT_FAIL_near
[ -s $WN/dating.json ] || $PY $S/hact_data.py dating --work $WN --site $SITE 9>&- || stop ZZNT_FAIL_dating
export PYTHONPATH=$TREE/stack HACT_LABEL_PYTHON=$LPY OMP_NUM_THREADS=4
inf() { local n=$1 c=$2 s=$3; shift 3
  [ -s $I/${n}_$s.npz ] && return 0
  [ -e $YF ] && stop ZZNT_YIELD 7
  $PY $S/hact_read.py infer --ckpt $c --pack $WN/pack_$s.npz --feats $F --out $I/${n}_$s.npz --device cuda "$@" > $WN/log/infer_${n}_$s.log 2>&1 9>&- || { tail -n 5 $WN/log/infer_${n}_$s.log; stop "ZZNT_FAIL_infer $n $s"; }
}
have() { local n s; for n in "$@"; do for s in nts0 nts1; do [ -s $I/${n}_$s.npz ] || stop "ZZNT_FAIL_missing $n $s"; done; done; }
for s in nts0 nts1; do
  inf untrainedPL untrained $s --pfeats $PF --untrained-future copy --untrained-reg 0.0013 &
  for t in 0 1; do inf PL$t $R/PL$t/final.pt $s --pfeats $PF --path-controls & done
  wait
done
have untrainedPL PL0 PL1
say "ZZNT_READ PL chose"
# the same picks through the official scorer (CPU, beside the rest)
seam() { [ -s $O/$1_$2.seam.npz ] || PYTHONPATH=$TREE/stack:/home/nvidia/r8ns/overlay_scipy $PY $S/hact_read.py seam --work $WN --set $2 --run $1 --like $3 --taniteval $TREE/taniteval --out $O/$1_$2.seam.npz 9>&- || stop "ZZNT_FAIL_seam $1 $2"; }
mkdir -p $O
if [ $REH = 0 ]; then
  BR=/home/nvidia/r8ns/nt/thor_read/r10rlv_s0/navtest/rrv; BANKED="$BR/scores_navtest/r8nt_rrv_R8_LEGAL/r8nt_rrv_R8_LEGAL.csv $BR/scores_navtest/r8nt_rrv_R8_LEGAL_s1/r8nt_rrv_R8_LEGAL_s1.csv"; EXP=12146
  L0=$BR/bridge_navtest/seam_R8_LEGAL.npz; L1=$BR/bridge_navtest/seam_R8_LEGAL_s1.npz
  seam planner nts0 $L0; seam planner nts1 $L1; A=""
  for t in 0 1; do seam PL$t nts0 $L0; seam PL$t nts1 $L1; A="$A --arm PL${t}_nts0=$O/PL${t}_nts0.seam.npz --arm PL${t}_nts1=$O/PL${t}_nts1.seam.npz"; done
  if [ ! -s $O/PL1_nts1.csv ]; then
    ( unset PYTHONPATH TANITAD_REPO R8_LAUNCH_TREE R8_EVAL_KIT R8_BATTERY_CODE HACT_LABEL_PYTHON; export OMP_NUM_THREADS=6 PATH=/usr/bin:$PATH
      python3 $NX/r8nt_score.py jobs --prep $X/prep --scores $O/scores --tag hactpl $A --out $O/jobs.jsonl > $O/jobs.out 2>&1 9>&-
      python3 /home/nvidia/navsim-thor/code/thor/thor_pool.py --jobs $O/jobs.jsonl --state $O/pool_state.json --max-jobs 4 > $O/pool.out 2>&1 9>&-
      python3 $NX/r8nt_score.py finalize --prep $X/prep --scores $O/scores --tag hactpl $A --order-ref $X/controls/STOP_navtest.csv > $O/finalize.out 2>&1 9>&- ) & OFF=$!
  fi
else BANKED="$O/banked_nts0.csv $O/banked_nts1.csv"; EXP=2089; fi
for n in P B; do for t in 0 1; do Q=""; for s in nts0 nts1; do if [ $n = P ]; then inf P$t $R/P$t/final.pt $s --pfeats $PF & else inf B$t $R/B$t/final.pt $s & fi; Q="$Q $!"; done; wait $Q; done; done; have P0 P1 B0 B1
say "ZZNT_READ P and B chose"
if [ $REH = 0 ]; then
  [ -n "${OFF:-}" ] && wait $OFF
  for t in 0 1; do for s in nts0 nts1; do l=r8nt_hactpl_PL${t}_$s; grep -q '"status": *"PASS"' $O/scores/$l/$l.counts.json 2>/dev/null || { tail -n 3 $O/pool.out $O/finalize.out; stop "ZZNT_FAIL_official $l"; }; cp $O/scores/$l/$l.csv $O/PL${t}_$s.csv; done; done
  say "ZZNT_READ official scorer done"
fi
$PY $S/hact_read.py navtest --work $WN --train-work $W --taniteval $TREE/taniteval --banked $BANKED --official $O --expect $EXP --out $WN/read > $WN/log/read.log 2>&1 9>&- || { tail -n 5 $WN/log/read.log; stop ZZNT_FAIL_read; }
grep ZZHACT_NAVTEST_READ $WN/log/read.log | cut -c1-2500
say ZZNT_READ_DONE
