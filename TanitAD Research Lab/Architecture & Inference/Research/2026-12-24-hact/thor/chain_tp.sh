#!/bin/bash
# H-HACT2-25 (PREREG_HACT2O.md), detached: arm Tp0 = Tf0's recipe that also learns how plans of its own making end.
# waits (chain_own3.sh with Tf1; the plans, free_make.sh) -> card, argv -> the GPU lock -> launch check -> training (gives way to the download's planner step) -> looks -> the judge.
# Every step leaves its file and is skipped when it is there. DRY=1 says what it would do. Start: cd /home/nvidia/hact && setsid nohup bash six/../free/chain_tp.sh >> chain_tp.out 2>&1 < /dev/null &   (COMMIT.tp, tree_<12>, WANT_<12>, gate/G-SUITE_<12>.json)
K=$(cd "$(dirname "$0")" && pwd); . /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; R=$H/runs2; Q=$H/gate; O=$W2/free; N=Tp0; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l; TF=$R/$N/train.log; YT=$H/YIELD_TP; WO=$H/WANT_OPEN
CARD=$H/PREREG_HACT2O.md; CARD_SHA=9e895dcaeb3d4da40560a41e45780e59bc13843c792c9337c0e3ea96ab84209a; GO7=$H/GO_OWNPLANS_20261228.txt; P0=$PYTHONPATH
say() { echo "$(date -u +%FT%TZ) $*"; }; die() { say "ZZTP_FAIL $*"; exit 1; }
lock() { [ -n "${TOK:-}" ] && return 0; exec 9>"$LOCKF"; flock -w 43200 9 || die lock; export R7_GPU_LOCK=$W/gpu_token.lock
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
  [ -n "$TOK" ] && [ "$TOK" != NONE ] || die token; export R10RL_GPU_LOCK_TOKEN=$TOK; trap rel EXIT; }
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; }
free_() { rel; trap - EXIT; exec 9>&-; }
asks() { local p; [ -s "$WO" ] && p=$(cut -d' ' -f1 "$WO" 2>/dev/null) && [ -n "$p" ] && kill -0 "$p" 2>/dev/null; }      # a file whose writer is gone counts for nothing
turn() { local t=0; asks || return 0; say "ZZTP_TURN another step goes first: $(cat "$WO" 2>/dev/null)"; while asks && [ $t -lt 10800 ]; do sleep 5; t=$((t+5)); done; say "ZZTP_TURN_END after $t s"; }
guard() { while kill -0 $1 2>/dev/null; do sleep 30; asks && [ ! -e $YT ] && [ $((SECONDS-SINCE)) -ge 1800 ] && { touch $YT; say "ZZTP_PAUSES for the download's planner step"; }; done; }
C=$(cat $H/COMMIT.tp 2>/dev/null); C12=${C:0:12}; T=$H/tree_$C12; S=$T/stack/scripts; AF=$Q/argv_h2-$N.json; f=$Q/PASS_${C12}_h2-$N.json
argv() { $PY - "$R/Tf0/config.json" "$1" <<PY
import json, sys
v = json.load(open(sys.argv[1]))["argv"]; old = dict(zip(v[::2], v[1::2])); new = {"--out": "$R/$N", "--yield-file": "$YT", "--k-free": "48", "--free-plans": "$O/free_0.npz,$O/free_1.npz"}
off = {"--soft-file": "none", "--levels": "none", "--own-pack": "none", "--around-files": "none", "--truth": "0", "--soft": "0.0", "--cams": "0.0", "--w-far": "0.0", "--w-man": "0.0", "--p-goal": "0.0", "--w-spread": "0.0", "--own": "0", "--back": "0", "--hide": "0.0", "--around": "0.0"}      # options younger than Tf0, all off, as Tf0 ran
clash = {k: old[k] for k in off if k in old and old[k] != off[k]}
if clash: sys.exit(f"Tf0 had {clash}")
a = {**old, **off, **new}; json.dump([x for kv in a.items() for x in kv], open(sys.argv[2], "w")); print("options", len(a), "changed against Tf0:", {k: v for k, v in new.items()})
PY
}
if [ "${DRY:-0}" = 1 ]; then for x in $CARD $GO7 $H/COMMIT.tp $T $H/WANT_$C12 $Q/G-SUITE_$C12.json $O/free_0.npz $O/free_1.npz $R/Tf0/final.pt $R/Tf1/final.pt $I/Tf0_d.npz $K/free_judge.py $H/p/fixed2.npz; do [ -e $x ] && echo "  there    $x" || echo "  MISSING  $x"; done
  [ "$(sha256sum $CARD | cut -d' ' -f1)" = $CARD_SHA ] && echo "  the card is the sealed one" || echo "  THE CARD IS NOT THE SEALED ONE"; t=$(mktemp); argv $t; [ -d $S ] && PYTHONPATH=$T/stack CUDA_VISIBLE_DEVICES= $PY -c "import sys; sys.path[:0]=['$S','$T/stack']; import json, hact2_gate as G; print('gate argv refusals', G.argv_refusals(G.PROFILES['h2-$N'], json.load(open('$t')), open('$H/TAP_H2').read().strip()))"; rm -f $t; exit 0; fi
[ -s $GO7 ] || die "no go"; [ -n "$C" ] && [ -d $S ] && [ -s $H/WANT_$C12 ] || die "COMMIT.tp, its tree or WANT is not there"; [ "$(sha256sum $CARD | cut -d' ' -f1)" = $CARD_SHA ] || die "the card is not the sealed one"
exec 7> $O/chain.lock; flock -n 7 || die "another one runs"; mkdir -p $O/look $O/judge; rm -f $YT; say "ZZTP_START commit $C12"
until grep -qs "ZZFREEMAKE_DONE\|ZZFREEMAKE_FAIL" $K/make.out && grep -qs '"status": "PASS"\|"status": "FAIL"' $Q/G-SUITE_$C12.json && ! pgrep -f "^bash ([^ ]*/)?chain_own3.sh" > /dev/null; do sleep ${NAP:-30}; done
grep -q ZZFREEMAKE_DONE $K/make.out || die "the plans: $(grep ZZFREEMAKE_FAIL $K/make.out | tail -n 1 | cut -c1-300)"; grep -q '"status": "PASS"' $Q/G-SUITE_$C12.json || die "the test record"
export PYTHONPATH=$T/stack HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1; say "ZZTP_READY"
if [ ! -e $R/$N/final.pt ]; then say "ZZTP_ARGV $(argv $AF)"; turn; lock
  [ -s $f ] || { $PY $S/hact2_gate.py run --profile h2-$N --argv-file $AF --tree $T --commit $C --want-tree $(cat $H/WANT_$C12) --suite $Q/G-SUITE_$C12.json --out $Q --tap $(cat $H/TAP_H2) --weights $ENC > $Q/gate_h2-$N.log 2>&1 7>&- 9>&-; say "$(grep ZZHACTGATE $Q/gate_h2-$N.log | tail -n 1 | cut -c1-900)"; }
  [ -s $f ] || die "gate refused: $(tail -n 3 $Q/gate_h2-$N.log | cut -c1-600)"; mkdir -p $R/$N; again=0
  while [ ! -e $R/$N/final.pt ]; do SINCE=$SECONDS; n0=$(cat $TF 2>/dev/null | wc -l); $PY $S/hact2_gate.py exec --pass-file $f --argv-file $AF >> $TF 2>&1 7>&- 9>&- & X=$!; guard $X 7>&- 9>&-; wait $X; rc=$?; rm -f $YT; [ -e $R/$N/final.pt ] && break
    new=$(tail -n +$((n0+1)) $TF); [ $rc = 7 ] && { free_; turn; lock; say "ZZTP_GOES_ON $(tail -n 1 $TF | cut -c1-100)"; continue; }
    if [ $rc = 3 ] || [ $rc = 5 ] || grep -q "ZZHACTGATE-REFUSED\|ZZREFUSE_\|ZZHACT_NONFINITE" <<< "$new"; then die "training refused (rc $rc): $(tail -n 2 <<< "$new" | cut -c1-400)"; fi
    again=$((again+1)); [ $again -le 5 ] || die "training stopped a sixth time (rc $rc)"; say "ZZTP_AGAIN $again of 5, rc $rc: $(tail -n 1 $TF | cut -c1-200)"; sleep 60; done; say "ZZTP_TRAINED $(tail -n 1 $TF | cut -c1-200)"; fi
RUNS=$N,Tf0; [ -e $R/Tf1/final.pt ] && RUNS=$RUNS,Tf1; export RUNS; lock
for s in r1s0 d; do ce=$W2/$([ $s = r1s0 ] && echo p_r1 || echo p1)/cells.npy
  for r in ${RUNS//,/ }; do [ -s $O/look/${r}_$s.npz ] || $PY $S/hact2_free.py look --run $R/$r --pack $W2/pack2_$s.npz --cells $ce --weights $ENC --shapes $H/p/fixed2.npz --out $O/look/${r}_$s.npz --device cuda >> $O/look/log.out 2>&1 7>&- 9>&- || die "look $r $s: $(tail -n 1 $O/look/log.out | cut -c1-300)"
    [ -s $I/${r}_$s.npz ] || $PY $S/hact2_read.py look --run $R/$r --pack $W2/pack2_$s.npz --cells $ce --weights $ENC --out $I/${r}_$s.npz >> $O/look/log.out 2>&1 7>&- 9>&- || die "adopted form $r $s: $(tail -n 1 $O/look/log.out | cut -c1-300)"; say "ZZTP_LOOK $r $s"; done; done; free_
export CODE=$T SC TREE_LAUNCH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2; export PYTHONPATH=$T/stack:$S:$P0; J="nice -n 5 $PY $K/free_judge.py"
sc() { nice -n 5 $LPY $S/hact2_free.py score --plans $O/judge/plans_$1.npz --pack $W2/pack2_$1.npz --metric-cache $2 --tap $H/pdm_tap --tree $TREE_LAUNCH/stack --out $O/judge/s_$1 --workers 8 >> $O/judge/log.out 2>&1; }
{ $J prep r1s0 && sc r1s0 $MCS && $J choose && $J prep d && sc d $MC && $J read; } >> $O/judge/log.out 2>&1 7>&- || die "judge: $(tail -n 2 $O/judge/log.out | cut -c1-400)"
say "$(tail -n 1 $O/judge/READ_FREE.txt)"; say ZZTP_DONE
