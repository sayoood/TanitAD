#!/bin/bash
# rehearsal without GPU: open_chain2.sh with stand-ins for fetching, preparing, planner and keeping, beside the training loop of chain_own2.sh with a stand-in trainer; both on a lock and folders of their own
B=/home/nvidia/hact/open/reh2; mkdir -p $B/w $B/r; cd $B; L=$B/gpu.lock; : > $L; say() { echo "$(date +%T) $*"; }
python3 -c "import json; json.dump([['a%d'%i,'x','0',1] for i in range(9)], open('list.json','w')); json.dump({}, open('pick.json','w')); json.dump({'r1':1}, open('want.json','w'))"
cat > cut.sh <<'E'
n=$5; sleep 2; [ $n = a4 ] && { echo broken; exit 1; }; echo x > $4/$n.tar; echo "{\"name\": \"$n\", \"recordings\": {\"q\": 1}}" > $4/$n.json; echo "cut $n"
E
cat > sample.sh <<'E'
n=$(basename $1 .tar); c=100; [ $n = a2 ] && c=0; echo "{\"count\": $c}" > $3/sample.json
E
cat > prep.sh <<'E'
sleep 1; [ $1 != a6 ]
E
cat > fan.sh <<'E'
exec 9>/home/nvidia/hact/open/reh2/gpu.lock; flock 9; echo "$(date +%T) PLANNER has the lock: $(basename $1)"; echo x >> /home/nvidia/hact/open/reh2/both; [ $(cat /home/nvidia/hact/open/reh2/training 2>/dev/null || echo 0) = 0 ] || echo "BOTH AT ONCE"; sleep 1
E
echo 'sleep 1' > keeper.sh
cat > trainer.sh <<'E'
s=$(cat r/step 2>/dev/null || echo 0); echo 1 > training; while [ $s -lt 40 ]; do sleep 1; s=$((s+1)); echo $s > r/step; [ -e r/YF ] && { echo 0 > training; echo "ZZHACT_YIELD step $s" >> r/train.log; exit 7; }; done; echo 0 > training; echo "done $s" >> r/train.log; touch r/final.pt
E
rm -f r/* w/keep/* w/front/* w/run/*.bad w/run/*/PREPPED w/run/PREP_END w/found.json
WORK_DIR=$B/w LIST=$B/list.json PICK=$B/pick.json WANT=$B/want.json WO=$B/WANT_OPEN LOCKT=$L TEST=1 OC_NAP=1 OC_MIN=250 OC_CUT="bash $B/cut.sh" OC_SAMPLE="bash $B/sample.sh" OC_PREP="bash $B/prep.sh" OC_FAN="bash $B/fan.sh" OC_KEEPER="bash $B/keeper.sh" bash $B/open_chain2.sh > open.out 2>&1 & OC=$!
# the loop, cut out of chain_own2.sh itself
R=$B; N=r; YF=$B/r/YF; WO=$B/WANT_OPEN; REST=5; HELD=""; hold() { touch "${YF:?}"; HELD=1; }; go_on() { [ -n "$HELD" ] && rm -f "${YF:?}"; HELD=""; }; free_() { exec 9>&-; }; lock() { exec 9>$L; flock 9; }; PY=true; H=$B
eval "$(grep -E '^WO=|^turn\(\)' $B/chain_own2.sh | sed 's/^WO=[^;]*; //')"; eval "$(sed -n '/^guard() {/,/done; }$/p' $B/chain_own2.sh | sed 's/sleep 30/sleep 1/')"; type guard | grep -q GAVE && say "guard is chain_own2's"
f=x; Q=$B; S=$B; turn; lock
eval "$(sed -n '/else mkdir -p \$R\/\$N; while/,/ZZOWN_GOES_ON/p' $B/chain_own2.sh | sed 's/^ *else //; s/\$PY \$S\/hact2_gate.py exec --pass-file \$f --argv-file \$Q\/argv_h2-\$N.json/bash trainer.sh/')"
free_; [ -e r/final.pt ] && say "TRAINED, log: $(tr '\n' ';' < r/train.log)" || say "NOT TRAINED"; wait $OC; echo ---; cat open.out; ls w/keep w/run/*.bad; [ -e $WO ] && echo "WANT_OPEN LEFT"; [ -e $YF ] && echo "YIELD LEFT"; echo ZZREH_END
