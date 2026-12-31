#!/bin/bash
# extras for the scenes scored earlier, CPU only; training scenes first, then R2; stops with an error if one score differs
. /home/nvidia/hact/env.sh; W2=$H/work2
for s in r1s0 train r2; do [ -e $W2/ex/$s.ok ] && continue; m=$MC; [ $s = r1s0 ] && m=$MCS
  rm -rf "${W2:?}/ex/${s:?}"; MC_DIR=$m nice -n 5 $LPY $H/relabel.py $s $W2/ex/$s 6 > $W2/log/relabel_$s.log 2>&1; grep -q "stored scores 0.0 missing 0" $W2/log/relabel_$s.log && touch $W2/ex/$s.ok || { echo "ZZH2_FAIL_relabel $s"; tail -3 $W2/log/relabel_$s.log; exit 1; }; echo "ZZH2_RELABEL $s ok"; done; echo ZZH2_RELABEL_DONE
