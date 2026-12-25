#!/bin/bash
# HAct 2, detached: the order of my own jobs on the card. Waits for the plans of X, starts the follow-up chain on a free card (its speed check refused Na0 while five data processes ran), then the image cells of X beside the training,
# paused only while the third arm's checks measure the speed.
. /home/nvidia/hact/env.sh; YX=$H/YIELD_X; O=$H/chain_h2c.out; X=$H/chain_x2.out
say() { echo "$(date -u +%FT%TZ) $*"; }
bad() { grep -qs "ZZHACT2B_FAIL" $O && { say "ZZNEXT_FAIL follow-up chain"; exit 1; }; }
startx() { grep -qs "ZZH2X_DONE" $X && return; rm -f "$YX"; setsid nohup bash $H/chain_x.sh >> $X 2>&1 < /dev/null 9>&- & say "ZZNEXT cells of X started"; }
until grep -q ZZH2_FANS_DONE $H/fans_x2.out; do grep -q "ZZH2_FAIL\|ZZH2_YIELD" $H/fans_x2.out && { say "ZZNEXT_FAIL plans of X"; exit 1; }; sleep 3; done
until [ -z "$(pgrep -f 'scripts/[h]act_fan.py --probe')" ]; do sleep 2; done; sleep 5
say "ZZNEXT plans ready, card free"; setsid nohup bash $H/chain_h2b.sh > $O 2>&1 < /dev/null &
until grep -qs "ZZHACTGATE-PASS-h2-Na0" $O; do bad; sleep 3; done
startx
until grep -qs "ZZHACT2B_TEACHING" $O; do bad; sleep 3; done
if ! grep -qs "ZZH2X_DONE" $X; then touch $YX; say "ZZNEXT cells paused for the speed check"; until [ -z "$(pgrep -f 'hact2_data.py [f]eats --out')" ]; do sleep 2; done; fi
until grep -qs "ZZHACTGATE-PASS-h2-[PM]a0" $O; do bad; sleep 3; done
startx; say ZZNEXT_DONE
