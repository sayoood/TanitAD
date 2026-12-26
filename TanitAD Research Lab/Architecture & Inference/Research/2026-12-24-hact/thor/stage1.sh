#!/bin/bash
# HAct 2, data for the first comparison, detached. Waits for the D plans, then: pack D, encoder probe fit (needs enc_feats), PL on D. The X plans are put off (x.done is a stand-in, removed again by stage2.sh).
. /home/nvidia/hact/env.sh; W2=$H/work2
say() { echo "$(date -u +%FT%TZ) $*"; }
until grep -q "ZZH2_FANSET d done" $H/fans_x.out; do grep -q ZZH2_FAIL $H/fans_x.out && { say ZZH2_FAIL_stage1_fans; exit 1; }; sleep 10; done
bash $H/pack2.sh d --workers 4 > $W2/log/pack2_d.log 2>&1 || { tail -n 4 $W2/log/pack2_d.log; say ZZH2_FAIL_stage1_pack; exit 1; }
say "$(tail -n 1 $W2/log/pack2_d.log | cut -c1-900)"
until grep -q ZZENC_DONE $H/enc_feats.out; do pgrep -f "enc_feat[s].py" > /dev/null || { say ZZH2_FAIL_stage1_enc; exit 1; }; sleep 10; done
$PY $H/enc_fit.py L24,L14 2 > $H/enc_fit_a.out 2>&1 & a=$!
$PY $H/enc_fit.py L10,S12 2 > $H/enc_fit_b.out 2>&1 & b=$!
wait $a && wait $b || { tail -n 3 $H/enc_fit_a.out $H/enc_fit_b.out; say ZZH2_FAIL_stage1_fit; exit 1; }
grep -h ZZENCFIT $H/enc_fit_a.out $H/enc_fit_b.out; say ZZH2_STAGE1_PROBE_DONE
$PY $H/pl_on_d.py > $H/pl_on_d.out 2>&1 || { tail -n 3 $H/pl_on_d.out; say ZZH2_FAIL_stage1_pl; exit 1; }
say "$(tail -n 1 $H/pl_on_d.out)"; say ZZH2_STAGE1_DONE
