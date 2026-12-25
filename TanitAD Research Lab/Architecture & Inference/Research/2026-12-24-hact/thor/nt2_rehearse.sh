#!/bin/bash
# R1 laid out as if it were navtest: its two sets of plans, its frames, its logs. nt2_rehearse.sh
export NT_REHEARSAL=1; . /home/nvidia/hact/env_nt.sh
cp $W/tokens_r1.json $WN/tokens_nt.json; for s in 0 1; do for i in 0 1 2; do ln -sfn $W/fan_sh/r1s$s.$i $WN/fan_sh/nts$s.$i; done; ln -sfn $W/pack_r1s$s.npz $WN/pack_nts$s.npz; done
[ -s $WN/RIGS_NT.json ] || $PY $H/nt_rigs.py $SITE_IN $SITE_BANK $SITE_LOGS $WN/RIGS_NT.json 2> $WN/log/rigs.err | grep ZZNT_RIGS || stop ZZNT2_FAIL_rigs
printf '{"inputs": "%s", "bank": "%s", "logs": "%s", "rigs": "%s"}\n' $SITE_IN $SITE_BANK $SITE_LOGS $WN/RIGS_NT.json > $WN/site.json; say "ZZNT2_LAID_OUT $(cat $WN/site.json)"
# PL's picks on R1 stand in for its picks on navtest; the arm named on the command line is picked anew
for t in 0 1; do for s in 0 1; do ln -sfn $W/infer/PL${t}_r1s$s.npz $WN/infer/PL${t}_nts$s.npz; done; done
