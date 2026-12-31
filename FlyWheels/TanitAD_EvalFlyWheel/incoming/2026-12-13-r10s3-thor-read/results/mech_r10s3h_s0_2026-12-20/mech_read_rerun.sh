#!/bin/bash
# MM 4a3d05 2026-12-20: re-run ONLY step 6 (xtac_read.py -> XTAC_VERDICT.json) of thor_s3_mech.sh for R10-H s0.
# Steps 1-5 (GT, smoke, rolls, scoring, families) finished in the 11:23Z run; step 6 died on a missing kit file
# (thor_kit3/2026-12-02-nt-a1-navtest-read/code/x2_read.py, now installed from git blob 81c79d0f).
# The command and the asserts below are copied from thor_s3_mech.sh lines 161-170, with the same environment (thor_env.sh).
set -u
export THOR_JOB=r10s3h THOR_TSEED=0 THOR_SUB=mech THOR_KIT=/home/nvidia/r8ns/nt/thor_kit3
. $THOR_KIT/thor_env.sh
XK=$THOR_KIT/xtac
XTD=$X23; GTD=$XTD/gt; VD=$XTD/verdict; SCD=$XTD/scores; FAMD=$XTD/families
GT=$GTD/xtac_gt.npz
echo "mech_read_rerun start $(date -u +%FT%TZ) XTD=$XTD"
[ -f $VD/read.out ] && cp -p $VD/read.out $VD/read.out.first_run_missing_x2read
echo "ZZXTAC_C1_BACKEND thor_own_replicate (the xtac_read --harness csvs below are the Thor OWNREP rolls, NOT A1's banked pod rows; amendment sec. C1)"
$PY $XK/code/xtac_read.py read --s3-tgp --inputs $SAMPLE_INP --scores-root $SCD/scores --roll-root $XTD --gt $GT --out-dir $VD \
 --harness-s0 $SCD/scores/r8sel_xtOWNREP_R8_LEGAL/r8sel_xtOWNREP_R8_LEGAL.csv --harness-s1 $SCD/scores/r8sel_xtOWNREP_R8_LEGAL_s1/r8sel_xtOWNREP_R8_LEGAL_s1.csv \
 --families-dir $FAMD --bars8-path $XK/navsim_bars8.py \
 --ci-path $C/tree/taniteval/adapters/navsim_ci.py > $VD/read.out 2>&1
echo "xtac_read rc=$?"
grep -q 'ZZXTACREAD ' $VD/read.out || { echo "ZZFAIL_read"; tail -20 $VD/read.out; exit 20; }
grep ZZXTACREAD $VD/read.out
grep -q '"S3_stop_rule"' $VD/XTAC_VERDICT.json || { echo "ZZFAIL_no_s3_stop_rule"; exit 20; }
grep -A8 '"S3_stop_rule"' $VD/XTAC_VERDICT.json | head -14
echo "ZZXTAC_S3_STOP_RULE_WRITTEN $VD/XTAC_VERDICT.json"
echo "ZZS3MECH_READ_RERUN_DONE $(date -u +%FT%TZ)"
