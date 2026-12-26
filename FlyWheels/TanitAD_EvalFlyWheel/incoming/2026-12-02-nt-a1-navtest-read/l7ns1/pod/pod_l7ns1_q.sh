#!/bin/bash
# pod_l7ns1_q.sh [--dry]  -- L7-NS-1 step 1 on backend B_POD (PREREG_L7NS1_QRERANK.md): dump A1's own per-candidate query q on the E-NS-HEAD sample.  Mirrors pod_fanhead.sh / pod_gatek.sh.
#   0. refusals: prereg sha, A1 EMA-12,478 md5 0dcb5056..., config md5, the MM's go file, kit files, fan_dump.py sha (the UNCHANGED E-NS-HEAD dumper), banked fans, GPU/disk
#   1. SMOKE (20 tokens, arm R8_LEGAL): q-tap roll -> Q2 subset (its fan bit-equal to the banked fan on those tokens) + Q2-MUT (must exit 3) + Q1 + Q1-MUT on those tokens
#   2. FULL rolls, A1 EMA-12,478, 2,089 tokens, arms R8_LEGAL + R8_LEGAL_s1                                                                   GPU
#   3. Q1 (q identity vs the checkpoint's head) and Q2 (roll identity vs the banked fans) on the full dumps                                  CPU
# This runner NEVER touches /workspace/locks/PRIORITY_refcv9 (l7ns1_chain.sh owns it).  Launch via the chain (preferred) or directly:
#   nohup setsid bash /workspace/r8ns/x2x3kit/l7ns1/l7ns1_chain.sh > /home/nvidia/r8ns/nt/x2x3/l7ns1_chain.out 2>&1 < /dev/null &
#   bash /workspace/r8ns/x2x3kit/l7ns1/pod_l7ns1_q.sh --dry          # prints commands and refusals only
# Env: Q1FORM=strict|pre_graft (default strict = the sealed wording; see README), QPASSES=2, QPARTS=117,32.
# Markers: ZZREFUSE_<why> | ZZQROLLED_* | ZZQ2_SMOKE_PASS / ZZQ2_MUTATE_RED / ZZQ1_SMOKE_PASS | ZZQ1 / ZZQ2 (full) | ZZFAIL_<stage> | ZZL7NS1_POD_DONE.
# Time (ESTIMATED, not measured): two full rolls ~1-1.5 h GPU each as for the E-NS-HEAD fan rolls (that roll took 973.6 s wall for both arms on this pod).
set -u
RUNNER=pod_l7ns1_q
. /workspace/r8ns/x2x3kit/pod_common.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
L7K=${L7K:-$PK/l7ns1}; FHK=${FHK:-$PK/fanhead}; L7D=$X23/l7ns1; CH=12478
A1_MD5_PREREG=0dcb5056cde01233cb43185d52cb0118   # ckpt_ema_12478.pt (the EMA, never the RAW ckpt)
CK_EXPECT=/home/nvidia/r8ns/nt/runs/nt-a1-s0/ckpt_ema_$CH.pt
CFG_EXPECT=/home/nvidia/r8ns/ckpt/config.json
CFG_MD5=4ce2c77230dc4e802e78b39ce05af916                               # md5 of inputs/config.json (filled by the build; asserted by tests)
FANDUMP_SHA8=a1b074e0                     # sha256 prefix of the UNCHANGED fan_dump.py (E-NS-HEAD kit)
PREREG=$L7K/PREREG_L7NS1_QRERANK.md
PREREG_SHA8=ec60e387
Q1FORM=${Q1FORM:-pre_graft}   # MM: PREREG_L7NS1_QRERANK.AMENDMENT-1 (Q1 = emitting head vs its own output)
CK=$A1RUN/ckpt_ema_$CH.pt
RBB=$X23/fanhead/roll_fh$CH/bridge                # the banked E-NS-HEAD roll (Q2's reference)
echo "pod_l7ns1_q start $(date -u +%FT%TZ) host=$(hostname) dry=$DRY q1form=$Q1FORM"
pc_shim
[ "$(sha256sum "$PREREG" 2>/dev/null | cut -c1-8)" = "$PREREG_SHA8" ] || refuse ZZREFUSE_prereg_sha "$PREREG (sha256 must start $PREREG_SHA8)" 9
[ -s $NTD/GO_L7NS1.txt ] || refuse ZZREFUSE_no_go "$NTD/GO_L7NS1.txt (the MM writes it; this runner never does)" 10
[ "$CK" = "$CK_EXPECT" ] || refuse ZZREFUSE_ckpt_path "$CK != $CK_EXPECT" 12
[ "$CFG" = "$CFG_EXPECT" ] || refuse ZZREFUSE_cfg_path "$CFG != $CFG_EXPECT" 12
for f in $CK $CFG $L7K/fan_dump_q.py $L7K/q_identity.py $L7K/q_roll_identity.py $L7K/roll_q.sh $FHK/fan_dump.py $SAMPLE $SAMPLE_INP $RBB/fan_R8_LEGAL.npz $RBB/fan_R8_LEGAL_s1.npz; do
  pc_need "$f" ZZREFUSE_missing_input
done
if [ -s "$CK" ]; then [ "$(md5sum $CK | cut -c1-32)" = $A1_MD5_PREREG ] || refuse ZZREFUSE_ckpt_md5 "$CK != $A1_MD5_PREREG" 12; fi
if [ -s "$CFG" ]; then [ "$(md5sum $CFG | cut -c1-32)" = $CFG_MD5 ] || refuse ZZREFUSE_cfg_md5 "$CFG != $CFG_MD5 (inputs/config.json)" 12; fi
if [ -s "$FHK/fan_dump.py" ]; then [ "$(sha256sum $FHK/fan_dump.py | cut -c1-8)" = $FANDUMP_SHA8 ] || refuse ZZREFUSE_fan_dump_sha "$FHK/fan_dump.py is not the E-NS-HEAD dumper ($FANDUMP_SHA8)" 12; fi
[ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 15 ] || refuse ZZREFUSE_disk_lt15G "" 12
pc_gpu_info
pc_do "mkdir -p $L7D"

# ---- 1. SMOKE ---------------------------------------------------------------------------------------------------------------------------
SM=$L7D/smoke20_tokens.json
if stage_done smoke; then echo "SKIP smoke"; else
  pc_do "$PY -c \"import json; t=sorted(json.load(open('$SAMPLE'))['tokens'])[:20]; json.dump({'tokens': t}, open('$SM','w'))\""
  pc_do "bash $L7K/roll_q.sh l7q20 $CK R8_LEGAL $SM > $L7D/roll_l7q20.out 2>&1"
  pc_assert_grep 'ZZQROLLED_l7q20_R8_LEGAL' $L7D/roll_l7q20.out ZZFAIL_smoke_roll
  SB=$L7D/roll_l7q20/bridge
  pc_do "$PY $L7K/q_roll_identity.py --new-s0 $SB/fan_R8_LEGAL.npz --banked-s0 $RBB/fan_R8_LEGAL.npz --subset-ok --out $L7D/Q2_smoke.json > $L7D/Q2_smoke.log 2>&1"
  pc_assert_grep 'ZZQ2 .*"pass": true' $L7D/Q2_smoke.log ZZFAIL_smoke_q2
  pc_emit ZZQ2_SMOKE_PASS
  pc_do "$PY $L7K/q_roll_identity.py --new-s0 $SB/fan_R8_LEGAL.npz --banked-s0 $RBB/fan_R8_LEGAL.npz --subset-ok --mutate --out $L7D/Q2_smoke_MUT.json > $L7D/Q2_smoke_MUT.log 2>&1; mrc=\$?; [ \$mrc = 3 ] || { echo ZZFAIL_q2_mutation_arm_not_red; exit 3; }"
  pc_emit ZZQ2_MUTATE_RED
  pc_do "$PY $L7K/q_identity.py --ckpt $CK --q-s0 $SB/q_R8_LEGAL.npz --expect-n 0 --form $Q1FORM --out $L7D/Q1_smoke.json > $L7D/Q1_smoke.log 2>&1"
  pc_assert_grep 'ZZQ1 .*"pass": true' $L7D/Q1_smoke.log ZZFAIL_smoke_q1
  pc_emit ZZQ1_SMOKE_PASS
  stage_mark smoke
fi

# ---- 2. FULL rolls (GPU) ----------------------------------------------------------------------------------------------------------------
if stage_done rolls; then echo "SKIP rolls"; else
  pc_do "bash $L7K/roll_q.sh l7q$CH $CK R8_LEGAL,R8_LEGAL_s1 > $L7D/roll_l7q$CH.out 2>&1"
  for A in R8_LEGAL R8_LEGAL_s1; do pc_assert_grep "ZZQROLLED_l7q${CH}_$A" $L7D/roll_l7q$CH.out ZZFAIL_roll_$A; done
  stage_mark rolls
fi
RB=$L7D/roll_l7q$CH/bridge

# ---- 3. Q2 and Q1 on the full dumps (CPU) -----------------------------------------------------------------------------------------------
pc_do "$PY $L7K/q_roll_identity.py --new-s0 $RB/fan_R8_LEGAL.npz --new-s1 $RB/fan_R8_LEGAL_s1.npz --banked-s0 $RBB/fan_R8_LEGAL.npz --banked-s1 $RBB/fan_R8_LEGAL_s1.npz --out $L7D/Q2.json > $L7D/Q2.log 2>&1"
pc_do "grep ZZQ2 $L7D/Q2.log"
pc_do "$PY $L7K/q_roll_identity.py --new-s0 $RB/fan_R8_LEGAL.npz --new-s1 $RB/fan_R8_LEGAL_s1.npz --banked-s0 $RBB/fan_R8_LEGAL.npz --banked-s1 $RBB/fan_R8_LEGAL_s1.npz --mutate --out $L7D/Q2_MUT.json > $L7D/Q2_MUT.log 2>&1; mrc=\$?; [ \$mrc = 3 ] && echo ZZQ2_MUTATE_RED || echo ZZFAIL_q2_mutation_arm_not_red"
pc_do "$PY $L7K/q_identity.py --ckpt $CK --q-s0 $RB/q_R8_LEGAL.npz --q-s1 $RB/q_R8_LEGAL_s1.npz --form $Q1FORM --out $L7D/Q1.json > $L7D/Q1.log 2>&1"
pc_do "grep -E 'ZZQ1' $L7D/Q1.log"
# Q1 / Q2 are REPORTED here, not asserted: a strict-Q1 RED with a pre_graft GREEN (graft terms are non-zero) is a prereg question for the MM, not a pod failure.
pc_emit "ZZL7NS1_POD_DONE $(date -u +%FT%TZ)"
pc_end
