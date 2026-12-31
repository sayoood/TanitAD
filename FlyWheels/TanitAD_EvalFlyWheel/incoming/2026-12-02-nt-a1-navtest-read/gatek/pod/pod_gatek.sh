#!/bin/bash
# pod_gatek.sh [--dry]  -- E-GATE-K (PREREG_A1_GATE_SCALE.md, sha256 d449a8fb...) on backend B_POD.  Mirrors pod_fanhead.sh / pod_sel.sh / pod_common.sh.
#   0. refusals: the sealed prereg's sha256, A1 EMA-12,478 md5 0dcb5056..., the MM's go file, kit files, k = 1 inputs (CSV + counts.json), GPU/disk
#   1. SMOKE (20 tokens, seed arm R8_LEGAL): plain roll (unedited bridge wrap) vs the k = 1 wrapper roll -> x3_identity_check.py --tol 0 (G2) + its --mutate
#      arm (must exit 3); a k = 2 smoke roll must DIFFER from the plain roll (the knob is visible); G1 record check of the k = 1 and k = 2 records and the
#      G1-MUT arm (3-of-4 mutant of the real k = 2 record must FAIL G1)
#   2. FULL rolls, A1 EMA-12,478, 2,089 tokens, arms R8_LEGAL + R8_LEGAL_s1, k = 0.5, 2, 4 (one roll per k, GPU flock protocol inside roll_gatek.sh)  GPU
#   3. scoring: x2x3_score_sample.sh per (k, seed), the SAME path as the r8sel_ema12478_* selection scores -> CSV + counts.json (CPU)
#   4. read: gatek_read.py -> $GKD/verdict/GATEK_VERDICT.json (outcome only when every control passes).  Families (beside) are run separately by the MM.
# This runner NEVER touches /workspace/locks/PRIORITY_refcv9 (the MM's chain owns it).  Launch like pod_fanhead (GPU priority protocol around the runner):
#   nohup setsid bash /workspace/r8ns/x2x3kit/pod_gpu_stage.sh pod_gatek bash /workspace/r8ns/x2x3kit/gatek/pod_gatek.sh > $X23/pod_gatek.out 2>&1 < /dev/null &
# Markers: ZZREFUSE_<why> | ZZGKID_PASS / ZZGKID_MUTATE_RED / ZZGKVISIBLE / ZZGKG1_PASS / ZZGKG1MUT_RED | ZZGROLLED_* | ZZSCORED_* | ZZGATEK (verdict line)
#          | ZZFAIL_<stage> | ZZGATEK_ALL_DONE.
# Time (ESTIMATED, not measured): three full rolls ~1-1.5 h GPU each (the X2 selection rolls took that per checkpoint for both seeds); scoring 6 x the
# X2 per-arm scoring time; the read ~1 min CPU.
set -u
RUNNER=pod_gatek
. /workspace/r8ns/x2x3kit/pod_common.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
GKK=${GKK:-$PK/gatek}; GKD=$X23/gatek; CH=12478
A1_MD5_PREREG=0dcb5056cde01233cb43185d52cb0118   # ckpt_ema_12478.pt (PREREG sec. 2); same constant as pod_fanhead.sh, pinned by tests/test_gatek_shell.py
PREREG=$GKK/PREREG_A1_GATE_SCALE.md              # shipped with the kit (the pod tree predates the prereg); sha-checked below
CK=$A1RUN/ckpt_ema_$CH.pt
SC=$X23/sample/scores
K1S0=$SC/r8sel_ema${CH}_R8_LEGAL/r8sel_ema${CH}_R8_LEGAL.csv            # the registered k = 1 selection scores, seed for seed
K1S1=$SC/r8sel_ema${CH}_R8_LEGAL_s1/r8sel_ema${CH}_R8_LEGAL_s1.csv
X2READ=${X2READ:-$GKK/x2_read.py}                # MM 2026-12-03: shipped in this kit with nt_decide_rules.py beside it (x2_read imports it from its own folder); the pod's x2x3/ has no x2_read.py
BARS8=""; for c in $GKK/navsim_bars8.py $C/tree/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-19-refcv8-navsim/code/navsim_bars8.py; do [ -s "$c" ] && { BARS8=$c; break; }; done
CI_PY=$C/tree/taniteval/adapters/navsim_ci.py
echo "pod_gatek start $(date -u +%FT%TZ) host=$(hostname) dry=$DRY"
pc_shim
[ "$(sha256sum "$PREREG" 2>/dev/null | cut -c1-8)" = d449a8fb ] || refuse ZZREFUSE_prereg_sha "$PREREG (sha256 must start d449a8fb)" 9
[ -s $NTD/GO_GATEK.txt ] || refuse ZZREFUSE_no_go "$NTD/GO_GATEK.txt (the MM writes it; this runner never does)" 10
for f in $CK $GKK/gate_scale.py $GKK/gatek_read.py $GKK/roll_gatek.sh $K/x3_identity_check.py $K/x2x3_score_sample.sh $X2READ $GKK/nt_decide_rules.py \
         $SAMPLE $SAMPLE_INP $K1S0 ${K1S0%.csv}.counts.json $K1S1 ${K1S1%.csv}.counts.json $CI_PY; do
  pc_need "$f" ZZREFUSE_missing_input
done
[ -n "$BARS8" ] || refuse ZZREFUSE_no_navsim_bars8 "neither $GKK/navsim_bars8.py nor the tree copy exists" 11
if [ -s "$CK" ]; then [ "$(md5sum $CK | cut -c1-32)" = $A1_MD5_PREREG ] || refuse ZZREFUSE_ckpt_md5 "$CK != $A1_MD5_PREREG (PREREG sec. 2)" 12; fi
[ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 15 ] || refuse ZZREFUSE_disk_lt15G "" 12
pc_gpu_info
pc_do "mkdir -p $GKD/verdict"

# ---- 1. SMOKE ---------------------------------------------------------------------------------------------------------------------------
SM=$GKD/smoke20_tokens.json
if stage_done smoke; then echo "SKIP smoke"; else
  pc_do "$PY -c \"import json; t=sorted(json.load(open('$SAMPLE'))['tokens'])[:20]; json.dump({'tokens': t}, open('$SM','w'))\""
  pc_do "bash $GKK/roll_gatek.sh gkplain20 $CK R8_LEGAL plain $SM > $GKD/roll_gkplain20.out 2>&1"
  pc_assert_grep 'ZZGROLLED_gkplain20_R8_LEGAL' $GKD/roll_gkplain20.out ZZFAIL_smoke_roll_plain
  pc_do "bash $GKK/roll_gatek.sh gk1x20 $CK R8_LEGAL 1 $SM > $GKD/roll_gk1x20.out 2>&1"
  pc_assert_grep 'ZZGROLLED_gk1x20_R8_LEGAL' $GKD/roll_gk1x20.out ZZFAIL_smoke_roll_k1
  pc_do "bash $GKK/roll_gatek.sh gk2x20 $CK R8_LEGAL 2 $SM > $GKD/roll_gk2x20.out 2>&1"
  pc_assert_grep 'ZZGROLLED_gk2x20_R8_LEGAL' $GKD/roll_gk2x20.out ZZFAIL_smoke_roll_k2
  PL=$X23/sample/gkplain20/bridge/rows_R8_LEGAL.jsonl; R1=$X23/sample/gk1x20/bridge/rows_R8_LEGAL.jsonl; R2=$X23/sample/gk2x20/bridge/rows_R8_LEGAL.jsonl
  # G2: the wrapper at k = 1 is bit-identical to the plain roll, and the identity check itself goes RED on a perturbed row
  pc_do "$PY $K/x3_identity_check.py --new $R1 --banked $PL --tol 0 --out $GKD/GKID.json > $GKD/GKID.log 2>&1"
  pc_assert_grep 'ZZX3ID_PASS' $GKD/GKID.log ZZFAIL_gk_identity
  pc_emit ZZGKID_PASS
  pc_do "$PY $K/x3_identity_check.py --new $R1 --banked $PL --tol 0 --out $GKD/GKID_MUTATE.json --mutate > $GKD/GKID_mutate.log 2>&1; mrc=\$?; [ \$mrc = 3 ] || { echo ZZFAIL_gk_identity_mutation_arm_not_red; exit 3; }"
  pc_emit ZZGKID_MUTATE_RED
  # the knob is visible: k = 2 must NOT be bit-identical to the plain roll (exit 3, PASS false, max_abs_delta > 0)
  pc_do "$PY $K/x3_identity_check.py --new $R2 --banked $PL --tol 0 --out $GKD/GKID_VISIBLE.json > $GKD/GKID_visible.log 2>&1; vrc=\$?; [ \$vrc = 3 ] || { echo ZZFAIL_gk_k2_equals_plain_knob_invisible; exit 3; }"
  pc_emit ZZGKVISIBLE
  # G1 record check of the smoke records + G1-MUT (the 3-of-4 mutant of the REAL k = 2 record must FAIL)
  pc_do "$PY $GKK/gate_scale.py --check-record $X23/sample/gk1x20/bridge/gatek_record.json --gate-scale 1 --expect-layers 4 > $GKD/GKG1_k1.log 2>&1"
  pc_assert_grep '^ZZGKREC_PASS' $GKD/GKG1_k1.log ZZFAIL_gk_g1_k1
  pc_do "$PY $GKK/gate_scale.py --check-record $X23/sample/gk2x20/bridge/gatek_record.json --gate-scale 2 --expect-layers 4 > $GKD/GKG1_k2.log 2>&1"
  pc_assert_grep '^ZZGKREC_PASS' $GKD/GKG1_k2.log ZZFAIL_gk_g1_k2
  pc_emit ZZGKG1_PASS
  pc_do "$PY $GKK/gate_scale.py --check-record $X23/sample/gk2x20/bridge/gatek_record.json --gate-scale 2 --expect-layers 4 --mutate > $GKD/GKG1_mut.log 2>&1; grc=\$?; [ \$grc = 3 ] || { echo ZZFAIL_gk_g1mut_not_red; exit 3; }"
  pc_emit ZZGKG1MUT_RED
  stage_mark smoke
fi

# ---- 2. FULL rolls (GPU) ----------------------------------------------------------------------------------------------------------------
for S in 0p5:0.5 2:2 4:4; do
  tag=${S%%:*}; kv=${S#*:}
  if stage_done roll_$tag; then echo "SKIP roll_$tag"; continue; fi
  pc_do "bash $GKK/roll_gatek.sh gk$tag $CK R8_LEGAL,R8_LEGAL_s1 $kv > $GKD/roll_gk$tag.out 2>&1"
  for A in R8_LEGAL R8_LEGAL_s1; do pc_assert_grep "ZZGROLLED_gk${tag}_$A" $GKD/roll_gk$tag.out ZZFAIL_roll_${tag}_$A; done
  pc_assert_grep "ZZGKREC_PASS gk$tag" $GKD/roll_gk$tag.out ZZFAIL_g1_record_$tag
  stage_mark roll_$tag
done

# ---- 3. scoring (CPU): the selection-score path, unchanged; assert on counts.json, never on an rc ------------------------------------------
for S in 0p5 2 4; do
  if stage_done score_$S; then echo "SKIP score_$S"; continue; fi
  for A in R8_LEGAL R8_LEGAL_s1; do
    L=r8sel_gk${S}_$A
    pc_do "bash $K/x2x3_score_sample.sh gk$S $A > $GKD/score_gk${S}_$A.out 2>&1"
    pc_assert_grep "ZZSCORED_$L" $GKD/score_gk${S}_$A.out ZZFAIL_score_${S}_$A
    pc_assert_grep '"status": *"PASS"' $SC/$L/$L.counts.json ZZFAIL_counts_${S}_$A
    pc_emit "ZZSCORED_$L"
  done
  stage_mark score_$S
done

# ---- 4. read ------------------------------------------------------------------------------------------------------------------------------
RD="python3 $GKK/gatek_read.py --x2read $X2READ --gate-scale-py $GKK/gate_scale.py --inputs $SAMPLE_INP --sample $SAMPLE --bars8-path $BARS8 --ci-path $CI_PY \
 --k1-s0 $K1S0 --k1-s1 $K1S1 --g2-identity $GKD/GKID.json --g2-mutate $GKD/GKID_MUTATE.json --g2-visible $GKD/GKID_VISIBLE.json --out $GKD/verdict/GATEK_VERDICT.json"
for S in 0p5 2 4; do
  RD="$RD --k${S}-s0 $SC/r8sel_gk${S}_R8_LEGAL/r8sel_gk${S}_R8_LEGAL.csv --k${S}-s1 $SC/r8sel_gk${S}_R8_LEGAL_s1/r8sel_gk${S}_R8_LEGAL_s1.csv --rec-k${S} $X23/sample/gk${S}/bridge/gatek_record.json"
done
pc_do "env PYTHONPATH=$C/tree/taniteval:\${PYTHONPATH:-} $RD > $GKD/verdict/read.out 2>&1"
pc_assert_grep 'ZZGATEK ' $GKD/verdict/read.out ZZFAIL_read
pc_do "grep ZZGATEK $GKD/verdict/read.out"
pc_emit "ZZGATEK_ALL_DONE $(date -u +%FT%TZ)"
pc_end
