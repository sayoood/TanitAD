#!/bin/bash
# pod_scr_confirm.sh [--dry]  -- SCR-REWEIGHT stage C: the ONE navtest confirm read (PREREG_SCR_REWEIGHT.md sec. 7). MODELLED ON pod_r10_attr_nt.sh.
#   ONLY after stage A read PASS and the MM froze the weights. REFUSES without ALL of: the sealed card, the PI's go file $NTD/GO_SCRRW_CONFIRM.txt (the MM writes it;
#   this kit never does), the MM's pin file naming the frozen weights' sha256, and a stage-A verdict that says PASS.
#   1. SMOKE20 fan dump (navtest tokens, VALIDATION ONLY)                                  GPU
#   2. FULL fan dump, 12,146 tokens, arms R8_LEGAL + R8_LEGAL_s1, rank key blended        GPU   (~ the attribution read's GPU time, see RUNBOOK)
#   3. picks by the frozen weights -> pick seams (scr_core.py pick; refuses a weights file whose sha256 != the pin, and a dump whose e_blended pick != the dumped pick)   CPU
#   4. scoring: the pick seams AND the dump's own (blended) seams, r8nt_score.py -> thor_pool.py -> finalize -> counts asserts                                          CPU
#   NO read here: scr_core.py confirm-read runs on the dev box after a pull (it needs the banked attr CSVs; RUNBOOK_SCR.md).
# Launch: nohup setsid bash /workspace/r8ns/x2x3kit/pod_gpu_stage.sh pod_scr_confirm bash /workspace/r8ns/x2x3kit/scrrw/pod_scr_confirm.sh > $NTD/r10read/scr_reweight/pod_scr_confirm.out 2>&1 < /dev/null &
# DRY: `bash pod_scr_confirm.sh --dry` prints the refusals it would make: `ZZDRY_END would_refuse=<n>`; before the MM's go it MUST read >= 1 (the go file, the pin file).
# Markers: ZZREFUSE_<why> | ZZSROLLED_<tag>_<mode> | ZZSCRPICKED_s0/s1 | ZZSCORED_r8nt_sc_<name> | ZZFAIL_<stage> | ZZSCR_CONFIRM_ALL_DONE.
set -u
export R10_ARM=r10scr
RUNNER=pod_scr_confirm
. /workspace/r8ns/x2x3kit/r10/pod_common_r10attr.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
FHK=${FHK:-$PK/scrrw}; SCRD=$NTD/r10read/scr_reweight; X23=$SCRD; SD=$SCRD/stage; CH=21837; TAG=sc
R10_MD5_PIN=d82a1befde0d9ffe67092ed1aaefc850
SCR_GO=$NTD/GO_SCRRW_CONFIRM.txt                         # the PI's go for the navtest confirm; the MM writes it
CARD=$FHK/PREREG_SCR_REWEIGHT.md; CARDSHA=$FHK/PREREG_SCR_REWEIGHT.sha256.txt
WPIN=$FHK/SCR_CONFIRM_PIN.txt                            # the MM writes: <sha256 of weights_frozen.json>  (a card amendment records the same value before any navtest token)
WFILE=$FHK/weights_frozen.json; A_VERDICT=$FHK/SCR_FIT_VERDICT.json
CK=$R10RUN/ckpt_ema_$CH.pt; MD5L=$K/r10_md5_r10scr.txt
BRIDGE_PY=$C/tree/taniteval/taniteval/bench/navsim/bridge.py
echo "pod_scr_confirm start $(date -u +%FT%TZ) host=$(hostname) dry=$DRY"
pc_shim
[ -s "$CARDSHA" ] && [ "$(sha256sum "$CARD" 2>/dev/null | cut -c1-8)" = "$(cut -c1-8 "$CARDSHA" 2>/dev/null)" ] || refuse ZZREFUSE_card_not_sealed "$CARD" 9
[ -s $SCR_GO ] || refuse ZZREFUSE_no_go "$SCR_GO (the PI's go for the ONE navtest confirm; the MM writes it; this runner never does)" 10
{ [ -s "$WPIN" ] && [ -s "$WFILE" ] && [ "$(sha256sum "$WFILE" | cut -c1-64)" = "$(tr -d ' \r\n' < "$WPIN" | cut -c1-64)" ]; } || refuse ZZREFUSE_weights_not_pinned "$WFILE sha256 must equal the value in $WPIN (MM-written, recorded in a card amendment before any navtest token)" 10
grep -qE '"outcome": *"PASS"' "$A_VERDICT" 2>/dev/null || refuse ZZREFUSE_stage_a_not_pass "$A_VERDICT must read outcome PASS (the navtest is not opened on a NULL / ADVERSE fit)" 10
[ "${TANITAD_R10_EVAL_RANK:-}" = blended ] || refuse ZZREFUSE_eval_rank_not_blended "" 10
for f in $CK $MD5L $FHK/fan_dump_scr.py $FHK/scr_core.py $FHK/roll_scr_nt.sh $BRIDGE_PY $NT_INP $PREP/G1_CHECK.json; do pc_need "$f" ZZREFUSE_missing_input; done
if [ -s "$CK" ]; then [ "$(md5sum $CK | cut -c1-32)" = "$R10_MD5_PIN" ] || refuse ZZREFUSE_ckpt_md5 "$CK != $R10_MD5_PIN" 12; fi
for f in $NTD/r10read/r10scr_attr/navtest/ra/scores_navtest/r8nt_ra_R8_LEGAL/r8nt_ra_R8_LEGAL.csv $NTD/r10read/r10scr_attr/navtest/ra/scores_navtest/r8nt_ra_R8_LEGAL_s1/r8nt_ra_R8_LEGAL_s1.csv; do
  pc_need "$f" ZZREFUSE_missing_banked_attr_scores            # the comparator: the banked attribution read's per-token scores (84.1148 / 84.0838)
done
{ grep -qE '"verdict": *"PASS"' $NTD/r10read/r10scr_attr/r10_reach_attr.json 2>/dev/null && grep -qE '"verdict": *"PASS"' $NTD/r10read/r10scr_attr/eq_a1xc/EQ_A1XC.json 2>/dev/null; } \
  || refuse ZZREFUSE_attr_records_not_pass "$NTD/r10read/r10scr_attr" 10
[ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 15 ] || refuse ZZREFUSE_disk_lt15G "" 12
pc_gpu_info; pc_do "mkdir -p $SD $SCRD/navtest"
WSHA=$(sha256sum "$WFILE" 2>/dev/null | cut -c1-64)

# ---- 1-2. dumps (GPU) -----------------------------------------------------------------------------------------------------------------------
if stage_done smoke; then echo "SKIP smoke"; else
  pc_do "bash $FHK/roll_scr_nt.sh $TAG $CK $R10_MD5_PIN none SMOKE20 > $SCRD/nt_${TAG}_SMOKE20.out 2>&1"
  pc_assert_grep "ZZNAVTESTDONE_$TAG" $SCRD/nt_${TAG}_SMOKE20.out ZZFAIL_smoke_dump
  pc_do "$PY $FHK/scr_core.py dump-check --fan $SCRD/navtest/${TAG}_SMOKE20/bridge_navtest/fan_R8_LEGAL.npz > $SCRD/dump_check_nt20.out 2>&1"
  pc_assert_grep 'ZZSCRDUMPCHECK .*"pass": true' $SCRD/dump_check_nt20.out ZZFAIL_dump_check
  pc_emit "ZZSROLLED_${TAG}_SMOKE20"; stage_mark smoke
fi
if stage_done full; then echo "SKIP full"; else
  pc_do "bash $FHK/roll_scr_nt.sh $TAG $CK $R10_MD5_PIN none FULL > $SCRD/nt_${TAG}_FULL.out 2>&1"
  pc_assert_grep "ZZNAVTESTDONE_$TAG" $SCRD/nt_${TAG}_FULL.out ZZFAIL_full_dump
  pc_emit "ZZSROLLED_${TAG}_FULL"; stage_mark full
fi
RB=$SCRD/navtest/$TAG/bridge_navtest

# ---- 3. picks (CPU) -------------------------------------------------------------------------------------------------------------------------
for S in s0:R8_LEGAL s1:R8_LEGAL_s1; do
  sd=${S%%:*}; arm=${S#*:}
  if stage_done pick_$sd; then echo "SKIP pick_$sd"; continue; fi
  pc_do "$PY $FHK/scr_core.py pick --fan $RB/fan_$arm.npz --seam $RB/seam_$arm.npz --weights $WFILE --weights-sha256 $WSHA --go-file $SCR_GO --bridge-py $BRIDGE_PY --out-seam $SCRD/navtest/pick_$arm.npz > $SCRD/pick_$sd.out 2>&1"
  pc_assert_grep 'ZZSCRPICK n=12146 ' $SCRD/pick_$sd.out ZZFAIL_pick_$sd
  pc_emit ZZSCRPICKED_$sd; stage_mark pick_$sd
done

# ---- 4. scoring (the pick seams AND the dump's own seams: the identity control reads own == the banked attr scores) ------------------------------
pc_score_all "scrnt|sc|SCRPICK_R8_LEGAL=$SCRD/navtest/pick_R8_LEGAL.npz|SCRPICK_R8_LEGAL_s1=$SCRD/navtest/pick_R8_LEGAL_s1.npz|SCROWN_R8_LEGAL=$RB/seam_R8_LEGAL.npz|SCROWN_R8_LEGAL_s1=$RB/seam_R8_LEGAL_s1.npz"
pc_emit "ZZSCR_CONFIRM_ALL_DONE $(date -u +%FT%TZ)"
pc_end
