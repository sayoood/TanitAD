#!/bin/bash
# VAGT final-read driver (MM 2026-12-02). Turns the VAGT read's picks into the VAGT arm's FINAL read: vagt/confirm/HANDOFF.md + vagt_confirm.py cmd_text() steps 1-4, with markers.
# Markers: F:/vagt_run/post/markers/POST_<step>.DONE | POST_VAGT.DONE | POST_VAGT.FAILED.  Log: F:/vagt_run/post/POST_VAGT.log (UTC).  Resumable: a re-run skips DONE steps.
# Order:
#   W0  F:/vagt_fcst_run/inputs/HOLD (content "post_vagt <pid> <utc>") brakes the forecast training wrapper while this harness runs. Removed ONLY when POST_VAGT.DONE is written; on any failure it stays (the MM decides).
#   W1  read ALL.DONE + VDAC POST_TIP.DONE (the shared tip export) + (D7.DONE or D7.FAILED: one harness at a time); refuse if any read/markers/*.FAILED. The tip commit is asserted == 8f0f5b81 (post_vdac's LANDED).
#   P1 seams -> P2 SMOKE=50 family chain (VA VAr) -> P3 selq --smoke -> P4 full family chain -> P5 selq -> P6 confirm -> P7 merge --external -> P8 the read re-run -> F:/vagt_run/read_final (read/READ.json is NEVER overwritten)
# Every python/bash step runs under cgate (3500 MB; family chains 5500 MB; rc 75 = floor not met, nothing ran -> wait again).
# DRY=1: no waits; HOLD, markers, logs and every output root under vagt/post/dry; reads the fixture read dir; python steps run `--help` through the same gated call, bash steps `bash -n`; never writes F:.
set -u
DRY=${DRY:-0}
ART=E:/Projects/TanitAD-artifacts
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
LANDED=8f0f5b81940c30e020c3a70e3fb1be6efe92cec2     # = vdactrk/chain/vdt_env.sh LANDED; post_vdac.sh writes it to $CTIP/TIP_COMMIT
MIRROR=C:/Users/Admin/tanitad-push                  # read-only use
PKR="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
VROOT=F:/vagt_run
RD=$VROOT/read; RF=$VROOT/read_final; PD=$VROOT/post
HOLD=F:/vagt_fcst_run/inputs/HOLD
VDAC_TIP_DONE=F:/vdactrk_run/markers/POST_TIP.DONE
D7M=$VROOT/joint/markers
if [ "$DRY" = 1 ]; then
  D=$ART/vagt/post/dry; RD=$ART/vagt/readchain/work/fixture3/run/read; RF=$D/read_final; PD=$D; HOLD=$D/HOLD
fi
OUT=$RD/confirm; [ "$DRY" = 1 ] && OUT=$D/confirm
M=$PD/markers; LG=$PD/logs; L=$PD/POST_VAGT.log
mkdir -p "$M" "$LG"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
psay() { echo "[$(date -u +%FT%TZ)] POST_VAGT $*" >> "$L"; }
die() { echo "$1 $(date -u +%FT%TZ)" > "$M/POST_VAGT.FAILED"; psay "FAILED: $1 (HOLD left in place: $HOLD)"; exit 1; }
CGP=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe
CGS=$ART/mm/commitlog/cgate.py
gated() {   # gated <floor_mb> <cmd...>
  local floor=$1 rc; shift
  if [ "$DRY" = 1 ]; then
    if [ "$1" = bash ]; then bash -n "$2"; return $?; fi
    "$CGP" -I "$CGS" 0 60 -- "$@" --help > /dev/null; return $?
  fi
  while :; do "$CGP" -I "$CGS" "$floor" 3600 -- "$@"; rc=$?; [ $rc -ne 75 ] && return $rc; psay "cgate $floor MB not met within 1 h; waiting again"; done
}
need() { [ "$DRY" = 1 ] || [ -f "$1" ]; }
done_() { date -u +%FT%TZ > "$M/POST_$1.DONE"; psay "$1 DONE${2:+: $2}"; }
PYT=C:/Users/Admin/venvs/tanitad/Scripts/python.exe             # vagt_confirm: as cmd_text prints
PYN=C:/Users/Admin/navsim-crun/venv/Scripts/python.exe          # the read driver's interpreter (readchain/run_vagt_read.sh)
VC=$ART/vagt/confirm/vagt_confirm.py
DRV=$ART/vagt/read/vagt_check_run.py
MRG=$ART/vagt/post/merge_external.py
CTIP=$ART/vdactrk/confirm/tip
FAMSH="$CTIP/$PKR/raw/2026-11-28-datascale/run_fam_chain_ds.sh"
[ -f "$M/POST_VAGT.FAILED" ] && { psay "POST_VAGT.FAILED present from an earlier run: inspect, move it aside, relaunch"; exit 1; }
psay "start pid $$ DRY=$DRY"

# ---- W0 the forecast brake
if [ ! -f "$HOLD" ]; then mkdir -p "$(dirname "$HOLD")"; echo "post_vagt $$ $(date -u +%FT%TZ)" > "$HOLD"; psay "W0 HOLD created: $HOLD"; else psay "W0 HOLD already present: $HOLD"; fi

# ---- W1
# MM 12-02: quality.FAILED is SOFT (card sec 6: reported-not-deciding; run_vagt_read.sh writes ALL.DONE, then exits 9): it is not a refusal
hardfail() { ls $RD/markers/*.FAILED 2> /dev/null | grep -v '/quality.FAILED$' | grep -q .; }
if [ "$DRY" != 1 ]; then
  until [ -f $RD/markers/ALL.DONE ] && [ -f $VDAC_TIP_DONE ] && { [ -f $D7M/D7.DONE ] || [ -f $D7M/D7.FAILED ]; }; do
    hardfail && break
    sleep 300
  done
fi
hardfail && die "refused: read FAILED marker(s): $(ls $RD/markers | grep FAILED | grep -v '^quality.FAILED$' | tr '\n' ' ')"
[ -f $RD/markers/quality.FAILED ] && psay "NOTE: read quality.FAILED present: quality is reported-not-deciding (card sec 6), the read is complete; not a refusal"
[ -f $RD/markers/ALL.DONE ] || die "read ALL.DONE missing"
if [ "$DRY" = 1 ]; then
  git -C $MIRROR cat-file -e "$LANDED^{commit}" || die "dry: commit $LANDED not in the mirror"
  FAMSH=$ART/vagt/post/dry/run_fam_chain_ds.sh
  git -C $MIRROR show "$LANDED:$PKR/raw/2026-11-28-datascale/run_fam_chain_ds.sh" > "$FAMSH" || die "dry: cannot show the family chain"
else
  [ "$(tr -d ' \r\n\t' < "$CTIP/TIP_COMMIT" 2>/dev/null)" = "$LANDED" ] || die "tip $CTIP/TIP_COMMIT is not $LANDED (the shared tip must be the one VDAC and D7 read)"
  [ -f "$FAMSH" ] || die "family chain script missing from the tip"
fi
SHA=$(tr -d ' \r\n\t' < $RD/markers/CALIB.DONE)
[ "$SHA" = "$(sha256sum $RD/CALIB.json | cut -d' ' -f1)" ] || die "CALIB.DONE ($SHA) != sha256 of $RD/CALIB.json"
psay "W1 ok: read ALL.DONE, VDAC tip, D7 ended; tip $LANDED; CALIB sha256 $SHA"

# ---- P1 seams
if [ ! -f $M/POST_SEAMS.DONE ]; then
  gated 3500 $PYT $VC seams --picks $RD/picks_navtest.npz --out $OUT > $LG/seams.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "seams rc $rc: $(tail -2 $LG/seams.log | tr '\n' ' ' | cut -c1-300)"
  done_ SEAMS
fi

# ---- P2..P5 family chains (one harness at a time; navsim-crun venv inside), selq
if [ ! -f $M/POST_FAMSMOKE.DONE ]; then
  SMOKE=50 gated 5500 bash "$FAMSH" $OUT "$CTIP" VA VAr > $LG/fam_smoke50.log 2>&1
  rc=$?; [ $rc -eq 0 ] && need $OUT/fam_smoke50/fam.DONE || die "SMOKE=50 family chain rc $rc: $(tail -2 $LG/fam_smoke50.log | tr '\n' ' ' | cut -c1-300)"
  done_ FAMSMOKE "$(grep -a ZZFAM_STEP $LG/fam_smoke50.log | tr '\n' ' ' | cut -c1-300)"
fi
if [ ! -f $M/POST_SELQSMOKE.DONE ]; then
  gated 3500 $PYT $VC selq --dir $OUT --fam fam_smoke50 --tip "$CTIP" --smoke > $LG/selq_smoke.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "selq --smoke rc $rc: $(tail -2 $LG/selq_smoke.log | tr '\n' ' ' | cut -c1-300)"
  done_ SELQSMOKE
fi
if [ ! -f $M/POST_FAM.DONE ]; then
  [ "$DRY" != 1 ] && [ -f $OUT/fam/fam.FAILED ] && die "$OUT/fam/fam.FAILED present from an earlier run"
  gated 5500 bash "$FAMSH" $OUT "$CTIP" VA VAr > $LG/fam.log 2>&1
  rc=$?; [ $rc -eq 0 ] && need $OUT/fam/fam.DONE || die "family chain rc $rc: $(tail -2 $LG/fam.log | tr '\n' ' ' | cut -c1-300)"
  done_ FAM "$(grep -a ZZFAM_STEP $LG/fam.log | tr '\n' ' ' | cut -c1-300)"
fi
if [ ! -f $M/POST_SELQ.DONE ]; then
  gated 3500 $PYT $VC selq --dir $OUT --fam fam --tip "$CTIP" > $LG/selq.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "selq rc $rc: $(tail -2 $LG/selq.log | tr '\n' ' ' | cut -c1-300)"
  done_ SELQ
fi

# ---- P6 confirm
if [ ! -f $M/POST_CONFIRM.DONE ]; then
  gated 3500 $PYT $VC confirm --dir $OUT --fam fam --tip "$CTIP" --out $OUT > $LG/confirm.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "confirm rc $rc: $(tail -2 $LG/confirm.log | tr '\n' ' ' | cut -c1-300)"
  for f in CONFIRM.json external_ctrl_t.json families_for_read.json; do need $OUT/$f || die "$OUT/$f missing"; done
  done_ CONFIRM
fi

# ---- P7 merge the --external (flat {name: PASS|FAIL}; sha256s of both inputs go to EXTERNAL_MERGED.json.provenance.json)
if [ ! -f $M/POST_MERGE.DONE ]; then
  gated 3500 $PYT $MRG --a $RD/EXTERNAL.json --b $OUT/external_ctrl_t.json --out $RF/EXTERNAL_MERGED.json > $LG/merge.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "merge_external rc $rc: $(tail -2 $LG/merge.log | tr '\n' ' ' | cut -c1-300)"
  done_ MERGE "$(grep -a ZZMERGE_EXTERNAL $LG/merge.log | cut -c1-300)"
fi

# ---- P8 the read re-run: the read chain's EXACT args (run_vagt_read.sh l.158; READ_X is empty in a real launch) + --external <merged> --families; env as the chain exports it.
#      NEW dir; $RD/READ.json is untouched. (cgate wraps the read directly, as in post_vdac; the chain's commit_probe wrapper is not needed for a re-read.)
if [ ! -f $M/POST_READFINAL.DONE ]; then
  [ "$DRY" != 1 ] && [ -e $RF/READ.json ] && die "$RF/READ.json exists with no POST_READFINAL.DONE: inspect"
  MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' OMP_NUM_THREADS=4 VAGT_HC40_MC="F:/vagt_run/hc40_mc/cache" \
  PYTHONPATH="F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896;C:/Users/Admin/navsim-crun/nuplan-devkit" \
  gated 5500 $PYN $DRV read --bits $RD/bits_navtest --calib $RD/CALIB.json --calib-sha256 $SHA --controls $RD/CONTROLS.json \
      --external $RF/EXTERNAL_MERGED.json --families $OUT/families_for_read.json --out $RF/READ.json > $LG/read_final.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "read_final rc $rc: $(tail -2 $LG/read_final.log | tr '\n' ' ' | cut -c1-300)"
  need $RF/READ.json || die "$RF/READ.json missing"
  done_ READFINAL
fi

date -u +%FT%TZ > $M/POST_VAGT.DONE
rm -f "$HOLD"                                  # literal path; only here, on success
if [ "$DRY" = 1 ]; then OC="(DRY: not read)"; else OC=$(grep -a -A3 '"outcome"' $RF/READ.json | tr -d '\n ' | cut -c1-300); fi
psay "POST_VAGT DONE: $RF/READ.json; HOLD removed. outcome: $OC"
echo "POST_VAGT outcome: $OC"
psay "cleanup candidates when verified: $OUT/fam/plans, $OUT/fam_smoke50/plans (the shared tip $CTIP belongs to VDAC/D7: do not delete)"
