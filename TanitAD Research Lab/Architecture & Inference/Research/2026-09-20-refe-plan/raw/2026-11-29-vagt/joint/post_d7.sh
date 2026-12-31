#!/bin/bash
# D7 (= VT o VA, VDAC-TRK composed with VAGT) driver (MM 2026-12-02). Runs vagt/joint/HANDOFF.md steps 2-4 and `d7_final.py cmd` with markers.
# Markers: F:/vagt_run/joint/markers/<step>.DONE | D7.FAILED.  Log: F:/vagt_run/joint/D7.log (UTC).  Resumable: a re-run skips DONE steps.
# Order:
#   W1  VT: F:/vdactrk_run/markers/HC40_ALL.DONE (hc40.npz + hc40_cal.json);  VA: F:/vagt_run/read/markers/PHASE1.DONE + F:/vagt_run/read/CALIB_REGISTERED
#   C1  calib_d7.py -> $RUN/CALIB_D7.json (+ .sha256) -> markers/D7CAL.DONE holds the sha
#   W2  the MM registers that sha in GOALS_AND_CLAIMS row H-VTVA-TRK-1, THEN writes it (only) into $RUN/CALIB_D7_REGISTERED; a mismatch refuses (exit 6)
#   W3  VT navtest dump (F:/vdactrk_run/markers/CHAIN.DONE, nt.npz) + VA navtest bits (F:/vagt_run/read/markers/bits_navtest_0.DONE)
#   R   joint_read.py read (D7 controls from the B-J1 real-data run) -> $OUT/read/READ_JOINT.json + joint_picks.npz   <- the PDMS point estimate
#   W4  ONE harness at a time: the VDAC post driver ended (POST.DONE or POST.FAILED) and its tip export exists (POST_TIP.DONE)
#   H   seams -> SMOKE=50 + full family chain -> selq -> confirm (harness_vt.csv = J's seam rows) -> d7_final finalize -> $OUT/READ_D7_FINAL.json
# Every python step runs under cgate (rc 75 = wait again). DRY=1: no waits, markers/logs under vagt/joint/dry, python steps get --help, bash steps bash -n.
set -u
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
DRY=${DRY:-0}
RUN=F:/vagt_run/joint; OUT=$RUN/final
M=$RUN/markers; LG=$RUN/logs; L=$RUN/D7.log
if [ "$DRY" = 1 ]; then D=E:/Projects/TanitAD-artifacts/vagt/joint/dry; M=$D/markers; LG=$D/logs; L=$D/D7.log; fi
mkdir -p "$M" "$LG" "$OUT"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
psay() { echo "[$(date -u +%FT%TZ)] D7 $*" >> "$L"; }
die() { echo "$1 $(date -u +%FT%TZ)" > "$M/D7.FAILED"; psay "FAILED: $1"; exit 1; }
CGP=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe
CGS=E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py
gated() {   # gated <floor_mb> <cmd...>
  local floor=$1 rc; shift
  if [ "$DRY" = 1 ]; then
    if [ "$1" = bash ]; then bash -n "$2"; return $?; fi
    "$CGP" -I "$CGS" 0 60 -- "$@" --help > /dev/null; return $?
  fi
  while :; do "$CGP" -I "$CGS" "$floor" 3600 -- "$@"; rc=$?; [ $rc -ne 75 ] && return $rc; psay "cgate $floor MB not met within 1 h; waiting again"; done
}
need() { [ "$DRY" = 1 ] || [ -f "$1" ]; }
done_() { echo "${2:-$(date -u +%FT%TZ)}" > "$M/$1.DONE"; psay "$1 DONE${2:+: $2}"; }
waitf() { [ "$DRY" = 1 ] && return 0; local f; while :; do local ok=1; for f in "$@"; do [ -f "$f" ] || ok=0; done; [ $ok = 1 ] && return 0; [ -f "$RUN/STOP" ] && { psay "STOP file: ending"; exit 0; }; sleep 300; done; }
PYE=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe     # calib_d7 / joint_read: the interpreter their B-J1 tests ran under (HANDOFF.md)
PYT=C:/Users/Admin/venvs/tanitad/Scripts/python.exe          # vdt_confirm / d7_final: as `d7_final.py cmd` prints
J=E:/Projects/TanitAD-artifacts/vagt/joint
VC=E:/Projects/TanitAD-artifacts/vdactrk/confirm/vdt_confirm.py
CTIP=E:/Projects/TanitAD-artifacts/vdactrk/confirm/tip
PKR="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
FAMSH="$CTIP/$PKR/raw/2026-11-28-datascale/run_fam_chain_ds.sh"
VT=F:/vdactrk_run; VA=F:/vagt_run/read
CTL=$J/logs/CONTROLS_real_after_d7fix.json                  # B-J1 real-data controls (test_controls, after the d7fix)
[ -f "$M/D7.FAILED" ] && { psay "D7.FAILED present from an earlier run: inspect, move it aside, relaunch"; exit 1; }
psay "start pid $$ DRY=$DRY"

# ---- W1 + C1 the D7 calibration (HC40)
waitf $VT/markers/HC40_ALL.DONE $VA/markers/PHASE1.DONE $VA/CALIB_REGISTERED
if [ ! -f "$M/D7CAL.DONE" ]; then
  gated 3500 $PYE -I $J/calib_d7.py --vt-cal $VT/hc40_cal.json --vt-hc40 $VT/hc40.npz --va-calib $VA/CALIB.json --va-bits-hc40 $VA/bits_hc40 --out $RUN/CALIB_D7.json > $LG/calib_d7.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "calib_d7 rc $rc: $(tail -2 $LG/calib_d7.log | tr '\n' ' ' | cut -c1-300)"
  if [ "$DRY" = 1 ]; then SHA=dry; else
    need $RUN/CALIB_D7.json || die "CALIB_D7.json missing"
    SHA=$(sha256sum $RUN/CALIB_D7.json | cut -d' ' -f1); [ "$SHA" = "$(cut -d' ' -f1 < $RUN/CALIB_D7.sha256)" ] || die "CALIB_D7.sha256 sidecar != sha256 of CALIB_D7.json"
  fi
  done_ D7CAL "$SHA"
  psay "CALIB_D7 sha256 = $SHA -> MM: register it in H-VTVA-TRK-1, then write it (only) into $RUN/CALIB_D7_REGISTERED. $(grep -a ZZCALIB_D7 $LG/calib_d7.log | cut -c1-300)"
fi
SHA=$(cat "$M/D7CAL.DONE")

# ---- W2 registration, W3 navtest inputs
waitf $RUN/CALIB_D7_REGISTERED
if [ "$DRY" != 1 ]; then
  GOT=$(tr -d ' \r\n\t' < $RUN/CALIB_D7_REGISTERED)
  [ "$GOT" = "$SHA" ] || { psay "REFUSED: CALIB_D7_REGISTERED ($GOT) != CALIB_D7 sha256 ($SHA)"; exit 6; }
  psay "CALIB_D7_REGISTERED matches $SHA"
fi
waitf $VT/markers/CHAIN.DONE $VT/nt.npz $VA/markers/bits_navtest_0.DONE

# ---- R the joint read
if [ ! -f "$M/JREAD.DONE" ]; then
  psay "controls file $CTL sha256 $(sha256sum $CTL | cut -c1-16)"
  gated 3500 $PYE -I $J/joint_read.py read --calib-d7 $RUN/CALIB_D7.json --calib-d7-sha256 $SHA --vt-cal $VT/hc40_cal.json --va-calib $VA/CALIB.json \
      --vt-nt $VT/nt.npz --va-bits $VA/bits_navtest --out $OUT/read --controls $CTL > $LG/joint_read.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "joint_read rc $rc: $(tail -2 $LG/joint_read.log | tr '\n' ' ' | cut -c1-300)"
  need $OUT/read/READ_JOINT.json && need $OUT/read/joint_picks.npz || die "READ_JOINT.json or joint_picks.npz missing"
  done_ JREAD
fi

# ---- W4 one harness at a time; the shared tip export comes from the VDAC post driver
if [ "$DRY" != 1 ]; then
  until [ -f $VT/markers/POST.DONE ] || [ -f $VT/markers/POST.FAILED ]; do sleep 300; done
  [ -f $VT/markers/POST_TIP.DONE ] && [ -f "$FAMSH" ] || die "the tip export ($CTIP) is missing: the VDAC post driver did not make it"
else
  FAMSH=E:/Projects/TanitAD-artifacts/vdactrk/post/dry/run_fam_chain_ds.sh
fi

# ---- H seams -> family chains -> selq -> confirm -> finalize
if [ ! -f "$M/SEAMS.DONE" ]; then
  gated 3500 $PYT $VC seams --picks $OUT/read/joint_picks.npz --out $OUT > $LG/seams.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "seams rc $rc: $(tail -2 $LG/seams.log | tr '\n' ' ' | cut -c1-300)"
  done_ SEAMS
fi
A1=VTr
[ -f $OUT/seams/seams_info.json ] && grep -q '"vtr_absent": true' $OUT/seams/seams_info.json && A1=VT0
psay "family arms: VT(=J) $A1"
if [ ! -f "$M/FAMSMOKE.DONE" ]; then
  SMOKE=50 gated 5500 bash "$FAMSH" $OUT "$CTIP" VT $A1 > $LG/fam_smoke50.log 2>&1
  rc=$?; [ $rc -eq 0 ] && need $OUT/fam_smoke50/fam.DONE || die "SMOKE=50 family chain rc $rc: $(tail -2 $LG/fam_smoke50.log | tr '\n' ' ' | cut -c1-300)"
  done_ FAMSMOKE
fi
if [ ! -f "$M/FAM.DONE" ]; then
  [ "$DRY" != 1 ] && [ -f $OUT/fam/fam.FAILED ] && die "$OUT/fam/fam.FAILED present from an earlier run"
  gated 5500 bash "$FAMSH" $OUT "$CTIP" VT $A1 > $LG/fam.log 2>&1
  rc=$?; [ $rc -eq 0 ] && need $OUT/fam/fam.DONE || die "family chain rc $rc: $(tail -2 $LG/fam.log | tr '\n' ' ' | cut -c1-300)"
  done_ FAM
fi
if [ ! -f "$M/SELQ.DONE" ]; then
  gated 3500 $PYT $VC selq --dir $OUT --fam fam --tip "$CTIP" > $LG/selq.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "selq rc $rc: $(tail -2 $LG/selq.log | tr '\n' ' ' | cut -c1-300)"
  done_ SELQ
fi
if [ ! -f "$M/CONFIRM.DONE" ]; then
  gated 3500 $PYT $VC confirm --dir $OUT --fam fam --tip "$CTIP" --out $OUT > $LG/confirm.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "confirm rc $rc: $(tail -2 $LG/confirm.log | tr '\n' ' ' | cut -c1-300)"
  need $OUT/harness_vt.csv || die "$OUT/harness_vt.csv missing (a .PARTIAL file is never passed on)"
  done_ CONFIRM
fi
if [ ! -f "$M/FINAL.DONE" ]; then
  gated 3500 $PYT $J/d7_final.py finalize --read $OUT/read/READ_JOINT.json --csv $OUT/harness_vt.csv --fam-dir $OUT/fam --tip "$CTIP" --out $OUT/READ_D7_FINAL.json > $LG/final.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "d7_final rc $rc: $(tail -2 $LG/final.log | tr '\n' ' ' | cut -c1-300)"
  done_ FINAL "$(tail -1 $LG/final.log | cut -c1-200)"
fi
date -u +%FT%TZ > "$M/D7.DONE"
psay "D7 DONE: $OUT/READ_D7_FINAL.json (delete when verified: $OUT/fam/plans, $OUT/fam_smoke50/plans)"
