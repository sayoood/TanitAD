#!/bin/bash
# VDAC-TRK post-dump read driver (MM 2026-12-02). Runs the sequence `vdt_confirm.py cmd` prints (vdactrk/confirm/HANDOFF.md) with markers,
# plus the pre-registered CTRL-DET second pass (confirm/det/run_vdt_det.sh). CPU, except the DET pass (238 tokens on the GPU).
# Markers: F:/vdactrk_run/markers/POST_<step>.DONE | POST.FAILED.  Log: F:/vdactrk_run/POST.log (UTC).  Resumable: a re-run skips DONE steps.
# Order:
#   W1  CHAIN.DONE (exit 3 on CHAIN.FAILED) + HC40_ALL.DONE (exit 3 on HC40_*.FAILED) + logs/verify_dir.log ends "rc 0" (CTRL-PLAN, all 136 logs)
#   P0  tip export at $LANDED (8f0f5b81: the commit the VDAC tokens were minted on, so the whole experiment reads one commit) -> confirm/tip
#   P1  PROVISIONAL read (G0 supplied, CTRL-DET PENDING) -> $RUN/read_prov. An early look only; it is never passed to `confirm`.
#   W2  E:/Projects/TanitAD-artifacts/mm/seq/after_shuf_seq.DONE (the VAGT dump holds the GPU and ~7.6 GB commit; DET would be a second dump process)
#   P2  DET pass -> $RUN/nt_det.npz          P3  the verdict read (G0 + --dump2) -> $RUN/read; vdt_picks.npz content must equal read_prov's
#   P4  seams -> P5 SMOKE=50 family chain -> P6 full family chain -> P7 selq -> P8 confirm -> P9 vdt_read confirm -> $RUN/verdict
# Every python step runs under cgate (free-commit floor; rc 75 = floor not met within the wait -> log and wait again).
# DRY=1 (rehearsal of THIS file's lines, MM lesson CHAIN_FIX_20261202): no waits, markers/logs under vdactrk/post/dry; every python step runs
#   through the same cgate call with --help appended (proves interpreter, quoted script path, sub-command); bash steps get `bash -n`;
#   the tip export lists the archive (tar -t) instead of extracting; output-file checks are skipped.
source E:/Projects/TanitAD-artifacts/vdactrk/chain/vdt_env.sh
set -u
DRY=${DRY:-0}
L=$RUN/POST.log; M=$RUN/markers; LG=$RUN/logs
if [ "$DRY" = 1 ]; then D=E:/Projects/TanitAD-artifacts/vdactrk/post/dry; L=$D/POST.log; M=$D/markers; LG=$D/logs; mkdir -p "$M" "$LG"; fi
psay() { echo "[$(date -u +%FT%TZ)] POST $*" >> "$L"; }
die() { echo "$1 $(date -u +%FT%TZ)" > $M/POST.FAILED; psay "FAILED: $1"; exit 1; }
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
done_() { date -u +%FT%TZ > "$M/POST_$1.DONE"; psay "$1 DONE${2:+: $2}"; }
PYT=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
OUT=$RUN/confirm
CTIP=E:/Projects/TanitAD-artifacts/vdactrk/confirm/tip
VR="$PKG/raw/2026-11-28-vdactrk/vdt_read.py"                    # blob 539fdf0d = landed = build/b45 copy (checked 12-02)
VC=E:/Projects/TanitAD-artifacts/vdactrk/confirm/vdt_confirm.py   # blob 643743fd = landed copy (checked 12-02)
NT=E:/Projects/TanitAD-artifacts/scorer_gym_20261107/p5c_next/propscore
TRK=E:/Projects/TanitAD-artifacts/trkscore/work/trk_c1/trk_c1.npz
G0=E:/Projects/TanitAD-artifacts/vdactrk/confirm/det/g0trk_c1.json
FAMSH="$CTIP/$PKR/raw/2026-11-28-datascale/run_fam_chain_ds.sh"
DETSH=E:/Projects/TanitAD-artifacts/vdactrk/confirm/det/run_vdt_det.sh
[ -f $M/POST.FAILED ] && { psay "POST.FAILED present from an earlier run: inspect, move it aside, relaunch"; exit 1; }
psay "start pid $$ DRY=$DRY"

# ---- W1
if [ "$DRY" != 1 ]; then
  until [ -f $M/CHAIN.DONE ]; do [ -f $M/CHAIN.FAILED ] && { psay "CHAIN.FAILED present: not run"; exit 3; }; sleep 300; done
  until [ -f $M/HC40_ALL.DONE ]; do ls $M/HC40_*.FAILED > /dev/null 2>&1 && { psay "HC40 hook failed: $(ls $M | grep HC40 | tr '\n' ' ')"; exit 3; }; sleep 300; done
  [ "$(tail -1 $LG/verify_dir.log 2>/dev/null | tr -d '\r')" = "rc 0" ] || die "verify-dir did not end rc 0: $(tail -2 $LG/verify_dir.log 2>/dev/null | tr '\n' ' ' | cut -c1-200)"
  [ -f $RUN/nt.npz ] && [ -f $RUN/hc40_cal.json ] || die "nt.npz or hc40_cal.json missing"
fi
psay "W1 ok: chain + HC40 hook done, verify-dir rc 0"

# ---- P0 tip export
if [ ! -f $M/POST_TIP.DONE ]; then
  git -C $MIRROR cat-file -e "$LANDED^{commit}" || die "commit $LANDED not in the mirror"
  if [ "$DRY" = 1 ]; then
    n=$(git -C $MIRROR -c core.autocrlf=false archive $LANDED stack/tanitad taniteval "$PKR/eval" "$PKR/refe" "$PKR/raw/2026-11-12-instruments/fam_ci" "$PKR/raw/2026-11-28-datascale/run_fam_chain_ds.sh" \
      | tar -t --exclude=taniteval/results | grep -c 'run_fam_chain_ds.sh$') ; [ "$n" = 1 ] || die "archive does not list run_fam_chain_ds.sh (n=$n)"
    FAMSH=E:/Projects/TanitAD-artifacts/vdactrk/post/dry/run_fam_chain_ds.sh
    git -C $MIRROR show "$LANDED:$PKR/raw/2026-11-28-datascale/run_fam_chain_ds.sh" > "$FAMSH" || die "dry: cannot show the family chain"
  else
    [ -e "$CTIP" ] && [ -n "$(ls -A "$CTIP" 2>/dev/null)" ] && die "$CTIP exists and is not empty, with no POST_TIP.DONE: inspect it"
    mkdir -p "$CTIP"
    git -C $MIRROR -c core.autocrlf=false archive $LANDED stack/tanitad taniteval "$PKR/eval" "$PKR/refe" "$PKR/raw/2026-11-12-instruments/fam_ci" "$PKR/raw/2026-11-28-datascale/run_fam_chain_ds.sh" \
      | tar -x -C "$CTIP" --exclude=taniteval/results || die "tip export failed"
    echo $LANDED > "$CTIP/TIP_COMMIT"
    [ -f "$FAMSH" ] || die "family chain script missing from the export"
  fi
  done_ TIP "$LANDED"
fi
[ "$DRY" = 1 ] && FAMSH=E:/Projects/TanitAD-artifacts/vdactrk/post/dry/run_fam_chain_ds.sh

# ---- P1 provisional read
if [ ! -f $M/POST_READPROV.DONE ]; then
  gated 3500 $PYT "$VR" read --pk "$CTIP/$PKR" --dump $RUN/nt.npz --table "$NT/full_C1_s*of2.jsonl" --cal $RUN/hc40_cal.json --trk-npz $TRK --g0-json $G0 --out-dir $RUN/read_prov > $LG/read_prov.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "provisional read rc $rc: $(tail -2 $LG/read_prov.log | tr '\n' ' ' | cut -c1-300)"
  done_ READPROV "$(tail -1 $LG/read_prov.log | cut -c1-200)"
fi

# ---- W2 + P2 DET pass
[ "$DRY" = 1 ] || until [ -f E:/Projects/TanitAD-artifacts/mm/seq/after_shuf_seq.DONE ]; do sleep 300; done
if [ "$DRY" = 1 ]; then
  bash -n $DETSH || die "dry: DET script does not parse"
elif [ ! -f $M/DET.DONE ]; then
  [ -f $M/DET.FAILED ] && die "DET.FAILED present from an earlier run"
  psay "P2 DET pass start"
  bash $DETSH >> $LG/det_stdout.log 2>&1 < /dev/null
  rc=$?; [ $rc -eq 0 ] && [ -f $M/DET.DONE ] || die "DET pass rc $rc: $(tail -2 $RUN/DET.log | tr '\n' ' ' | cut -c1-300)"
  psay "P2 DET DONE"
fi

# ---- P3 the verdict read
if [ ! -f $M/POST_READ.DONE ]; then
  gated 3500 $PYT "$VR" read --pk "$CTIP/$PKR" --dump $RUN/nt.npz --table "$NT/full_C1_s*of2.jsonl" --cal $RUN/hc40_cal.json --trk-npz $TRK --g0-json $G0 --dump2 $RUN/nt_det.npz --out-dir $RUN/read > $LG/read.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "read rc $rc: $(tail -2 $LG/read.log | tr '\n' ' ' | cut -c1-300)"
  P1=$RUN/read/vdt_picks.npz; P2=$RUN/read_prov/vdt_picks.npz
  [ "$DRY" = 1 ] && { P1=F:/vdactrk_run/dump_nt/2021.05.25.14.16.10_veh-35_00083_00485.npz; P2=$P1; }   # a finished first-log dump, read only
  $PYT -I -c "
import sys, numpy as np
a, b = np.load(sys.argv[1], allow_pickle=False), np.load(sys.argv[2], allow_pickle=False)
ok = sorted(a.files) == sorted(b.files) and all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and a[k].tobytes() == b[k].tobytes() for k in a.files)
print('ZZPICKS_EQUAL' if ok else 'ZZPICKS_DIFFER', len(a.files)); sys.exit(0 if ok else 1)" "$P1" "$P2" >> $LG/read.log 2>&1 \
    || die "vdt_picks.npz content differs between the provisional and the verdict read (the read must be deterministic): $(tail -1 $LG/read.log | cut -c1-200)"
  done_ READ "$(tail -1 $LG/read.log | cut -c1-200)"
fi

# ---- P4 seams
if [ ! -f $M/POST_SEAMS.DONE ]; then
  gated 3500 $PYT $VC seams --picks $RUN/read/vdt_picks.npz --out $OUT > $LG/seams.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "seams rc $rc: $(tail -2 $LG/seams.log | tr '\n' ' ' | cut -c1-300)"
  done_ SEAMS
fi
A1=VTr
[ -f $OUT/seams/seams_info.json ] && grep -q '"vtr_absent": true' $OUT/seams/seams_info.json && A1=VT0
psay "family arms: VT $A1"

# ---- P5 + P6 family chains (one harness at a time; navsim-crun venv inside, <= 2 scoring processes)
if [ ! -f $M/POST_FAMSMOKE.DONE ]; then
  SMOKE=50 gated 5500 bash "$FAMSH" $OUT "$CTIP" VT $A1 > $LG/fam_smoke50.log 2>&1
  rc=$?; [ $rc -eq 0 ] && need $OUT/fam_smoke50/fam.DONE || die "SMOKE=50 family chain rc $rc: $(tail -2 $LG/fam_smoke50.log | tr '\n' ' ' | cut -c1-300)"
  done_ FAMSMOKE "$(grep -a ZZFAM_STEP $LG/fam_smoke50.log | tr '\n' ' ' | cut -c1-300)"
fi
if [ ! -f $M/POST_FAM.DONE ]; then
  [ "$DRY" != 1 ] && [ -f $OUT/fam/fam.FAILED ] && die "$OUT/fam/fam.FAILED present from an earlier run"
  gated 5500 bash "$FAMSH" $OUT "$CTIP" VT $A1 > $LG/fam.log 2>&1
  rc=$?; [ $rc -eq 0 ] && need $OUT/fam/fam.DONE || die "family chain rc $rc: $(tail -2 $LG/fam.log | tr '\n' ' ' | cut -c1-300)"
  done_ FAM "$(grep -a ZZFAM_STEP $LG/fam.log | tr '\n' ' ' | cut -c1-300)"
fi

# ---- P7 selq, P8 confirm
if [ ! -f $M/POST_SELQ.DONE ]; then
  gated 3500 $PYT $VC selq --dir $OUT --fam fam --tip "$CTIP" > $LG/selq.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "selq rc $rc: $(tail -2 $LG/selq.log | tr '\n' ' ' | cut -c1-300)"
  done_ SELQ
fi
if [ ! -f $M/POST_CONFIRM.DONE ]; then
  gated 3500 $PYT $VC confirm --dir $OUT --fam fam --tip "$CTIP" --out $OUT > $LG/confirm.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "confirm rc $rc: $(tail -2 $LG/confirm.log | tr '\n' ' ' | cut -c1-300)"
  for f in harness_vt.csv families_for_vdt.json; do need $OUT/$f || die "$OUT/$f missing (a .PARTIAL file is never passed on)"; done
  [ "$A1" = VTr ] && { need $OUT/harness_vtr.csv || die "$OUT/harness_vtr.csv missing"; }
  done_ CONFIRM
fi

# ---- P9 the verdict
if [ ! -f $M/POST_VERDICT.DONE ]; then
  VTR=(); [ "$A1" = VTr ] && VTR=(--csv-vtr $OUT/harness_vtr.csv)
  gated 3500 $PYT "$VR" confirm --read $RUN/read/READ_VDT.json --table "$NT/full_C1_s*of2.jsonl" --csv-vt $OUT/harness_vt.csv "${VTR[@]}" --families $OUT/families_for_vdt.json --out-dir $RUN/verdict > $LG/verdict.log 2>&1
  rc=$?; [ $rc -eq 0 ] || die "vdt_read confirm rc $rc: $(tail -2 $LG/verdict.log | tr '\n' ' ' | cut -c1-300)"
  done_ VERDICT "$(tail -1 $LG/verdict.log | cut -c1-200)"
fi
date -u +%FT%TZ > $M/POST.DONE
psay "POST DONE: verdict in $RUN/verdict (delete when verified: $CTIP, $OUT/fam/plans, $OUT/fam_smoke50/plans)"
