#!/bin/bash
# B1b detached chain: (1) wait for the OpenScene-metadata stream (F:/vdactrk_meta/meta2.rc), (2) build + prove the 564-log frame index, (3) pin its sha256 into vdt_gate.py,
# (4) re-run the B1 verification suite on a CLEAN tip export (a2dea1ea) + the B1 overlay, one file at a time, each gated on >= 5.5 GB free commit.
# Interpreters: test_vdt.py needs cv2 (the tanitad venv has none) -> driverl-eval; every other file -> the tanitad venv (the one DATA-SCALE's G-SUITE ran green on).
# Output: F:/vdactrk_meta/suite/logs/<file>.log + .rc, chain.log, and F:/vdactrk_meta/suite/logs/DONE (one line per file: rc + the file's own summary line) at the very end.
export PATH=/usr/bin:/mingw64/bin:$PATH
M=F:/vdactrk_meta
S=$M/suite
W=$S/w/refe
L=$S/logs
T=$S/tmp
B1=E:/Projects/TanitAD-artifacts/vdactrk/build/b1/refe
B2=E:/Projects/TanitAD-artifacts/vdactrk/build/b23/raw/2026-11-28-vdactrk
B45=E:/Projects/TanitAD-artifacts/vdactrk/build/b45/raw/2026-11-28-vdactrk
PYT=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
PYE=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe
mkdir -p "$L" "$T"
export TEMP="$(cygpath -w $T)" TMP="$(cygpath -w $T)" TMPDIR="$T" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 MSYS_NO_PATHCONV=1
say() { echo "[$(date +%H:%M:%S)] $*" >> "$L/chain.log"; }
free_mb() { powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1KB,0)" < /dev/null | tr -d '\r\n ,.'; }
wait_commit() {            # >= 5.5 GB free commit (box rule): WAIT, never run below it
  while true; do
    f=$(free_mb)
    if [ -n "$f" ] && [ "$f" -ge 5632 ] 2>/dev/null; then say "commit free ${f} MB: go ($1)"; return 0; fi
    say "commit free ${f} MB < 5632: waiting ($1)"; sleep 30
  done
}
finish() { ( cd "$L" && for r in *.rc; do echo "$r $(cat "$r")  | $(tail -n 3 "${r%.rc}.log" | tr '\n' ' ' | cut -c1-300)"; done ) > "$L/DONE.tmp"; mv "$L/DONE.tmp" "$L/DONE"; }

# ---- (1) wait for the metadata stream
say "waiting for $M/meta2.rc"
until [ -f $M/meta2.rc ]; do sleep 20; done
say "meta2.rc = $(cat $M/meta2.rc)"
if [ "$(cat $M/meta2.rc)" != "rc 0" ]; then say "metadata stream did not finish clean: no index, no suite"; echo "metadata stream rc $(cat $M/meta2.rc)" > $L/FAILED_STREAM; exit 3; fi

# ---- (2) build the index + parity
wait_commit index
"$PYT" "$B1/build_frame_index.py" --logs $M/logs564.txt --meta-dir F:/vdactrk_frames/_fetch/meta --meta-dir $M/meta --out $M/frame_index_564.json --report $M/FRAME_INDEX_REPORT.json > $M/build_index.log 2>&1
echo $? > $M/build_index.rc
say "build_frame_index rc $(cat $M/build_index.rc)"
if [ "$(cat $M/build_index.rc)" != "0" ]; then say "index build/parity FAILED: no pin, no suite"; exit 4; fi
SHA=$(sha256sum $M/frame_index_564.json | cut -c1-64)
echo "$SHA  frame_index_564.json" > $M/frame_index_564.sha256
say "index sha256 $SHA"

# ---- (3) pin it (the build copy and the suite's work copy)
for d in "$B1" "$W"; do sed -i "s/@@FRAME_INDEX_SHA256@@/$SHA/" "$d/vdt_gate.py"; done
grep -c "$SHA" "$B1/vdt_gate.py" "$W/vdt_gate.py" >> "$L/chain.log"
cp "$B1"/*.py "$W"/        # the overlay again (the pinned vdt_gate.py, any later edit)

# ---- (4) the suite
run_one() {                # run_one <interpreter> <file> [args]
  py="$1"; f="$2"; shift 2
  wait_commit "$f"
  say "START $f $*"
  ( cd "$W" && "$py" "$f" "$@" ) > "$L/${f%.py}.log" 2>&1 < /dev/null
  echo $? > "$L/${f%.py}.rc"
  say "END   $f rc $(cat "$L/${f%.py}.rc")"
}
wait_commit b2
say "START test_vdt_dump.py (pytest)"
( cd "$B2" && TANITAD_REFE_PKG=F:/vdactrk_meta/suite/w VDT_READ_DIR="$B45" "$PYT" -m pytest -q -p no:cacheprovider --basetemp "$T/b2_basetemp" test_vdt_dump.py ) > "$L/test_vdt_dump.log" 2>&1 < /dev/null
echo $? > "$L/test_vdt_dump.rc"
say "END   test_vdt_dump.py rc $(cat "$L/test_vdt_dump.rc")"
run_one "$PYE" test_vdt.py
run_one "$PYT" test_launch_gate.py
for f in test_vdac_gate.py test_scorer1p6_gate.py test_safehead_ds.py test_safehead.py test_div_gate.py test_dose_gate.py test_field_p7_profile.py test_rep_gate.py test_scorerft_profile.py test_s1zsm_gate.py test_gate_suite_prerun.py test_gsuite_tail.py; do
  run_one "$PYT" "$f"
done
finish
say "DONE"
