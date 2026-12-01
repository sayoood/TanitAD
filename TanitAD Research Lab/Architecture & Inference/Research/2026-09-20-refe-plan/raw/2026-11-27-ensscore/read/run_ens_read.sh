#!/bin/bash
# ENS-SCORE read pipeline (PREREG_ENSSCORE.md 7423cf9d; AMENDMENT_2_ENSMIN.md for ENSMIN). CPU only (CUDA_VISIBLE_DEVICES=-1), <= 2 scoring procs.
# usage: run_ens_read.sh ENS1|ENS1r|ENSMIN        (run DETACHED; every step is gated on commit memory by cgate and leaves a marker; re-running resumes)
#   ENS1   : ENS1 vs C1    (pass-1 rescoring of ENS1 and C1 -> families -> tactical -> strategic -> ens_read.py)
#   ENS1r  : ENS1r vs C1r  (same; runs only when its harness CSV exists; ens_read.py --arm ENS1 then also reads R from ENS1r's CSV)
#   ENSMIN : ENS-MIN vs C1 (same; runs only when refe_stage2_ensmin_ens1.csv has 12,148 lines; ENS-MIN has no pick20, so convert uses the plans8 form
#            for BOTH arms of this pass (like-for-like transparent frame, dt 0.5; the registered 20-pose form is impossible: the dump keeps a 20-pose plan only for the picked proposal))
# The `read` step is never skipped (cheap): re-run it after ENS1r finishes to fill R.
set -u
ARM=${1:?usage: run_ens_read.sh ENS1|ENS1r|ENSMIN}
export CUDA_VISIBLE_DEVICES=-1
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe; NAV=C:/Users/Admin/navsim-crun/venv/Scripts/python.exe
GATE="C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe -I E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py"
TIP=F:/TanitAD_p5cread_tip; PK="$TIP/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"; EV="$PK/eval"
DATA=E:/Projects/TanitAD/data/refe_navtest; ENS=E:/Projects/TanitAD-artifacts/ensscore; R=$ENS/read; OUT=$R/out
export PYTHONPATH="$TIP/stack;$TIP/taniteval;$EV;$EV/p5c"
export TANITAD_NAVSIM_ROOT=F:/Archive/devbox-C/navsim P5C_REFE_DIR="$PK/refe" PYTHONIOENCODING=utf-8 PYTHONUTF8=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT/tmp"; export TMP="$OUT/tmp" TEMP="$OUT/tmp"
case $ARM in
  ENS1)   NEW=ENS1;   CMP=C1;  LOW=ens1;   NEWSEAM=$DATA/seams/stage2_ens_ens1;      CMPSEAM=$DATA/seams/stage2_p5c_c1;  NEWCSV=$DATA/score/refe_stage2_ens_ens1/refe_stage2_ens_ens1.csv;     CMPCSV=$DATA/score/refe_stage2_p5c_c1/refe_stage2_p5c_c1.csv;   NEWDUMP=1;;
  ENS1r)  NEW=ENS1r;  CMP=C1r; LOW=ens1r;  NEWSEAM=$DATA/seams/stage2_ens_ens1r;     CMPSEAM=$DATA/seams/stage2_p5c_c1r; NEWCSV=$DATA/score/refe_stage2_ens_ens1r/refe_stage2_ens_ens1r.csv;   CMPCSV=$DATA/score/refe_stage2_p5c_c1r/refe_stage2_p5c_c1r.csv; NEWDUMP=1;;
  ENSMIN) NEW=ENSMIN; CMP=C1;  LOW=ensmin; NEWSEAM=$DATA/seams/stage2_ensmin_ens1;    CMPSEAM=$DATA/seams/stage2_p5c_c1;  NEWCSV=$DATA/score/refe_stage2_ensmin_ens1/refe_stage2_ensmin_ens1.csv; CMPCSV=$DATA/score/refe_stage2_p5c_c1/refe_stage2_p5c_c1.csv;   NEWDUMP=0;;
  *) echo "unknown arm $ARM"; exit 2;;
esac
C0SEAM=$DATA/seams/stage2_p5c_c0
D=$OUT/markers_$LOW; mkdir -p "$D" "$OUT/logs_$LOW" "$OUT/families_$LOW"; L=$OUT/logs_$LOW
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
say() { echo "[$(ts)] $ARM $*" | tee -a "$OUT/ens_read_chain.log"; }
# the harness CSV must be complete: 12,146 rows + header + average line
[ -f "$NEWCSV" ] && [ "$(wc -l < "$NEWCSV")" = 12148 ] || { say "SKIP: harness CSV absent or incomplete ($NEWCSV); nothing computed"; exit 0; }
for f in "$NEWSEAM.npz" "$NEWSEAM.proposals.npz" "$CMPSEAM.npz" "$C0SEAM.npz"; do [ -f "$f" ] || { say "REFUSED: missing $f"; exit 3; }; done
step() { # step <name> <floor_mb> <cmd...>
  n=$1; fl=$2; shift 2
  [ -f "$D/$n.DONE" ] && { say "skip $n"; return 0; }
  say "RUN $n"
  $GATE $fl 21600 -- "$@" > "$L/$n.log" 2>&1 && touch "$D/$n.DONE" || { say "FAIL $n (see $L/$n.log)"; touch "$D/$n.FAILED"; exit 1; }
}
rm -f "$D"/*.FAILED
if [ $NEWDUMP = 1 ]; then NEWSPEC="$NEW=$NEWSEAM.npz,$NEWSEAM.proposals.npz"; CMPSPEC="$CMP=$CMPSEAM.npz,$CMPSEAM.proposals.npz"
else NEWSPEC="$NEW=$NEWSEAM.npz"; CMPSPEC="$CMP=$CMPSEAM.npz"; fi     # ENSMIN: plans8 form for both arms
P1=$OUT/pass1_$LOW; mkdir -p "$P1"
step convert 3000 $PY "$EV/p5c/p5c_read_prep.py" convert --arm "$NEWSPEC" "$CMPSPEC" --outdir "$OUT/plans_$LOW"
# tactical roles (as the C1r read): C1 := the new arm, C0 := the comparator, base := C0
step tactical 3000 $PY "$EV/p5c/p5c_tactical.py" --seam C1=$NEWSEAM.npz C0=$CMPSEAM.npz base=$C0SEAM.npz --dump C1=$NEWSEAM.proposals.npz --out "$OUT/tactical_$LOW.json"
step strat 3000 $PY "$EV/instruments/strategic_family.py" read --arm $NEW=$NEWSEAM.npz --base $CMP=$CMPSEAM.npz --out "$OUT/strategic_${NEW}_vs_$CMP.json"
step strat0 3000 $PY "$EV/instruments/strategic_family.py" read --arm $NEW=$NEWSEAM.npz --base C0=$C0SEAM.npz --out "$OUT/strategic_${NEW}_vs_C0.json"
step score 7000 $PY "$EV/p5c/p5c_read_prep.py" score --plans-dir "$OUT/plans_$LOW" --out-dir "$P1" --procs 2 --python $NAV
step id_$NEW 3000 $PY "$EV/p5c/p5c_read_prep.py" identity --rows "$P1/rows_s*.jsonl" --arm $NEW --csv "$NEWCSV" --plans "$OUT/plans_$LOW/plans_$NEW.npz" --out "$OUT/identity_$NEW.json"
step id_$CMP 3000 $PY "$EV/p5c/p5c_read_prep.py" identity --rows "$P1/rows_s*.jsonl" --arm $CMP --csv "$CMPCSV" --plans "$OUT/plans_$LOW/plans_$CMP.npz" --out "$OUT/identity_$CMP.json"
step families 4000 $PY "$EV/p5c/p5c_families.py" --rows "$P1/rows_s*.jsonl" --arms $NEW $CMP --pairs $NEW:$CMP --out-dir "$OUT/families_$LOW" --python $NAV --repo $TIP
say "RUN read (always)"
$GATE 4000 3600 -- $PY -I "$R/ens_read.py" --arm $NEW --p5c-dir "$EV/p5c" --out-dir "$OUT" > "$L/read.log" 2>&1 && say "read ok: $(tail -1 "$L/read.log" | cut -c1-300)" || { say "FAIL read (see $L/read.log)"; exit 1; }
touch "$D/chain.DONE"
