#!/bin/bash
# ENS-MIN harness score + judged read (AMENDMENT_2_ENSMIN.md 98e7ca3f §3, §9.2-3). CPU (the seam exists, so stage2_sft.py only scores).
# Gates: the seam must exist with 12,146 rows (AMENDMENT_1 rule 5); commit free >= 6 GB (cgate); stage2_sft's own free-RAM wait (4 GB).
set -u
TIP=F:/TanitAD_p5cread_tip
PK="$TIP/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"; EV="$PK/eval"
PY_T=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
DATA=E:/Projects/TanitAD/data/refe_navtest; YAW=E:/Projects/TanitAD-artifacts/yawrate_wp/tables/ego_yaw_navtest.json.gz
TOK=$DATA/navtest_full_tokens.json; CK_C1=E:/Projects/TanitAD-artifacts/ensscore/arms/C1/model_final.pt
R=E:/Projects/TanitAD-artifacts/ensscore/read; O=$R/ensmin_ens1
export TANITAD_NAVSIM_ROOT=F:/Archive/devbox-C/navsim REFE_NAVTEST_DIR="$DATA" TANITAD_REPO="$TIP" REFE_EVAL_DIR="$EV" P5C_REFE_DIR="$PK/refe"
export TMP="$R/tmp" TEMP="$R/tmp" PYTHONIOENCODING=utf-8 PYTHONUTF8=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$TIP/stack;$TIP/taniteval;$EV;$EV/p5c"
mkdir -p "$R/tmp"
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
say() { echo "[$(ts)] $*" >> "$O/score_chain.log"; }
say "start"
"$PY_T" -c "import numpy as np,sys; z=np.load('$DATA/seams/stage2_ensmin_ens1.npz'); sys.exit(0 if z['poses'].shape[0]==12146 else 1)" || { say "REFUSED: seam missing or short"; echo x > "$O/score.FAILED"; exit 11; }
C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe -I E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py 6000 21600 -- \
  "$PY_T" "$EV/stage2_sft.py" --ckpt "$CK_C1" --name ensmin_ens1 --rule navsim_v1 --tokens "$TOK" --ego-yaw-table "$YAW" > "$O/score_stage2.log" 2>&1 < /dev/null
rc=$?; say "stage2_sft rc $rc: $(grep -a ZZSTAGE2 "$O/score_stage2.log" | tail -1 | cut -c1-200)"
CSV="$DATA/score/refe_stage2_ensmin_ens1/refe_stage2_ensmin_ens1.csv"
[ -f "$CSV" ] || { say "no CSV"; echo x > "$O/score.FAILED"; exit 12; }
say "csv lines $(wc -l < "$CSV")"
"$PY_T" -I "$R/ens_min_read.py" --p5c "$EV/p5c" --out "$O/read_ensmin_ENS1.json" > "$O/read.log" 2>&1 < /dev/null
rc=$?; say "read rc $rc: $(grep -a ZZENSMIN_READ "$O/read.log" | cut -c1-400)"
[ "$rc" = 0 ] && echo "$(ts)" > "$O/read.DONE" || echo x > "$O/score.FAILED"
