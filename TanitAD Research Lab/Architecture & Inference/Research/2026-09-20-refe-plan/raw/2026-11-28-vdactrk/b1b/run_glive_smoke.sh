#!/bin/bash
# MM 2026-11-29: VDAC-TRK B1 G-LIVE CPU smoke (B1_REPORT.md "G-LIVE smoke command"), 20 updates at batch 2, CPU only, from the
# landed 147ac773 export (F:/vdactrk_meta/suite/s147), under driverl-eval = C1's inference interpreter (stage2_sft.py:70/173).
# Bars (read from done.json): probe.live.head_grad_abs > 0; probe.live.trunk_grad_abs_max == 0.0; probe.zero_w.head_grad_abs == 0.0;
# probe.positive_control.trunk_grad_abs_max > 0; trunk_unchanged true; smoke.jsonl 20 rows, finite bce / huber.
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
set -u
S=F:/vdactrk_gate; O=$S/glive_smoke20; T=$S/tmp
PKR="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
R="F:/vdactrk_meta/suite/s147/tip/$PKR/refe"
PYE=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe
mkdir -p "$S" "$T"
say() { echo "[$(date -u +%H:%M:%SZ)] $*" >> "$S/glive.log"; }
fm() { powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1KB,0)" < /dev/null | tr -dc 0-9; }
[ -e "$O" ] && { say "REFUSED: $O exists"; echo "rc REFUSED_OUT_EXISTS" > "$S/glive.DONE"; exit 1; }
while true; do f=$(fm); [ "${f:-0}" -ge 6000 ] && break; say "commit free ${f} MB < 6000: waiting"; sleep 60; done
say "commit free ${f} MB: go"
cd "$R" || exit 1
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 TEMP="$(cygpath -w $T)" TMP="$(cygpath -w $T)"
IDXSHA=$(cut -c1-64 F:/vdactrk_meta/frame_index_564.sha256)
"$PYE" vdt_train.py \
  --ckpt F:/safehead_cache/ckpt/C1/model_final.pt --ckpt-sha256 f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4 \
  --labels E:/Projects/TanitAD-artifacts/aux_drivable/label_store \
  --exclude-logs E:/Projects/TanitAD-artifacts/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.txt --exclude-sha256 d37db6af79d65e180b3bb33fc94eb24b1ec7dde16e7eaca5e019ccf02bcc71b9 \
  --include-logs E:/Projects/TanitAD-artifacts/vdactrk/POOL50_logs.txt --include-sha256 228af37cf052f4387e11e741138c5c09cb8eb9d2fb91f0c2184008a26da9caa1 \
  --navtest-store E:/Projects/TanitAD-artifacts/aux_drivable/label_store_navtest \
  --frames F:/vdactrk_frames \
  --frame-index F:/vdactrk_meta/frame_index_564.json --frame-index-sha256 "$IDXSHA" \
  --calib F:/vdactrk_meta/calib_table_564.json \
  --out "$O" --seed 0 --max-updates 10000 --batch 8 --accum 1 --epochs 2 --lr 0.0002 --w-aux 0.1 --warmup 50 \
  --aux-tap visual --aux-depth 2 --aux-feed off --backbone vitl16 --workers 0 --smoke-steps 20 --smoke-batch 2 > "$S/glive_train.log" 2>&1 < /dev/null
rc=$?
say "vdt_train smoke rc $rc | $(grep -av '^\s*$' "$S/glive_train.log" | tail -n 1 | cut -c1-200)"
echo "rc $rc" > "$S/glive.DONE"
