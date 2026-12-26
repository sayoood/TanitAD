#!/bin/bash
# MM 2026-12-06: the R10-BEV bind at a NEW commit, BOX ONLY. The map record bound at 295195b6 is reused: launch_gate binds an overfit record by
# its argv sha256 (`_overfit_binding_reasons`) and its CODE by the closure's module blobs recomputed at the launch commit (`judge_closure`), never
# by the commit itself. This script REFUSES unless every module blob in the old map closure is identical in the new launch tree, and unless the
# new filled argv hashes to the map record's launch_argv_sha256. The box half is then run exactly as r10bev_prelaunch.sh bind runs it.
# Usage (Thor): nohup setsid bash bind_box_only.sh <C40> < /dev/null > /home/nvidia/r8ns/nt/r10bev_bind_<C12>.out 2>&1 &
set -u
C40="${1:?commit}"; C12="${C40:0:12}"
NT=/home/nvidia/r8ns/nt; CODE=$NT/launch_tree; HERE=$CODE/stack/scripts; PY=/home/nvidia/venvs/tanitad-train/bin/python
ARM=nt-r10bev-s0; OLD=$NT/bind_295195b6510c_$ARM; BD=$NT/bind_${C12}_$ARM; LOCKF=/home/nvidia/refcv7_post/thor_gpu.lock
MAPSHA=1f3bf32e6da39f22f0170d82b02d2656c1742b4278da1cd583acf800a88be7f0
say() { echo "[bind-box-only:$C12] $(date -u +%FT%TZ) $*"; }
die() { say "REFUSED: $*"; echo "ZZNTPRELAUNCH-REFUSEDZZ"; exit 10; }
[ "$(tr -d '[:space:]' < "$CODE/COMMIT" 2>/dev/null)" = "$C40" ] || die "the launch tree's COMMIT file is not $C40"
[ ! -e "$BD" ] || die "$BD exists"
# 1. the kit's own DRY bind: fills the argv copy for C12 and renders map/box args into $BD (no GPU, no audit copy)
. "$NT/r10bev_env.sh" || die "env"
bash "$HERE/r10bev_prelaunch.sh" --dry-run bind --code "$CODE" --commit "$C40" > "$NT/r10bev_bind_${C12}_dry.out" 2>&1
grep -q 'ZZNTBIND-DRYOKZZ' "$NT/r10bev_bind_${C12}_dry.out" || die "the kit's dry bind did not pass ($NT/r10bev_bind_${C12}_dry.out)"
ARGV=$NT/r10bev_filled/$C12/$ARM.argv.json
ASHA="$("$PY" -c 'import json,hashlib,sys; d=json.load(open(sys.argv[1])); a=d["argv"] if isinstance(d,dict) else d; print(hashlib.sha256(json.dumps(a,separators=(",",":")).encode()).hexdigest())' "$ARGV")"
[ "$ASHA" = "$MAPSHA" ] || die "the filled argv hashes to ${ASHA:0:16}, the map record binds ${MAPSHA:0:16}"
# 2. every module blob of the old map closure is identical in the new tree (what judge_closure will recompute)
"$PY" "$NT/r10_headshare/map_reuse_check.py" "$OLD/map_closure.json" "$CODE" > "$BD/map_reuse_check.txt" 2>&1
grep -q '^MAP-REUSE-OK' "$BD/map_reuse_check.txt" || die "map closure blobs differ in the new tree: $(tr '\n' ' ' < "$BD/map_reuse_check.txt")"
cp -p "$OLD/map_closure.json" "$OLD/map.out" "$OLD/map.closure.txt" "$OLD/map.record.txt" "$BD/" && cp -rp "$OLD/run_map" "$BD/" \
  && cp -p "$OLD/map.args" "$BD/map.args.bound_at_295195b6" || die "copy of the map record"
say "map record reused from $OLD (blobs identical, argv sha ${ASHA:0:16})"
# 3. the box audit inputs, as the kit prepares them
BAUD="$BD/run_box/audit/raw"; BSRC="$CODE/stack/ops/refcv8_box_audit/raw"; NSRC="$CODE/stack/ops/refcv8nt_box_audit/raw"
mkdir -p "$BAUD/visibility"
cp -p "$BSRC/PREREG_G_BOX_OVERFIT.md" "$BAUD/" && cp -p "$NSRC/PREREG_G_BOX_OVERFIT_ADDENDUM_NT.md" "$BAUD/" && cp -p "$NSRC/visibility/gbo_frameset_nt.json" "$BAUD/visibility/" || die "box audit inputs"
echo "594c71196cc5bbd527fee40b2cb0e3f1  $BAUD/PREREG_G_BOX_OVERFIT.md" | md5sum -c - > /dev/null 2>&1 || die "box audit prereg md5"
echo "a9515574d356a359e08fc39dbac46d71  $BAUD/PREREG_G_BOX_OVERFIT_ADDENDUM_NT.md" | md5sum -c - > /dev/null 2>&1 || die "NT box addendum md5"
echo "bb60278ce8d763cc5151cbcc1cb32735  $BAUD/visibility/gbo_frameset_nt.json" | md5sum -c - > /dev/null 2>&1 || die "NT box frame-set md5"
# 4. the GPU protocol, then the box half exactly as the kit runs it
touch "$NT/NT_LAUNCH_PENDING"
exec 9>"$LOCKF"; say "waiting for the Thor GPU lock (blocking, <= 4 h)"; flock -w 14400 9 || die "the Thor GPU lock stayed held for 4 h"
NAPPS="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')"
[ "$NAPPS" = 0 ] || die "the GPU is not empty under the lock ($NAPPS compute app(s))"
mapfile -t HARGS < "$BD/box.args"; mapfile -t ROOTS < "$BD/box.roots"; DR=(); for r in "${ROOTS[@]}"; do [ -n "$r" ] && DR+=(--data-root "$r"); done
REC="$BD/run_box/gbo_binding.json"
say "box binding run START"
( cd "$CODE" && export PYTHONPATH="$CODE/stack" OMP_NUM_THREADS=8 PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 &&
  "$PY" "$CODE/stack/scripts/closure_run.py" --binding --commit "$C40" --tree "$CODE" \
    --out "$BD/box_closure.json" --result "$REC" "${DR[@]}" -- "${HARGS[@]}" > "$BD/box.out" 2>&1 9>&- )
"$PY" "$HERE/refcv8_assemble_argv.py" --assert-closure "$BD/box_closure.json" > "$BD/box.closure.txt" 2>&1 9>&-
[ "$(grep -c '^ASSERT-OK' "$BD/box.closure.txt")" = 1 ] || die "box closure refused: $(tr -d '\r' < "$BD/box.closure.txt" | head -3 | tr '\n' ' ')"
"$PY" "$HERE/refcv8_assemble_argv.py" --assert-record "$REC" --kind box > "$BD/box.record.txt" 2>&1 9>&-
[ "$(grep -c '^ASSERT-OK' "$BD/box.record.txt")" = 1 ] || die "box record refused: $(tr -d '\r' < "$BD/box.record.txt" | head -3 | tr '\n' ' ')"
say "box binding run asserted: closure $BD/box_closure.json, record $REC"
echo "ZZNTBIND-OKZZ"
