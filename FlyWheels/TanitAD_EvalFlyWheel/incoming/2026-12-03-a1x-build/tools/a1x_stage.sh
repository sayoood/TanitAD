#!/usr/bin/env bash
# A1X-C control R1 (PREREG_NT_DECIDE_AMENDMENT2): STAGE A1's final ckpt.pt into the NEW --out of A1X-C, by copy, never in place.
#   before : md5 of A1's {ckpt.pt, model_ema.pt, ckpt_ema_12478.pt}
#   copy   : A1/ckpt.pt -> TARGET/ckpt.pt.part -> (md5 equal) -> atomic mv to TARGET/ckpt.pt
#   after  : A1's three md5 unchanged; TARGET/ckpt.pt md5 == A1/ckpt.pt md5
# REFUSES (exit 2) if TARGET/ckpt.pt exists with a DIFFERENT md5; (exit 3) on a verification failure; (exit 4) on low disk.
# Runs on Thor, CPU only (cp + md5sum). Idempotent: a re-run with an identical staged ckpt.pt just re-verifies.
set -euo pipefail
A1_DIR="${A1_DIR:-/home/nvidia/r8ns/nt/runs/nt-a1-s0}"
TARGET="${TARGET:-/home/nvidia/r8ns/nt/runs/nt-a1x-cont-s0}"
RECORD="${RECORD:-/home/nvidia/r8ns/nt/a1x_stage_record.json}"
MIN_FREE_KB="${MIN_FREE_KB:-3145728}"      # 3 GB: ckpt.pt ~1.6 GB (ESTIMATED), plus headroom
GUARDED="ckpt.pt model_ema.pt ckpt_ema_12478.pt"
: "${A1_DIR:?}" "${TARGET:?}"
die() { echo "[a1x_stage] REFUSED/FAIL: $*" >&2; exit "${2:-3}"; }
md5of() { md5sum < "$1" | cut -d" " -f1; }
jesc() { local s="$1"; s="${s//\\/\\\\}"; s="${s//\"/\\\"}"; printf '%s' "$s"; }

for f in $GUARDED; do [ -f "$A1_DIR/$f" ] || die "A1 file missing: $A1_DIR/$f" 3; done
declare -A BEFORE AFTER
for f in $GUARDED; do BEFORE[$f]="$(md5of "$A1_DIR/$f")"; done
echo "[a1x_stage] A1 md5 BEFORE: $(for f in $GUARDED; do printf '%s=%s ' "$f" "${BEFORE[$f]}"; done)"

mkdir -p "$TARGET"
if [ -e "$TARGET/ckpt.pt" ]; then
  T="$(md5of "$TARGET/ckpt.pt")"
  [ "$T" = "${BEFORE[ckpt.pt]}" ] || die "$TARGET/ckpt.pt exists with md5 $T != A1's ${BEFORE[ckpt.pt]} (some other run's state: not overwriting)" 2
  echo "[a1x_stage] target ckpt.pt already staged and identical; re-verifying only"
else
  AVAIL="$(df -Pk "$TARGET" | awk 'NR==2{print $4}')"
  [ "$AVAIL" -ge "$MIN_FREE_KB" ] || die "free space ${AVAIL} KB < ${MIN_FREE_KB} KB on $TARGET" 4
  rm -f "$TARGET/ckpt.pt.part"                       # our own partial copy from an interrupted earlier run
  cp "$A1_DIR/ckpt.pt" "$TARGET/ckpt.pt.part"
  P="$(md5of "$TARGET/ckpt.pt.part")"
  [ "$P" = "${BEFORE[ckpt.pt]}" ] || die "copy md5 $P != A1's ${BEFORE[ckpt.pt]}; leaving $TARGET/ckpt.pt.part for inspection" 3
  mv "$TARGET/ckpt.pt.part" "$TARGET/ckpt.pt"
fi
T="$(md5of "$TARGET/ckpt.pt")"
[ "$T" = "${BEFORE[ckpt.pt]}" ] || die "staged ckpt.pt md5 $T != A1's" 3
for f in $GUARDED; do AFTER[$f]="$(md5of "$A1_DIR/$f")"; [ "${AFTER[$f]}" = "${BEFORE[$f]}" ] || die "A1's $f CHANGED during staging (${BEFORE[$f]} -> ${AFTER[$f]})" 3; done
{
  printf '{"schema":"a1x_stage/1","utc":"%s","a1_dir":"%s","target":"%s","staged_ckpt_md5":"%s","a1_md5_before":{' "$(date -u +%FT%TZ)" "$(jesc "$A1_DIR")" "$(jesc "$TARGET")" "$T"
  first=1; for f in $GUARDED; do [ $first = 1 ] || printf ','; first=0; printf '"%s":"%s"' "$f" "${BEFORE[$f]}"; done
  printf '},"a1_md5_after":{'
  first=1; for f in $GUARDED; do [ $first = 1 ] || printf ','; first=0; printf '"%s":"%s"' "$f" "${AFTER[$f]}"; done
  printf '},"verdict":"R1_PASS"}\n'
} > "$RECORD"
echo "[a1x_stage] R1_PASS staged md5 $T ; record $RECORD"
