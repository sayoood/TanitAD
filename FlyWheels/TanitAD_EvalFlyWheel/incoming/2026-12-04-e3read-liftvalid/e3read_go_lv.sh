#!/usr/bin/env bash
# e3read_go.sh -- MM 4a3d05, 2026-12-04. One-shot launcher of the refcv9 E3 final read on Thor (HANDOFF_E3READ.md steps 2, 3 and Launch).
# Run ONLY after the E3 done-marker (<run>/summary.json "done": true, "final_step": 73280); it refuses otherwise, and so does the roll (exit 6).
# usage (Thor): bash /home/nvidia/r8ns/r9e3/e3read_inputs/ov_10f780de90ba/e3read_go.sh [--dry-only]
# Steps: done-marker check -> sha256 check of the staged overlay + manifest (cut at C on the dev box, autocrlf off) -> extract the read kit
# (stack/ops/r9e3_read/*, incl. tree_check.py) from the overlay -> r9e3_make_read_tree.sh (blob check 0/0/0, writes <tree>.commit)
# -> source the Thor env pins -> roll --dry (must report the done-marker PRESENT) -> launch the roll detached -> copy kbase.json into $RD.
# Pins: R9E3_DRV_LEVEL 128 (MM pre-data decision 2026-11-29); R9E3_FLOOR_DUMP_ROOT unset (the roll builds it from the floor table);
# NO --extra-arm (report-only, +2.7 h of Thor GPU, would delay A1X-C).
set -u
C=10f780de90badb94136dce1b8b5adcbc769a5c79
R=/home/nvidia/r8ns/r9e3
K=$R/e3read_inputs/ov_${C:0:12}
RUN9=$R/runs/r9e3-K2DC02
TREE=$R/read_tree_${C:0:12}_e3
DRYONLY=0; [ "${1:-}" = --dry-only ] && DRYONLY=1
die() { echo "ZZE3GO-REFUSED $*" >&2; exit 3; }

grep -qE '"done"[[:space:]]*:[[:space:]]*true' "$RUN9/summary.json" 2>/dev/null || die "E3 is not done ($RUN9/summary.json)"
grep -qE '"final_step"[[:space:]]*:[[:space:]]*73280' "$RUN9/summary.json" || die "final_step is not 73280"
cd "$K" || die "no $K"
sed 's/ \*/  /' SHA256SUMS | sha256sum -c - || die "overlay / manifest sha256 mismatch"

if [ ! -e "$TREE.commit" ]; then
  if [ ! -e "$K/kit" ]; then
    mkdir -p "$K/kit" && tar -C "$K/kit" --wildcards -xf "$K/overlay.tar" 'stack/ops/r9e3_read/*' || die "kit extract failed"
  fi
  [ -s "$K/kit/stack/ops/r9e3_read/tree_check.py" ] || die "the kit lacks tree_check.py"
  bash "$K/kit/stack/ops/r9e3_read/r9e3_make_read_tree.sh" "$R/launch_tree" /home/nvidia/r8ns/r9e2/inputs/kit_pkgs "$K/overlay.tar" "$K/manifest.txt" "$C" \
    > "$K/make_read_tree.log" 2>&1 || { tail -5 "$K/make_read_tree.log"; die "read-tree build failed (see $K/make_read_tree.log)"; }
  tail -3 "$K/make_read_tree.log"
fi
grep -q "^$C" "$TREE.commit" || die "$TREE.commit does not name $C"

# shellcheck disable=SC1090
source "$TREE/stack/ops/r9e3_read/r9e3_read_env.thor.sh" "${C:0:12}"
export R9E3_LIFT_VALID=/home/nvidia/r8ns/r9e3/e3read_inputs/LIFT_VALID_E3HOLD_R9.npz   # MM 2026-12-04 pre-data: E3 HOLD (69 eps) is disjoint from LIFT_VALID_M1 (70); harvested by the same procedure, record LIFT_VALID_E3HOLD_R9.record.json
export R9E3_DRV_LEVEL=128
[ "$R9E3_TREE" = "$TREE" ] || die "env R9E3_TREE $R9E3_TREE != $TREE"
bash "$R9E3_TREE/stack/ops/r9e3_read/r9e3_roll.sh" --dry > "$K/roll_dry.txt" 2>&1; rc=$?
[ "$rc" = 0 ] || { tail -5 "$K/roll_dry.txt"; die "roll --dry rc $rc (see $K/roll_dry.txt)"; }
grep -q 'E3 done-marker .*PRESENT' "$K/roll_dry.txt" || die "roll --dry does not report the done-marker PRESENT"
echo "ZZE3GO-DRY-OK $(grep -c '^\[dry\]' "$K/roll_dry.txt") dry lines, $K/roll_dry.txt"
[ "$DRYONLY" = 1 ] && { echo "ZZE3GO-DRY-ONLY stop"; exit 0; }

nohup setsid bash "$R9E3_TREE/stack/ops/r9e3_read/r9e3_roll.sh" < /dev/null > "$R9E3_OUT.log" 2>&1 &
echo $! > "$K/roll.pid"
RD="$R9E3_OUT/read"
for i in $(seq 1 60); do [ -d "$RD" ] && break; sleep 5; done
[ -d "$RD" ] || { tail -5 "$R9E3_OUT.log"; die "the roll did not create $RD within 300 s (see $R9E3_OUT.log)"; }
cp -p "$R/e3read_inputs/kbase.json" "$RD/kbase.json" || die "kbase copy failed"
sha256sum "$R/e3read_inputs/kbase.json" "$RD/kbase.json"
kill -0 "$(cat "$K/roll.pid")" 2>/dev/null || { tail -5 "$R9E3_OUT.log"; die "the roll is not alive"; }
echo "ZZE3GO-LAUNCHED $(date -u +%FT%TZ) pid $(cat "$K/roll.pid") out $R9E3_OUT log $R9E3_OUT.log tree $R9E3_TREE"
