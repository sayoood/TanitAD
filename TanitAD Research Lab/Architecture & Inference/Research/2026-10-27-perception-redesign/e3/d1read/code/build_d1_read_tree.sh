#!/bin/bash
# Thor, MM 4a3d05 2026-11-29: build the FROZEN READ TREE of the refcv9 D1 early read at commit 57abcfe2 (= D1's launch commit af1ce565 on every
# model / eval / taniteval file; the 17 files that differ are ops scripts, the D1 judge and tests: `git diff --name-only af1ce565 57abcfe2 -- stack taniteval`).
#   1. copy D1's launch tree WITHOUT __pycache__ (read-only use of it; the launch tree itself is not touched)
#   2. overlay the 17 changed files from git 57abcfe2
#   3. full blob check against `git ls-tree -r 57abcfe2 -- stack taniteval`: 0 mismatch / 0 missing / 0 extra, or STOP
#   4. r9e2_make_read_tree.sh (the landed builder) adds the FlyWheels packages from the E2 kit root
#   5. delete the step-1 copy (re-creatable; the read tree holds the same files)
# No GPU. Log: /home/nvidia/r8ns/r9e3/d1read/BUILD.log
set -u
R=/home/nvidia/r8ns/r9e3; D=/home/nvidia/r8ns/r9e3/d1read; C=57abcfe2bb8dcc6cafb8668518512823dde9c9ac
LT=/home/nvidia/r8ns/r9e3/d1read/lt_57abcfe2bb8d; OUT=/home/nvidia/r8ns/r9e3/read_tree_57abcfe2bb8d_d1
LOG=/home/nvidia/r8ns/r9e3/d1read/BUILD.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
die() { say "ZZD1TREE-REFUSED $*"; exit 3; }
[ "$(cat $R/launch_tree.commit)" = af1ce565539782acc1fc89a821df6b97b78ede33 ] || die "launch_tree is not af1ce565"
[ ! -e "$LT" ] || die "$LT exists"
[ ! -e "$OUT" ] || die "$OUT exists (a frozen tree is never rewritten)"
for f in overlay_57abcfe2.tar manifest_57abcfe2.txt tree_check.py; do [ -s "$D/$f" ] || die "missing $D/$f"; done
mkdir -p "$LT" || die "mkdir $LT"
tar -C $R/launch_tree --exclude=__pycache__ -cf - . | tar -C "$LT" -xf - || die "copy of the launch tree failed"
tar -C "$LT" -xf "$D/overlay_57abcfe2.tar" || die "overlay failed"
echo "$C" > "$LT.commit"
python3 -I "$D/tree_check.py" "$LT" "$D/manifest_57abcfe2.txt" > "$D/tree_check.out" 2>&1; rc=$?
tail -1 "$D/tree_check.out" | tee -a "$LOG"
[ $rc = 0 ] || die "tree check rc $rc (see $D/tree_check.out)"
bash "$LT/stack/ops/r9e2_read/r9e2_make_read_tree.sh" "$LT" /home/nvidia/r8ns/r9e2/inputs/kit_pkgs "$OUT" 2>&1 | tee -a "$LOG"
[ -d "$OUT/stack" ] && [ -d "$OUT/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-11-03-refcv9-camblind" ] || die "read tree not built"
python3 -I "$D/tree_check.py" "$OUT" "$D/manifest_57abcfe2.txt" > "$D/tree_check_out.out" 2>&1; rc=$?
tail -1 "$D/tree_check_out.out" | tee -a "$LOG"
[ $rc = 0 ] || die "read tree check rc $rc"
printf 'read tree %s\ncommit %s\nbuilt %s by MM 4a3d05 from launch_tree (af1ce565, __pycache__ excluded) + overlay of the 17 files af1ce565..57abcfe2 + kit_pkgs\nblob check vs git ls-tree -r %s -- stack taniteval: %s\n' \
  "$OUT" "$C" "$(date -u +%FT%TZ)" "$C" "$(tail -1 $D/tree_check_out.out)" > "$OUT.provenance"
sz=$(du -sb "$LT" | cut -f1); rm -rf -- /home/nvidia/r8ns/r9e3/d1read/lt_57abcfe2bb8d && say "DELETED $sz B /home/nvidia/r8ns/r9e3/d1read/lt_57abcfe2bb8d (step-1 copy; the read tree holds the same files)"
say "ZZD1TREE-BUILT $OUT free $(df -BG --output=avail / | tail -1 | tr -dc 0-9) GB"
