#!/bin/bash
# thor_tree_pack.sh <arm> <commit40> <outdir> [<git dir>] -- (dev box, READ-ONLY git) packs the arm's LAUNCH-COMMIT code tree for Thor (MM ruling D8):
#   <outdir>/<arm>_<c12>.tar.gz   git archive of stack/ + taniteval/ (stack/experiments and taniteval/results EXCLUDED, the subset rule of the installed code/tree fb47a583) plus the 5 FlyWheels
#                                 code/input dirs; gzip -n so the bytes are reproducible
#   <outdir>/<arm>_<c12>.tar.gz.sha256
#   thor/blobs/<arm>_tree_blobs.tsv   "<git blob sha1> <path>" for every file of that subset (what thor_prep.sh verifies EVERY extracted file against)
# The tarball is NOT staged in git (24 MB per arm, reproducible from the commit); the blob list is.
set -eu
ARM=${1:?arm}; COMMIT=${2:?commit40}; OUT=${3:?outdir}; GD=${4:-C:/Users/Admin/tanitad-push/.git}
[ ${#COMMIT} = 40 ] || { echo "ZZREFUSE_commit_not_40 '$COMMIT'"; exit 9; }
KIT=$(cd "$(dirname "$0")/.." && pwd); I=FlyWheels/TanitAD_EvalFlyWheel/incoming; C12=${COMMIT:0:12}
FW="$I/2026-09-19-navsim-refcv4b-bridge/code $I/2026-09-23-refcv6-standard-tests/navsim/code $I/2026-09-23-refcv6-standard-tests/navsim/raw/inputs $I/2026-09-28-refcv7-standard-tests/navsim/code $I/2026-09-28-refcv7-standard-tests/battery/code"
git --git-dir="$GD" cat-file -e "$COMMIT^{commit}" || { echo "ZZREFUSE_commit_not_in_git $COMMIT"; exit 9; }
mkdir -p "$OUT" "$KIT/thor/blobs"
T=$(git --git-dir="$GD" ls-tree -r "$COMMIT" stack taniteval | grep -v -E $'\t(stack/experiments/|taniteval/results/)')
F=$(git --git-dir="$GD" ls-tree -r "$COMMIT" $FW)
[ -n "$T" ] && [ -n "$F" ] || { echo ZZREFUSE_empty_subset; exit 9; }
{ echo "$T"; echo "$F"; } | awk -F'\t' '{split($1,a," "); print a[3] " " $2}' > "$KIT/thor/blobs/${ARM}_tree_blobs.tsv"
git --git-dir="$GD" -c core.autocrlf=false archive "$COMMIT" -- stack taniteval ':(exclude)stack/experiments' ':(exclude)taniteval/results' $FW | gzip -n -6 > "$OUT/${ARM}_$C12.tar.gz"
( cd "$OUT" && sha256sum "${ARM}_$C12.tar.gz" > "${ARM}_$C12.tar.gz.sha256" )
echo "ZZTHORTREEPACK arm=$ARM commit=$COMMIT blobs=$(wc -l < "$KIT/thor/blobs/${ARM}_tree_blobs.tsv") tar_bytes=$(wc -c < "$OUT/${ARM}_$C12.tar.gz") sha256=$(cut -c1-64 "$OUT/${ARM}_$C12.tar.gz.sha256")"
