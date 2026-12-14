#!/usr/bin/env bash
# r10s3_ship_tree.sh -- RUNBOOK_R10S3_LAUNCH sec. 2 to 3: commit C's stack/ + taniteval/ -> Thor nt/launch_tree_r10s3_<c12> (its own NEW tree; no other tree is touched). MM 4a3d05, 2026-12-14.
# usage: bash r10s3_ship_tree.sh <C 40-hex>      Disk and network only on Thor.  Last line ZZR10S3SHIP-OK | ZZR10S3SHIP-REFUSED.
set -u
C="${1:?commit}"; C12="${C:0:12}"; MIR=C:/Users/Admin/tanitad-push; H=tanitad-thor-wifi; NT=/home/nvidia/r8ns/nt; D=C:/Users/Admin/r10s3_ship; TAR=r10s3_tree_$C12.tar; LT=launch_tree_r10s3_$C12
refuse() { echo "ZZR10S3SHIP-REFUSED $*"; exit 3; }
rsh() { ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 "$H" "$@" | tr -d '\r'; }
[ "${#C}" = 40 ] || refuse "give all 40 characters"
TIP=$(git -C $MIR ls-remote origin agent/arch-inf-20260803 | cut -f1); git -C $MIR merge-base --is-ancestor "$C" "$TIP" || refuse "$C is not on the pushed branch (tip $TIP)"
[ "$(rsh "test -e $NT/$LT && echo EXISTS || echo FREE")" = FREE ] || refuse "$NT/$LT exists already"
free=$(rsh "df -BG --output=avail $NT | tail -n 1 | tr -dc 0-9"); [ "${free:-0}" -ge 21 ] || refuse "Thor has ${free} GB free (< 21: tree ~0.5, suite, bind and gate files, then the fire needs 20)"
mkdir -p $D && cd $D || refuse "no $D"
git -C $MIR -c core.autocrlf=false archive "$C" stack taniteval -o "$D/$TAR" || refuse archive
L=$(sha256sum < $TAR | cut -d' ' -f1); scp -q -o BatchMode=yes $TAR $H:$NT/ || refuse scp
[ "$L" = "$(rsh "sha256sum < $NT/$TAR" | cut -d' ' -f1)" ] || refuse "sha256 differs after the copy (left: $NT/$TAR)"
want=$(git -C $MIR ls-tree -r --name-only "$C" -- stack taniteval | wc -l)
o=$(rsh "cd $NT && mkdir $LT && tar -xf $TAR -C $LT && n=\$(find $LT/stack $LT/taniteval -type f | wc -l) && echo files=\$n && for f in stack/tanitad/configs/refcv8_join_label_defects_train4572.json stack/tanitad/configs/refcv8_nt/nt_heldout.json; do cmp -s launch_tree/\$f $LT/\$f && echo SAME || echo DIFF \$f; done; rm $NT/$TAR && echo TAR-GONE")
echo "$o"; case "$(echo $o)" in "files=$want SAME SAME TAR-GONE") ;; *) refuse "Thor unpack: want files=$want, two SAME, TAR-GONE";; esac
for f in stack/scripts/r10s3_prelaunch.sh stack/scripts/launch_gate.py stack/ops/runs.d/nt-r10s3h-s0.argv.json stack/ops/runs.d/nt-r10s3f-s0.argv.json; do
  a=$(git -C $MIR show "$C:$f" | sha256sum | cut -c1-64); [ "$a" = "$(rsh "sha256sum < $NT/$LT/$f" | cut -c1-64)" ] || refuse "$f differs from the commit"; echo "SHA-SAME $f"; done
rm "$D/$TAR"; echo "$(date -u +%FT%TZ) DELETED $D/$TAR and Thor $NT/$TAR: shipping tarballs, sha256 verified, source is git $C" >> C:/Users/Admin/r10scr_gate/delete_log_20261208.txt
echo "ZZR10S3SHIP-OK $C -> $NT/$LT"
