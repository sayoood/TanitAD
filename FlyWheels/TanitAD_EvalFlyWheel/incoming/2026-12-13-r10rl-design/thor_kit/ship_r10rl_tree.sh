#!/usr/bin/env bash
# ship_r10rl_tree.sh -- commit C's stack/ + taniteval/ + the FlyWheels suites boot8.py imports -> Thor nt/launch_tree_r10rl_<c12> (MM 2026-12-16, D-R10RL-THORWIRE-1).
# The gate's tree manifest covers stack/ + taniteval/ only, so the FlyWheels folders do not change the bound tree.  usage: bash ship_r10rl_tree.sh <C 40-hex>
# Last line ZZR10RLSHIP-OK | ZZR10RLSHIP-REFUSED.  Writes only the new tree on Thor; deletes only its own two tarballs (logged).
set -u
C="${1:?commit}"; C12="${C:0:12}"; MIR=C:/Users/Admin/tanitad-push; H=tanitad-thor-wifi; NT=/home/nvidia/r8ns/nt; D=C:/Users/Admin/r10rl_ship; TAR=r10rl_tree_$C12.tar; LT=launch_tree_r10rl_$C12
I=FlyWheels/TanitAD_EvalFlyWheel/incoming
PATHS=(stack taniteval $I/2026-09-19-navsim-refcv4b-bridge/code $I/2026-09-23-refcv6-standard-tests/navsim/code $I/2026-09-23-refcv6-standard-tests/navsim/tests
       $I/2026-09-23-refcv6-standard-tests/navsim/raw/inputs $I/2026-09-28-refcv7-standard-tests/battery/code $I/2026-09-28-refcv7-standard-tests/navsim/code
       $I/2026-09-28-refcv7-standard-tests/navsim/tests)
refuse() { echo "ZZR10RLSHIP-REFUSED $*"; exit 3; }
rsh() { ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 "$H" "$@" | tr -d '\r'; }
[ "${#C}" = 40 ] || refuse "give all 40 characters"
TIP=$(git -C $MIR ls-remote origin agent/arch-inf-20260803 | cut -f1); git -C $MIR merge-base --is-ancestor "$C" "$TIP" || refuse "$C is not on the pushed branch (tip $TIP)"
[ "$(rsh "test -e $NT/$LT && echo EXISTS || echo FREE")" = FREE ] || refuse "$NT/$LT exists already"
free=$(rsh "df -BG --output=avail $NT | tail -n 1 | tr -dc 0-9"); [ "${free:-0}" -ge 21 ] || refuse "Thor has ${free} GB free (< 21)"
mkdir -p $D && cd $D || refuse "no $D"
git -C $MIR -c core.autocrlf=false archive "$C" "${PATHS[@]}" -o "$D/$TAR" || refuse archive
L=$(sha256sum < $TAR | cut -d' ' -f1); scp -q -o BatchMode=yes $TAR $H:$NT/ || refuse scp
[ "$L" = "$(rsh "sha256sum < $NT/$TAR" | cut -d' ' -f1)" ] || refuse "sha256 differs after the copy (left: $NT/$TAR)"
want=$(git -C $MIR ls-tree -r --name-only "$C" -- "${PATHS[@]}" | wc -l)
o=$(rsh "cd $NT && mkdir $LT && tar -xf $TAR -C $LT && echo files=\$(find $LT -type f | wc -l) && echo $C > $LT/COMMIT.txt && rm $NT/$TAR && echo TAR-GONE")
echo "$o"; case "$(echo $o)" in "files=$want TAR-GONE") ;; *) refuse "Thor unpack: want files=$want and TAR-GONE";; esac
for f in stack/scripts/r10rl_prelaunch.sh stack/scripts/launch_gate.py stack/scripts/probe_bridge.json stack/ops/runs.d/nt-r10rl-s0.argv.json stack/ops/runs.d/nt-r10rl-veto-s0.argv.json stack/ops/runs.d/nt-r10rl-veto-s1.argv.json; do
  a=$(git -C $MIR show "$C:$f" | sha256sum | cut -c1-64); [ "$a" = "$(rsh "sha256sum < $NT/$LT/$f" | cut -c1-64)" ] || refuse "$f differs from the commit"; echo "SHA-SAME $f"; done
rm "$D/$TAR"; echo "$(date -u +%FT%TZ) DELETED $D/$TAR and Thor $NT/$TAR: shipping tarballs, sha256 verified, source is git $C" >> C:/Users/Admin/r10scr_gate/delete_log_20261208.txt
echo "ZZR10RLSHIP-OK $C -> $NT/$LT"
