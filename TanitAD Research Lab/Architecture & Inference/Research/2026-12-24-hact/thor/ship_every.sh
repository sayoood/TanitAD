#!/bin/bash
# ship_every.sh = ship_tp.sh for the arm Uf0 (COMMIT.every)
# clean tree of a landed commit on Thor (only the files that differ from tree_base travel), hash from git checked there; then the suite check
set -e; C=$1; C12=${C:0:12}; B=$(cat /f/TanitAD-scratch/hact/w/TIP); GD=/c/Users/Admin/tanitad-push/.git; D=/f/TanitAD-scratch/hact/w
WT=$(/c/Users/Admin/venvs/tanitad/Scripts/python.exe -I -X utf8 F:/TanitAD-scratch/hact/w/tree_sha.py $C 2>/dev/null | cut -d' ' -f1); echo want $WT
git --git-dir $GD diff --name-status $B $C -- stack taniteval | tee $D/every_changed.txt | cut -c1-120; ! grep -qv "^[AM]" $D/every_changed.txt
cut -f2 $D/every_changed.txt > $D/every_changed_names.txt
git --git-dir $GD -c core.autocrlf=false archive --format=tar $C $(cat $D/every_changed_names.txt) | ssh tanitad-thor "cd /home/nvidia/hact && [ ! -e tree_$C12 ] && cp -al tree_base tree_$C12 && tar xf - -C tree_$C12 && echo $C > COMMIT.new && echo $WT > WANT_$C12 && /home/nvidia/venvs/tanitad-train/bin/python -B -c \"
import sys; sys.path[:0]=['tree_$C12/stack/scripts','tree_$C12/stack']
import launch_gate as L; d=L.tree_digest(L.tree_manifest('tree_$C12')); print('thor', d, d=='$WT'); sys.exit(d!='$WT')\" && mv COMMIT.new COMMIT.every"
