#!/bin/bash
# Every form of the two heads that the cards name, from their stored scores. nt2_forms.sh DIR SET F0 F1 : makes F.j (joint), F0c, F1c (careful) and F.jc (joint of the careful ones), only what is missing.
. /home/nvidia/hact/env.sh; d=$1; s=$2; a=$3; b=$4; j=${a%?}j; m() { mv "$1.tmp.npz" "$1"; }
[ -s $d/${j}_$s.npz ] || { $PY $H/nt2_joint.py $d/${j}_$s.npz.tmp.npz $d/${a}_$s.npz $d/${b}_$s.npz && m $d/${j}_$s.npz; } || exit 1
for n in $a $b; do [ -s $d/${n}c_$s.npz ] || { $PY $H/nt2_careful.py $d/${n}c_$s.npz.tmp.npz $d/${n}_$s.npz $H/runs2/$n && m $d/${n}c_$s.npz; } || exit 1; done
[ -s $d/${j}c_$s.npz ] || { $PY $H/nt2_joint.py $d/${j}c_$s.npz.tmp.npz $d/${a}c_$s.npz $d/${b}c_$s.npz && m $d/${j}c_$s.npz; } || exit 1
