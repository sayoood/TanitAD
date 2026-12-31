#!/bin/bash
# rejudge_tgp.sh -- MM 4a3d05, 2026-12-18, on Thor. Re-judge R10-H's refused G-LIVE / G-CKPT / G-EVAL on a SCRATCH copy of the
# launch tree with refcv9_perc_rig.r10_exemptions extended by refcv10_tgp.KEY_PREFIXES. The refused gate
# (gate_224b4290c76e_nt-r10s3h-s0, 11:42Z) is the RED arm: same smoke, unfixed file. Last line: ZZTGPFIX-<WHAT>.
set -u
NT=/home/nvidia/r8ns/nt; LT=$NT/launch_tree_r10s3_224b4290c76e; G=$NT/gate_224b4290c76e_nt-r10s3h-s0
S=$NT/scratch_tgpfix; PY=/home/nvidia/venvs/tanitad-train/bin/python
[ -e "$S" ] && { echo "ZZTGPFIX-REFUSED $S exists"; exit 3; }
mkdir -p "$S/out" && cp -a "$LT" "$S/tree" || { echo "ZZTGPFIX-REFUSED copy"; exit 3; }
F=$S/tree/stack/tanitad/refs/refcv9_perc_rig.py
"$PY" -I "$NT/tgpfix_patch_tgp_exempt.py" "$F" || { echo "ZZTGPFIX-REFUSED patch"; exit 3; }
diff <(cd "$LT" && cat stack/tanitad/refs/refcv9_perc_rig.py) "$F" | head -20
sed -e "s#$LT#$S/tree#g" -e "s#$G#$S/out#g" "$G/ctx.json" > "$S/ctx.json"
echo "ctx refs left to the old tree/gate: $(grep -c -e "$LT" -e "$G" "$S/ctx.json")"
cd "$S/tree" || exit 3
for ck in G-LIVE,G-CKPT G-EVAL; do PYTHONPATH="$S/tree/stack:$S/tree/taniteval" "$PY" stack/scripts/launch_gate.py check --ctx "$S/ctx.json" --checks "$ck" >> "$S/check.log" 2>&1; echo "check $ck rc $?"; done
for c in G-LIVE G-CKPT G-EVAL; do
  "$PY" -I -c 'import json, sys; d = json.load(open(sys.argv[1])); print(sys.argv[2], d.get("status"), str(d.get("reasons"))[:700])' "$S/out/evidence/$c.json" "$c" 2>&1 | tail -n 1
done
echo ZZTGPFIX-DONE
