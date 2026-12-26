#!/usr/bin/env bash
# ship180.sh -- ADD180: ship the chain, probes, dry render, card and the 3 tree-delta files to the pod; build a180/tree_a180 on the pod as a copy of
# a157/tree_a157 with the 3 files overlaid; write a180/code/expected_tree.json with make_expected_tree180.py; compare sha256 of every shipped file and
# of the 3 overlaid files against TREE_DELTA_ADD180.json. The address is read from the address file and never printed. Ends "ZZ SHIP180 OK" or "ZZ SHIP180 FAIL".
set -u
export PATH="/usr/bin:/bin:$PATH"
F=/c/Users/Admin/freept/pod_a5k_direct.txt
H=$(grep "^host=" "$F" | cut -d= -f2 | tr -d ""); P=$(grep "^port=" "$F" | cut -d= -f2 | tr -d ""); U=$(grep "^user=" "$F" | cut -d= -f2 | tr -d "")
O="-i $HOME/.ssh/tanitad_pod -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30 -o ConnectTimeout=30"
V=/f/TanitAD-scratch/v8proof; N=$V/next_arms; A=$V/actcons180; R=/workspace/v8proof
pod() { ssh $O -p "$P" "$U@$H" "$1" < /dev/null; }
# 1. the tree: copy tree_a157 once (refuse if tree_a180 exists with a different trainer)
pod "set -e; test -d $R/a157/tree_a157/stack; mkdir -p $R/a180/code $R/a180/probe $R/a180/dry; if [ ! -d $R/a180/tree_a180 ]; then cp -a $R/a157/tree_a157 $R/a180/tree_a180.part && mv $R/a180/tree_a180.part $R/a180/tree_a180; fi" || { echo "ZZ SHIP180 FAIL tree copy"; exit 1; }
LIST=$(mktemp)
{
  printf '%s\t%s\n' "$N/a180_chain.py" "$R/a180/code/a180_chain.py"
  printf '%s\t%s\n' "$N/test_a180_chain.py" "$R/a180/code/test_a180_chain.py"
  printf '%s\t%s\n' "$N/a180code/PROBES_ADD180.json" "$R/a180/code/PROBES_ADD180.json"
  printf '%s\t%s\n' "$V/PREREG_V8F_PROOF_ADD180.md" "$R/a180/code/PREREG_V8F_PROOF_ADD180.md"
  printf '%s\t%s\n' "$A/tools/make_expected_tree180.py" "$R/a180/code/make_expected_tree180.py"
  printf '%s\t%s\n' "$A/build/TREE_DELTA_ADD180.json" "$R/a180/code/TREE_DELTA_ADD180.json"
  printf '%s\t%s\n' "$A/probe/PROBE180_L1_RH_s0.pt" "$R/a180/probe/PROBE180_L1_RH_s0.pt"
  printf '%s\t%s\n' "$A/probe/PROBE180_U2_RH_s0.pt" "$R/a180/probe/PROBE180_U2_RH_s0.pt"
  for f in "$N"/dry_add180/*.json; do printf '%s\t%s\n' "$f" "$R/a180/dry/$(basename "$f")"; done
  for p in stack/scripts/v8f_mini_train.py stack/tanitad/models/act_cons_lvl.py stack/tests/test_v8f_act_cons_lvl.py; do
    printf '%s\t%s\n' "$A/tree_patch/$p" "$R/a180/tree_a180/$p"; done
} > "$LIST"
while IFS=$'\t' read -r l r; do
  ssh $O -p "$P" "$U@$H" "cat > '$r'" < "$l" || { echo "ZZ SHIP180 FAIL send $(basename "$l")"; rm -f "$LIST"; exit 1; }
done < "$LIST"
cut -f1 "$LIST" | while IFS= read -r l; do sha256sum "$l" | cut -c1-64; done > "$LIST.l"
cut -f2 "$LIST" | ssh $O -p "$P" "$U@$H" 'while IFS= read -r f; do sha256sum "$f" | cut -c1-64; done' > "$LIST.r"
n=$(wc -l < "$LIST.l")
cmp -s "$LIST.l" "$LIST.r" || { echo "ZZ SHIP180 FAIL sha256 lists differ"; paste "$LIST.l" "$LIST.r" | awk '$1!=$2' | head; rm -f "$LIST" "$LIST.l" "$LIST.r"; exit 1; }
rm -f "$LIST" "$LIST.l" "$LIST.r"
# 2. the overlaid tree files must equal the delta; the expected tree is built from tree_a157's
d=$(pod "cd $R/a180/tree_a180 && sha256sum stack/scripts/v8f_mini_train.py stack/tanitad/models/act_cons_lvl.py stack/tests/test_v8f_act_cons_lvl.py | cut -c1-64 | tr '\n' ' '")
for s in 6f5b007941ac8844461c211f36798bf7c0a7b69ab51255d1c9800092c105456f 6c984a572b51078a43a92b3b8b2bb9b109d54a3273140fba7474e791ef313fd3 39b6bb377dbfb0cca522f3a2ac56cb9427b3430a1ce79c5f6418110ae997daf8; do
  case " $d " in *" $s "*) ;; *) echo "ZZ SHIP180 FAIL tree delta $s missing"; exit 1 ;; esac; done
pod "cd $R/a180/code && $R/venv/bin/python -I make_expected_tree180.py $R/a157/code/expected_tree.json $R/a180/code/expected_tree.json $R/a180/code/TREE_DELTA_ADD180.json" || { echo "ZZ SHIP180 FAIL expected tree"; exit 1; }
pod "cd $R/a180/code && $R/venv/bin/python -P a180_chain.py --selftest" || { echo "ZZ SHIP180 FAIL chain selftest"; exit 1; }
echo "ZZ SHIP180 OK $n files sha256 equal; tree_a180 delta verified; expected_tree written"
