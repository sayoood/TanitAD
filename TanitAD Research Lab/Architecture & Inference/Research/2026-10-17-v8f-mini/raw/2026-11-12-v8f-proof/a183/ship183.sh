#!/usr/bin/env bash
# ship183.sh -- ADD183: build /workspace/v8proof/a183 on the pod (CPU only, no GPU, nothing outside a183): tree_a183 = a copy of the pod's tree_b2 (read-only source) + the ADD183 trainer and its test, the chain, its test,
# expected_tree.json, the fixtures and the dry render; sha256 compare of every shipped file; the whole tree checked against expected_tree.json; the chain selftest, the pod CPU test run and a pod-side dry render
# compared byte for byte with the shipped one. The address is read from the address file and never printed. Ends "ZZ SHIP183 OK" or "ZZ SHIP183 FAIL".
# usage: bash ship183.sh [CARD_FILE]   (the frozen card is shipped under a183/code/ when given)
set -u
export PATH="/usr/bin:/bin:$PATH"
F=/c/Users/Admin/freept/pod_a5k_direct.txt
H=$(grep "^host=" "$F" | cut -d= -f2 | tr -d "\r"); P=$(grep "^port=" "$F" | cut -d= -f2 | tr -d "\r"); U=$(grep "^user=" "$F" | cut -d= -f2 | tr -d "\r")
O="-i $HOME/.ssh/tanitad_pod -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30 -o ConnectTimeout=30"
V=/f/TanitAD-scratch/v8proof; A=$V/a183; R=/workspace/v8proof; Q=$R/a183
pod() { ssh $O -p "$P" "$U@$H" "$1" < /dev/null; }
pod "set -e; test -d $R/tree_b2/stack; test -d $R/add176/full/argv; test -f $R/rh/RH_s0/ckpt_last.pt; test ! -e $R/run_a183" || { echo "ZZ SHIP183 FAIL pod dirs (tree_b2 / add176 argv / RH missing, or run_a183 exists)"; exit 1; }
pod "mkdir -p $Q/code/fixtures $Q/dry; if [ ! -d $Q/tree_a183/stack ]; then nice -n 10 cp -a $R/tree_b2 $Q/tree_a183 && find $Q/tree_a183 -name __pycache__ -prune -exec rm -rf {} + ; echo copied tree_b2; else echo tree_a183 exists; fi" || { echo "ZZ SHIP183 FAIL tree copy"; exit 1; }
LIST=$(mktemp)
{
  printf '%s\t%s\n' "$A/tree_a183/stack/scripts/v8f_mini_train.py" "$Q/tree_a183/stack/scripts/v8f_mini_train.py"
  printf '%s\t%s\n' "$A/tree_a183/stack/tests/test_v8f_train_only.py" "$Q/tree_a183/stack/tests/test_v8f_train_only.py"
  for f in a183_chain.py test_a183_chain.py expected_tree.json mk_expected_tree.py; do printf '%s\t%s\n' "$A/code/$f" "$Q/code/$f"; done
  for f in "$A"/code/fixtures/*; do printf '%s\t%s\n' "$f" "$Q/code/fixtures/$(basename "$f")"; done
  for f in "$A"/dry/*; do printf '%s\t%s\n' "$f" "$Q/dry/$(basename "$f")"; done
  [ -n "${1:-}" ] && printf '%s\t%s\n' "$1" "$Q/code/$(basename "$1")"
} > "$LIST"
while IFS=$'\t' read -r l r; do
  ssh $O -p "$P" "$U@$H" "cat > '$r'" < "$l" || { echo "ZZ SHIP183 FAIL send $(basename "$l")"; rm -f "$LIST"; exit 1; }
done < "$LIST"
cut -f1 "$LIST" | while IFS= read -r l; do sha256sum "$l" | cut -c1-64; done > "$LIST.l"
cut -f2 "$LIST" | ssh $O -p "$P" "$U@$H" 'while IFS= read -r f; do sha256sum "$f" | cut -c1-64; done' > "$LIST.r"
n=$(wc -l < "$LIST.l")
cmp -s "$LIST.l" "$LIST.r" || { echo "ZZ SHIP183 FAIL sha256 lists differ"; paste "$LIST.l" "$LIST.r" | awk '$1!=$2' | head; rm -f "$LIST" "$LIST.l" "$LIST.r"; exit 1; }
rm -f "$LIST" "$LIST.l" "$LIST.r"
PYP="CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 nice -n 10 $R/venv/bin/python -P"
pod "cd $Q/code && $PYP a183_chain.py --selftest" || { echo "ZZ SHIP183 FAIL chain selftest"; exit 1; }
pod "cd $Q/code && $PYP a183_chain.py --check-tree" || { echo "ZZ SHIP183 FAIL tree differs from expected_tree.json"; exit 1; }
pod "cd $Q/code && rm -rf $Q/dry_pod && $PYP a183_chain.py --dry $Q/dry_pod > /dev/null && for f in $Q/dry/*; do cmp -s \$f $Q/dry_pod/\$(basename \$f) || { echo DIFF \$f; exit 1; }; done; echo pod-side dry render equals the shipped one" || { echo "ZZ SHIP183 FAIL pod dry render differs"; exit 1; }
pod "cd $Q/code && $PYP -m pytest -q test_a183_chain.py -p no:cacheprovider 2>&1 | tail -2" || { echo "ZZ SHIP183 FAIL pod chain tests"; exit 1; }
echo "ZZ SHIP183 OK $n files sha256 equal; tree_a183 = tree_b2 + 2 files"
