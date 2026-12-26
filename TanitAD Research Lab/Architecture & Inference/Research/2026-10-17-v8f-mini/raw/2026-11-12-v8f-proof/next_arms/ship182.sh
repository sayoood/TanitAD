#!/usr/bin/env bash
# ship182.sh -- ADD182: ship the chain, test, probes file, dry render and frozen card to the pod under a182/; the tree is ADD180's a180/tree_a180 (reused, the chain
# checks it against a180/code/expected_tree.json) and the probe is a180/probe/PROBE180_U2_RH_s0.pt (checked here by sha256). Compares sha256 of every shipped file.
# The address is read from the address file and never printed. Ends "ZZ SHIP182 OK" or "ZZ SHIP182 FAIL".
set -u
export PATH="/usr/bin:/bin:$PATH"
F=/c/Users/Admin/freept/pod_a5k_direct.txt
H=$(grep "^host=" "$F" | cut -d= -f2 | tr -d ""); P=$(grep "^port=" "$F" | cut -d= -f2 | tr -d ""); U=$(grep "^user=" "$F" | cut -d= -f2 | tr -d "")
O="-i $HOME/.ssh/tanitad_pod -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30 -o ConnectTimeout=30"
V=/f/TanitAD-scratch/v8proof; N=$V/next_arms; R=/workspace/v8proof
pod() { ssh $O -p "$P" "$U@$H" "$1" < /dev/null; }
pod "set -e; test -d $R/a180/tree_a180/stack; test -f $R/a180/code/expected_tree.json; test ! -e $R/run_a182; mkdir -p $R/a182/code $R/a182/dry" || { echo "ZZ SHIP182 FAIL pod dirs (tree_a180 missing or run_a182 exists)"; exit 1; }
u=$(pod "sha256sum $R/a180/probe/PROBE180_U2_RH_s0.pt | cut -c1-64")
[ "$u" = "03c9abe3ead900fe99713d458bebd68091f2f6bc5718bd123b1616f86b3d4f5b" ] || { echo "ZZ SHIP182 FAIL probe sha"; exit 1; }
LIST=$(mktemp)
{
  printf '%s\t%s\n' "$N/a182_chain.py" "$R/a182/code/a182_chain.py"
  printf '%s\t%s\n' "$N/test_a182_chain.py" "$R/a182/code/test_a182_chain.py"
  printf '%s\t%s\n' "$N/a182code/PROBES_ADD182.json" "$R/a182/code/PROBES_ADD182.json"
  printf '%s\t%s\n' "$V/PREREG_V8F_PROOF_ADD182.md" "$R/a182/code/PREREG_V8F_PROOF_ADD182.md"
  for f in "$N"/dry_add182/*.json; do printf '%s\t%s\n' "$f" "$R/a182/dry/$(basename "$f")"; done
} > "$LIST"
while IFS=$'\t' read -r l r; do
  ssh $O -p "$P" "$U@$H" "cat > '$r'" < "$l" || { echo "ZZ SHIP182 FAIL send $(basename "$l")"; rm -f "$LIST"; exit 1; }
done < "$LIST"
cut -f1 "$LIST" | while IFS= read -r l; do sha256sum "$l" | cut -c1-64; done > "$LIST.l"
cut -f2 "$LIST" | ssh $O -p "$P" "$U@$H" 'while IFS= read -r f; do sha256sum "$f" | cut -c1-64; done' > "$LIST.r"
n=$(wc -l < "$LIST.l")
cmp -s "$LIST.l" "$LIST.r" || { echo "ZZ SHIP182 FAIL sha256 lists differ"; paste "$LIST.l" "$LIST.r" | awk '$1!=$2' | head; rm -f "$LIST" "$LIST.l" "$LIST.r"; exit 1; }
rm -f "$LIST" "$LIST.l" "$LIST.r"
pod "cd $R/a182/code && $R/venv/bin/python -P a182_chain.py --selftest" || { echo "ZZ SHIP182 FAIL chain selftest"; exit 1; }
echo "ZZ SHIP182 OK $n files sha256 equal; probe 03c9abe3 on the pod"
