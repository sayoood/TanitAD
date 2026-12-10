#!/usr/bin/env bash
# ship184.sh -- ADD184: ship the chain, its test, the W file, RHO_A184.json, the expected tree, the dry render, the ADD182 U2D30 argv fixture and the frozen card to the pod under a184/, compare sha256 of every
# file, check tree_a184 against expected_tree.json on the pod, run the chain selftest. Run ONLY after freeze_w184.py (the chain refuses placeholders) and ship_tree184_pod.sh (the tree).
# PRESHIP=1 ships only the chain, its test, the (placeholder) W file, expected_tree.json and the U2D30 fixture, and checks the tree + selftest: no W / rho / dry render / card is needed (nothing can run: the chain refuses).
# The address is read from the address file and never printed. Ends "ZZ SHIP184 OK" or "ZZ SHIP184 FAIL". Usage: [PRESHIP=1] ship184.sh [PREREG_CARD_PATH]
set -u
export PATH="/usr/bin:/bin:$PATH"
F=/c/Users/Admin/freept/pod_a5k_direct.txt
H=$(grep "^host=" "$F" | cut -d= -f2 | tr -d ""); P=$(grep "^port=" "$F" | cut -d= -f2 | tr -d ""); U=$(grep "^user=" "$F" | cut -d= -f2 | tr -d "")
O="-i $HOME/.ssh/tanitad_pod -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30 -o ConnectTimeout=30"
V=/f/TanitAD-scratch/v8proof; C=$V/a184/code; R=/workspace/v8proof
CARD=${1:-$V/PREREG_V8F_PROOF_ADD184.md}
PRE=${PRESHIP:-}
pod() { ssh $O -p "$P" "$U@$H" "$1" < /dev/null; }
if [ -z "$PRE" ]; then
  grep -q "@@FILL" "$C/PROBES_ADD184.json" && { echo "ZZ SHIP184 FAIL PROBES_ADD184.json still carries @@FILL placeholders (run freeze_w184.py)"; exit 1; }
  [ -f "$CARD" ] || { echo "ZZ SHIP184 FAIL frozen card $CARD absent"; exit 1; }
fi
pod "set -e; test -d $R/a184/tree_a184/stack; test ! -e $R/run_a184 || test -f $R/run_a184/STOP.txt || test -f $R/run_a184/A184_CHAIN.DONE; mkdir -p $R/a184/code $R/a184/dry $R/a184/dry182" || { echo "ZZ SHIP184 FAIL pod dirs (tree_a184 missing; ship_tree184_pod.sh first)"; exit 1; }
u=$(pod "sha256sum $R/a180/probe/PROBE180_U2_RH_s0.pt | cut -c1-64")
[ "$u" = "03c9abe3ead900fe99713d458bebd68091f2f6bc5718bd123b1616f86b3d4f5b" ] || { echo "ZZ SHIP184 FAIL probe sha"; exit 1; }
LIST=$(mktemp)
T=$(printf '\t')
add() { printf '%s%s%s\n' "$1" "$T" "$2" >> "$LIST"; }
add "$C/a184_chain.py" "$R/a184/code/a184_chain.py"
add "$C/test_a184_chain.py" "$R/a184/code/test_a184_chain.py"
add "$C/PROBES_ADD184.json" "$R/a184/code/PROBES_ADD184.json"
add "$C/expected_tree.json" "$R/a184/code/expected_tree.json"
add "$C/fixtures/U2D30_s0.argv.json" "$R/a184/dry182/U2D30_s0.argv.json"
if [ -z "$PRE" ]; then
  add "$C/RHO_A184.json" "$R/a184/code/RHO_A184.json"
  add "$C/dry/V2T_s0.argv.json" "$R/a184/dry/V2T_s0.argv.json"
  add "$C/dry/V2Tb_s0.argv.json" "$R/a184/dry/V2Tb_s0.argv.json"
  add "$C/dry/RENDER_ADD184.json" "$R/a184/dry/RENDER_ADD184.json"
  add "$CARD" "$R/a184/code/PREREG_V8F_PROOF_ADD184.md"
fi
while IFS="$T" read -r l r; do
  ssh $O -p "$P" "$U@$H" "cat > '$r'" < "$l" || { echo "ZZ SHIP184 FAIL send $(basename "$l")"; rm -f "$LIST"; exit 1; }
done < "$LIST"
cut -f1 "$LIST" | while IFS= read -r l; do sha256sum "$l" | cut -c1-64; done > "$LIST.l"
cut -f2 "$LIST" | ssh $O -p "$P" "$U@$H" 'while IFS= read -r f; do sha256sum "$f" | cut -c1-64; done' > "$LIST.r"
n=$(wc -l < "$LIST.l")
cmp -s "$LIST.l" "$LIST.r" || { echo "ZZ SHIP184 FAIL sha256 lists differ"; paste "$LIST.l" "$LIST.r" | awk '$1!=$2' | head; rm -f "$LIST" "$LIST.l" "$LIST.r"; exit 1; }
rm -f "$LIST" "$LIST.l" "$LIST.r"
pod "cd $R/a184/code && $R/venv/bin/python -P a184_chain.py --selftest" || { echo "ZZ SHIP184 FAIL chain selftest"; exit 1; }
ALLOW=0; [ -n "$PRE" ] && ALLOW=1
CHK="import a184_chain as C, sys; b, m, k = C.tree_state(); wp = C.w_problems_now(); print('tree bad', b[:5], 'manifest', m[:12]); print('W problems', len(wp)); sys.exit(1 if b or (wp and not $ALLOW) else 0)"
pod "cd $R/a184/code && PYTHONPATH=. $R/venv/bin/python -P -c \"$CHK\"" || { echo "ZZ SHIP184 FAIL tree_a184 differs from expected_tree.json or W problems (above)"; exit 1; }
[ -n "$PRE" ] && echo "ZZ SHIP184 PRESHIP: no W / rho / card shipped; the chain REFUSES to render until freeze_w184.py + ship184.sh"
echo "ZZ SHIP184 OK $n files sha256 equal; tree_a184 = expected_tree.json (873 files); probe 03c9abe3 on the pod"
