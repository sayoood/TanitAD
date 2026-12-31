#!/usr/bin/env bash
# ship185.sh -- ADD185: ship the chain, its test, the W file, the expected tree (a byte copy of ADD184's), the dry render, ADD184's V2T_s0 argv fixture and the frozen card to the pod under /workspace/v8proof/a185 ONLY,
# compare sha256 of every file, check ADD184's tree_a184 (read-only, NOT re-sent) against expected_tree.json on the pod, run the chain selftest and the pod-side dry render (CPU only, writes a185/dry_podcheck) and compare it
# with the shipped dry render. PRESHIP=1 ships everything except the card (the card is not frozen yet). Nothing under a183 / a184 / run_a18x is written. The address is read from the address file and never printed.
# Ends "ZZ SHIP185 OK" or "ZZ SHIP185 FAIL". Usage: [PRESHIP=1] ship185.sh [PREREG_CARD_PATH]
set -u
export PATH="/usr/bin:/bin:$PATH"
F=/c/Users/Admin/freept/pod_a5k_direct.txt
H=$(grep "^host=" "$F" | cut -d= -f2 | tr -d ""); P=$(grep "^port=" "$F" | cut -d= -f2 | tr -d ""); U=$(grep "^user=" "$F" | cut -d= -f2 | tr -d "")
O="-i $HOME/.ssh/tanitad_pod -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30 -o ConnectTimeout=30"
V=/f/TanitAD-scratch/v8proof; C=$V/a185/code; R=/workspace/v8proof
CARD=${1:-$V/PREREG_V8F_PROOF_ADD185.md}
PRE=${PRESHIP:-}
pod() { ssh $O -p "$P" "$U@$H" "$1" < /dev/null; }
if [ -z "$PRE" ]; then
  [ -f "$CARD" ] || { echo "ZZ SHIP185 FAIL frozen card $CARD absent"; exit 1; }
fi
pod "set -e; test -d $R/a184/tree_a184/stack; test ! -e $R/run_a185 || test -f $R/run_a185/STOP.txt || test -f $R/run_a185/A185_CHAIN.DONE; mkdir -p $R/a185/code $R/a185/dry $R/a185/dry184" || { echo "ZZ SHIP185 FAIL pod dirs (ADD184 tree_a184 missing, or run_a185 is live)"; exit 1; }
u=$(pod "sha256sum $R/a180/probe/PROBE180_U2_RH_s0.pt | cut -c1-64")
[ "$u" = "03c9abe3ead900fe99713d458bebd68091f2f6bc5718bd123b1616f86b3d4f5b" ] || { echo "ZZ SHIP185 FAIL probe sha"; exit 1; }
LIST=$(mktemp)
T=$(printf '\t')
add() { printf '%s%s%s\n' "$1" "$T" "$2" >> "$LIST"; }
add "$C/a185_chain.py" "$R/a185/code/a185_chain.py"
add "$C/test_a185_chain.py" "$R/a185/code/test_a185_chain.py"
add "$C/PROBES_ADD185.json" "$R/a185/code/PROBES_ADD185.json"
add "$C/expected_tree.json" "$R/a185/code/expected_tree.json"
add "$C/fixtures/V2T_s0.argv.json" "$R/a185/dry184/V2T_s0.argv.json"
add "$C/dry/V2D_s0.argv.json" "$R/a185/dry/V2D_s0.argv.json"
add "$C/dry/V2Db_s0.argv.json" "$R/a185/dry/V2Db_s0.argv.json"
add "$C/dry/RENDER_ADD185.json" "$R/a185/dry/RENDER_ADD185.json"
if [ -z "$PRE" ]; then
  add "$CARD" "$R/a185/code/PREREG_V8F_PROOF_ADD185.md"
fi
while IFS="$T" read -r l r; do
  ssh $O -p "$P" "$U@$H" "cat > '$r'" < "$l" || { echo "ZZ SHIP185 FAIL send $(basename "$l")"; rm -f "$LIST"; exit 1; }
done < "$LIST"
cut -f1 "$LIST" | while IFS= read -r l; do sha256sum "$l" | cut -c1-64; done > "$LIST.l"
cut -f2 "$LIST" | ssh $O -p "$P" "$U@$H" 'while IFS= read -r f; do sha256sum "$f" | cut -c1-64; done' > "$LIST.r"
n=$(wc -l < "$LIST.l")
cmp -s "$LIST.l" "$LIST.r" || { echo "ZZ SHIP185 FAIL sha256 lists differ"; paste "$LIST.l" "$LIST.r" | awk '$1!=$2' | head; rm -f "$LIST" "$LIST.l" "$LIST.r"; exit 1; }
rm -f "$LIST" "$LIST.l" "$LIST.r"
pod "cd $R/a185/code && $R/venv/bin/python -P a185_chain.py --selftest" || { echo "ZZ SHIP185 FAIL chain selftest"; exit 1; }
pod "cd $R/a185/code && rm -rf $R/a185/dry_podcheck && $R/venv/bin/python -P a185_chain.py --dry $R/a185/dry_podcheck $R/run/argv/CTL_s0.argv.json $R/a185/dry184/V2T_s0.argv.json" || { echo "ZZ SHIP185 FAIL pod-side dry render"; exit 1; }
pod "cd $R/a185 && $R/venv/bin/python -P -c \"import json,sys; [sys.exit('differs: ' + f) for f in ('V2D_s0.argv.json','V2Db_s0.argv.json','RENDER_ADD185.json') if json.load(open('dry/' + f)) != json.load(open('dry_podcheck/' + f))]\"" || { echo "ZZ SHIP185 FAIL pod dry render differs from the shipped dry (parsed JSON)"; exit 1; }
ALLOW=0
CHK="import a185_chain as C, sys; b, m, k = C.tree_state(); wp = C.w_problems_now(); print('tree bad', b[:5], 'manifest', m[:12]); print('W problems', len(wp)); sys.exit(1 if b or (wp and not $ALLOW) else 0)"
pod "cd $R/a185/code && PYTHONPATH=. $R/venv/bin/python -P -c \"$CHK\"" || { echo "ZZ SHIP185 FAIL ADD184 tree_a184 differs from expected_tree.json or W problems (above)"; exit 1; }
[ -n "$PRE" ] && echo "ZZ SHIP185 PRESHIP: the card is not shipped yet; run ship185.sh <frozen card> before the launch"
echo "ZZ SHIP185 OK $n files sha256 equal; ADD184 tree_a184 = expected_tree.json (873 files); probe 03c9abe3 on the pod; pod-side dry render equal"
