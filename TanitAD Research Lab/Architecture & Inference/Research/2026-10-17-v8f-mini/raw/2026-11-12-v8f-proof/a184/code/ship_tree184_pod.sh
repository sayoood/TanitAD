#!/usr/bin/env bash
# ship_tree184_pod.sh -- create /workspace/v8proof/a184/tree_a184 on the pod = a180/tree_a180 (copied, the original untouched) + the ADD184 files, sha-compared. Address never printed.
set -u
export PATH="/usr/bin:/bin:$PATH"
F=/c/Users/Admin/freept/pod_a5k_direct.txt
H=$(grep "^host=" "$F" | cut -d= -f2 | tr -d ""); P=$(grep "^port=" "$F" | cut -d= -f2 | tr -d ""); U=$(grep "^user=" "$F" | cut -d= -f2 | tr -d "")
O="-i $HOME/.ssh/tanitad_pod -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30 -o ConnectTimeout=30"
V=/f/TanitAD-scratch/v8proof/a184; R=/workspace/v8proof
pod() { ssh $O -p "$P" "$U@$H" "$1" < /dev/null; }
pod "set -e; mkdir -p $R/a184/code $R/a184/tools $R/a184/calib; test -d $R/a180/tree_a180/stack; test -d $R/a184/tree_a184 || cp -r $R/a180/tree_a180 $R/a184/tree_a184; test -d $R/a184/tree_a184/stack" || { echo "ZZ SHIP184T FAIL tree copy"; exit 1; }
FILES="stack/scripts/v8f_mini_train.py stack/tanitad/models/act_cons_lvl.py stack/tanitad/models/act_cons_vec.py stack/tests/test_v8f_act_cons_vec.py"
for f in $FILES; do
  ssh $O -p "$P" "$U@$H" "cat > '$R/a184/tree_a184/$f'" < "$V/tree_a184/$f" || { echo "ZZ SHIP184T FAIL send $f"; exit 1; }
done
for f in $FILES; do
  l=$(sha256sum "$V/tree_a184/$f" | cut -c1-64); r=$(pod "sha256sum $R/a184/tree_a184/$f | cut -c1-64")
  [ "$l" = "$r" ] || { echo "ZZ SHIP184T FAIL sha $f"; exit 1; }
done
for f in tools/rho184.py tools/u2d30_argv.json; do
  ssh $O -p "$P" "$U@$H" "cat > '$R/a184/$f'" < "$V/$f" || { echo "ZZ SHIP184T FAIL send $f"; exit 1; }
  l=$(sha256sum "$V/$f" | cut -c1-64); r=$(pod "sha256sum $R/a184/$f | cut -c1-64")
  [ "$l" = "$r" ] || { echo "ZZ SHIP184T FAIL sha $f"; exit 1; }
done
echo "ZZ SHIP184T OK"
