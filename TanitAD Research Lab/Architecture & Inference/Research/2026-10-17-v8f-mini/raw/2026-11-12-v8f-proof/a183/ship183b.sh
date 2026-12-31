#!/usr/bin/env bash
# ship183b.sh -- ADD183 AM1: ship the chain copy, its test and the amendment to a183/code on the pod; sha256 compare; selftest, tree check, dry render and tests on the pod CPU.
# The address is read from the address file and never printed. Ends "ZZ SHIP183B OK" or "ZZ SHIP183B FAIL".
set -u
export PATH="/usr/bin:/bin:$PATH"
PS=/f/TanitAD-scratch/v8proof/pod/pssh.sh
V=/f/TanitAD-scratch/v8proof; A=$V/a183; Q=/workspace/v8proof/a183
pod() { bash $PS "$1" < /dev/null; }
pod "test -d $Q/tree_a183/stack && test -d /workspace/v8proof/run_a183" || { echo "ZZ SHIP183B FAIL pod dirs"; exit 1; }
for l in "$A/code/a183b_chain.py" "$A/code/test_a183b_chain.py" "$V/PREREG_V8F_PROOF_ADD183_AM1.md"; do
  b=$(basename "$l")
  bash $PS "cat > '$Q/code/$b'" < "$l" || { echo "ZZ SHIP183B FAIL send $b"; exit 1; }
  x=$(sha256sum "$l" | cut -c1-64); y=$(pod "sha256sum '$Q/code/$b' | cut -c1-64" | tr -d '\r')
  [ "$x" = "$y" ] || { echo "ZZ SHIP183B FAIL sha256 $b"; exit 1; }
done
PYP="CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 nice -n 10 /workspace/v8proof/venv/bin/python -P"
pod "cd $Q/code && $PYP a183b_chain.py --selftest && $PYP a183b_chain.py --check-tree && $PYP -m pytest -q test_a183b_chain.py -p no:cacheprovider 2>&1 | tail -1" || { echo "ZZ SHIP183B FAIL pod checks"; exit 1; }
echo "ZZ SHIP183B OK"
