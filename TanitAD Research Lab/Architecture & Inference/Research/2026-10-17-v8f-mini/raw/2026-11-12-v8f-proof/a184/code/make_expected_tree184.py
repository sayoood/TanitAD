"""make_expected_tree184.py A180_EXPECTED TREE184 OUT -- the expected tree of tree_a184 = tree_a180's expected tree (a180/code/expected_tree.json, 871 files) with the ADD184 files:
  stack/scripts/v8f_mini_train.py          replaced (6f5b0079 -> the ADD184 trainer)
  stack/tanitad/models/act_cons_lvl.py     replaced (6c984a57 -> the dispatch with `target`)
  stack/tanitad/models/act_cons_vec.py     added
  stack/tests/test_v8f_act_cons_vec.py     added
The new shas are READ from TREE184's files. Refuses unless the A180 entries are the ADD180 ones and the two new paths are absent. Pure JSON + file reads.
  python -I make_expected_tree184.py a184/code/expected_tree180.json a184/tree_a184 a184/code/expected_tree.json"""
import hashlib, json, sys
src, tree, out = sys.argv[1:4]
exp = json.load(open(src))
assert exp["stack/scripts/v8f_mini_train.py"].startswith("6f5b0079") and exp["stack/tanitad/models/act_cons_lvl.py"].startswith("6c984a57"), "not the ADD180 expected tree"
new = ("stack/tanitad/models/act_cons_vec.py", "stack/tests/test_v8f_act_cons_vec.py")
assert not any(p in exp for p in new)
sha = lambda p: hashlib.sha256(open(f"{tree}/{p}", "rb").read()).hexdigest()
n0 = len(exp)
for p in ("stack/scripts/v8f_mini_train.py", "stack/tanitad/models/act_cons_lvl.py") + new:
    exp[p] = sha(p)
assert len(exp) == n0 + 2
json.dump(exp, open(out, "w"), indent=1, sort_keys=True)
print(f"wrote {out}: {len(exp)} files; changed 2, added 2")
