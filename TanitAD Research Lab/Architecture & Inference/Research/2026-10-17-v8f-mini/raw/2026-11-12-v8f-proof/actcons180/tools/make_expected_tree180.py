"""make_expected_tree180.py A157_EXPECTED OUT -- the expected tree of tree_a180 = tree_a157's expected tree (a157/code/expected_tree.json, unedited) with the three ADD180 files:
  stack/scripts/v8f_mini_train.py        replaced (72d85ede -> the ADD180 trainer, patch_trainer180.py)
  stack/tanitad/models/act_cons_lvl.py   added
  stack/tests/test_v8f_act_cons_lvl.py   added
Refuses unless the A157 entry for the trainer is 72d85ede... (the ADD157 trainer) and the two new paths are absent from it. Pure JSON; run where the A157 file lives.
  python3 make_expected_tree180.py /workspace/v8proof/a157/code/expected_tree.json /workspace/v8proof/a180/code/expected_tree.json"""
import json, sys

DELTA = {
    "stack/scripts/v8f_mini_train.py": "6f5b007941ac8844461c211f36798bf7c0a7b69ab51255d1c9800092c105456f",
    "stack/tanitad/models/act_cons_lvl.py": None,      # filled from TREE_DELTA_ADD180.json
    "stack/tests/test_v8f_act_cons_lvl.py": None,
}


def main(src, out, delta_json=None):
    exp = json.load(open(src))
    assert exp["stack/scripts/v8f_mini_train.py"].startswith("72d85ede"), "the A157 expected tree does not carry the ADD157 trainer"
    d = dict(DELTA)
    if delta_json:
        d.update(json.load(open(delta_json)))
    assert all(v for v in d.values()), d
    for p in ("stack/tanitad/models/act_cons_lvl.py", "stack/tests/test_v8f_act_cons_lvl.py"):
        assert p not in exp, p
    exp.update(d)
    json.dump(exp, open(out, "w"), indent=1, sort_keys=True)
    print(f"wrote {out}: {len(exp)} files")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
