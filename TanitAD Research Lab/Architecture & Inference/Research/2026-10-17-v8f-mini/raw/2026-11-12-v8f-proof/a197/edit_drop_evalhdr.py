"""a197: drop the v8f_t1_eval.py header edit (the tool is sha-pinned by v8f_t1_speedsub.py and 3 others) and
restore that file to the base blob; adjust the new test file to match. argv: <tree> <base_eval_copy>"""
import shutil, sys
tree, base_eval = sys.argv[1], sys.argv[2]
shutil.copyfile(base_eval, f"{tree}/stack/scripts/v8f_t1_eval.py")
p = f"{tree}/stack/tests/test_v8f_o_speed_clamp.py"
s = open(p, encoding="utf-8", newline="").read()
reps = [
    ("-> v8f_t1_eval.py's built model + header.",
     "-> v8f_t1_eval.py's built model (the tool itself is unchanged: four scripts pin its sha256)."),
    ("  4. The evaluator (v8f_t1_eval.py) builds the bound from the checkpoint's cfg and stamps it in its header.",
     "  4. The evaluator (v8f_t1_eval.py, unchanged) builds the bound from the checkpoint's cfg; the cfg is the record."),
    ('    assert "o_speed_feat_clamp" not in heads["free"]["t1v8f"] and heads["bnd"]["t1v8f"]["o_speed_feat_clamp"] == X\n',
     '    assert "o_speed_feat_clamp" not in heads["free"]["t1v8f"] and "o_speed_feat_clamp" not in heads["bnd"]["t1v8f"], "the pinned tool\'s header is unchanged"\n'),
]
for a, b in reps:
    n = s.count(a)
    assert n == 1, (a[:60], n)
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
