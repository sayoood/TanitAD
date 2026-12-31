"""a197: resolve the 3-way merge of the o-speed-clamp patch onto 3e264bbf (the ADD194 run tree).
argv: <m3e dir>. Reads <f>.merged, writes <f> (the 3e264bbf copy is overwritten in m3e only)."""
import re, sys
root = sys.argv[1]
CONF = re.compile(r"^<<<<<<< [^\n]*\n(.*?)^=======\n(.*?)^>>>>>>> [^\n]*\n", re.S | re.M)


def resolve(path, rules):
    s = open(path + ".merged", encoding="utf-8", newline="").read()
    blocks = CONF.findall(s)
    assert len(blocks) == len(rules), (path, len(blocks), len(rules))
    it = iter(rules)

    def sub(m):
        ours, theirs = m.group(1), m.group(2)
        r = next(it)
        if r == "both":
            return ours + theirs
        if r == "theirs":
            return theirs
        if r == "try":
            return ours + "    try:\n" + theirs
        if r == "kwargs":
            assert ours.rstrip().endswith(")") and theirs.rstrip().endswith(")")
            return ours.rstrip()[:-1] + ", " + theirs.strip() + "\n"
        raise ValueError(r)

    out = CONF.sub(sub, s)
    assert "<<<<<<<" not in out and ">>>>>>>" not in out
    return out


m = resolve(f"{root}/stack/tanitad/models/v8f_mini.py", ["both", "both"])
old = "    return {k: v for k, v in cfg.__dict__.items() if cfg.o_speed_feat_clamp is not None or k not in OSPEED_CFG_FIELDS}\n"
new = ("    return {k: v for k, v in cfg.__dict__.items() if (cfg.o_speed_feat_clamp is not None or k not in OSPEED_CFG_FIELDS)\n"
       "            and (cfg.stop_aux == \"on\" or k not in STOPAUX_CFG_FIELDS)}   # a197 run tree: 3e264bbf's STOPAUX rule kept\n")
assert m.count(old) == 1
m = m.replace(old, new)
open(f"{root}/stack/tanitad/models/v8f_mini.py", "w", encoding="utf-8", newline="").write(m)

t = resolve(f"{root}/stack/scripts/v8f_mini_train.py",
            ["both", "both", "kwargs", "both", "both", "try", "both", "theirs", "both"])
open(f"{root}/stack/scripts/v8f_mini_train.py", "w", encoding="utf-8", newline="").write(t)
for f in ("stack/tests/test_v8f_flat.py", "stack/tests/test_v8f_oacc.py"):
    s = open(f"{root}/{f}.merged", encoding="utf-8", newline="").read()
    assert "<<<<<<<" not in s
    open(f"{root}/{f}", "w", encoding="utf-8", newline="").write(s)
print("resolved")
