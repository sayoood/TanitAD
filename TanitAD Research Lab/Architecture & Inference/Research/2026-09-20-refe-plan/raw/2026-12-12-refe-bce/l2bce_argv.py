"""L2_BCE argvs = Level 2's banked seed-0 argvs with ONLY the declared values changed (AMENDMENT_1_REFE_BCE).  train: --gamma, --out.  oof: --runs, --out.
  python l2bce_argv.py train|oof <RUN>"""
import json, re, sys
what, RUN = sys.argv[1], sys.argv[2]
if what == "train":
    old = json.load(open("F:/l2_run/runs/l2_seed0/run.json", encoding="utf-8"))["argv"]; new = list(old); ch = {"--gamma": "0.0", "--out": f"{RUN}/runs/l2bce_seed0"}
else:
    old = [x for x in open("F:/l2_run/CHAIN.log", encoding="utf-8") if "OOF start: oof " in x][-1].split("OOF start: ", 1)[1].split(); new = list(old); ch = {"--runs": f"{RUN}/runs/l2bce_seed0", "--out": f"{RUN}/oof"}
for f, v in ch.items():
    assert new.count(f) == 1, f; new[new.index(f) + 1] = v
d = [old[i - 1] for i in range(len(old)) if old[i] != new[i]]; assert len(old) == len(new) and sorted(d) == sorted(ch), d
if what == "train": assert old[old.index("--gamma") + 1] == "2.0" and old[old.index("--arms") + 1] == "s0,red" and old[old.index("--seed") + 1] == "0"
assert not any(re.search(r"\s", x) for x in new); print(" ".join(new))
