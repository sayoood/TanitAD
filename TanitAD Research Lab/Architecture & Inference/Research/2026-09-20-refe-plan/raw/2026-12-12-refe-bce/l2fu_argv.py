"""Argvs of the AMENDMENT_2_REFE_BCE arms = Level 2's banked argvs with ONLY the declared values changed.  python l2fu_argv.py train|oof <RUN> lr|s1"""
import json, re, sys
what, RUN, arm = sys.argv[1:4]; seed = {"lr": 0, "s1": 1}[arm]; od = f"{RUN}/runs/{'l2bcelr_seed0' if arm == 'lr' else 'l2bce_seed1'}"
if what == "train":
    old = json.load(open(f"F:/l2_run/runs/l2_seed{seed}/run.json", encoding="utf-8"))["argv"]; new = list(old); ch = {"--gamma": "0.0", "--out": od, **({"--lr": "5e-06"} if arm == "lr" else {})}
    g = lambda f: old[old.index(f) + 1]; assert (g("--gamma"), g("--lr"), g("--seed"), g("--arms")) == ("2.0", "5e-05", str(seed), "s0,red" if arm == "lr" else "s1")
else:
    old = [x for x in open("F:/l2_run/CHAIN.log", encoding="utf-8") if "OOF start: oof " in x][-1].split("OOF start: ", 1)[1].split(); new = list(old); ch = {"--runs": od, "--out": f"{RUN}/oof"}
for f, v in ch.items():
    assert new.count(f) == 1, f; new[new.index(f) + 1] = v
d = [old[i - 1] for i in range(len(old)) if old[i] != new[i]]; assert len(old) == len(new) and sorted(d) == sorted(ch), d
assert not any(re.search(r"\s", x) for x in new); print(" ".join(new))
