"""MM 2026-12-10: the AM1 pin of test_v8f_t2bank::test_reachability_from_the_caller_source against three trainer sources:
tree_bs (B-s, must match), tree_l2b (must match), and a mutant of tree_bs whose call drops t2b (must NOT match)."""
import re, sys
PAT = r"^\s+bad = declared_vs_built\(a, cfg, model, opt, info, enc, ego, lr_at, dag, comp, rcv, t2b(, asup)?\)$"
ROOT = "F:/TanitAD-scratch/rollhist/deepbank"
bs = open(ROOT + "/tree_bs/stack/scripts/v8f_mini_train.py", encoding="utf-8").read()
l2b = open(ROOT + "/tree_l2b/stack/scripts/v8f_mini_train.py", encoding="utf-8").read()
old = "    bad = declared_vs_built(a, cfg, model, opt, info, enc, ego, lr_at, dag, comp, rcv, t2b, asup)"
assert bs.count(old) == 1
mut = bs.replace(old, "    bad = declared_vs_built(a, cfg, model, opt, info, enc, ego, lr_at, dag, comp, rcv, None, asup)")
mut2 = bs.replace(old, "    bad = declared_vs_built(a, cfg, model, opt, info, enc, ego, lr_at, dag, comp, rcv, t2b, asup, extra)")
res = {"tree_bs": bool(re.search(PAT, bs, re.M)), "tree_l2b": bool(re.search(PAT, l2b, re.M)),
       "mutant_t2b_dropped": bool(re.search(PAT, mut, re.M)), "mutant_extra_arg": bool(re.search(PAT, mut2, re.M))}
print(res)
ok = res["tree_bs"] and res["tree_l2b"] and not res["mutant_t2b_dropped"] and not res["mutant_extra_arg"]
print("PIN CHECK", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
