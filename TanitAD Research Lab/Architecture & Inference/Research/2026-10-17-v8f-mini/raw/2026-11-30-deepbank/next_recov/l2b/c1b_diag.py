"""c1b_diag.py (MM, diagnostic after C1 FAILED; not a pre-registered control and decides nothing by itself).
Re-rolls C1's 64 windows of T6_s0 (banked aged argv, --max-windows 64) through T6's ORIGINAL read tree (no along-head code), then compares:
  (a) c1b vs the banked T6_s0 dump        -- does the original tree reproduce the banked dump on these 64 windows?
  (b) c1b vs c1 (read_tree_l2b, head off) -- does the along-head code change anything when the head is off?
  (c) a second read_tree_l2b re-roll (c1r) vs c1 -- is the harness deterministic run to run?
Writes C1B_DIAG.json. usage: python -I c1b_diag.py"""
import json, os, subprocess, sys

HERE = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/l2b"
sys.path.insert(0, HERE)
import l2b_roll as L
import l2b_read as RD

BANKED = RD.BANKED_T1 + "/I10T6_RR50E1P30_s0/dump_I10T6_RR50E1P30_s0_m10_causal_heads"
C1 = HERE + "/c1/I10T6c1_RR50E1P30_s0/dump_I10T6c1_RR50E1P30_s0_m10_causal_heads"


def roll(name, tree):
    a = L.c1_argv()
    out = HERE + "/c1diag/" + name
    tag = f"I10{name}_RR50E1P30_s0_m10_causal_heads"
    a = L.set_flag(a, "--tree", tree)
    a = L.set_flag(a, "--tag", tag)
    a = L.set_flag(a, "--out-dir", out)
    a = L.set_flag(a, "--dump-ticks", out + "/ticks")
    a = L.set_flag(a, "--readout-log", out + "/ticks/readout_log.json")
    a = L.set_flag(a, "--rule-log", out + f"/ticks/rule_log_{name}.npz")
    d = out + "/dump_" + tag
    if os.path.isfile(out + "/T1_DONE"):
        return d
    os.makedirs(out + "/ticks", exist_ok=True)
    open(out + "/argv.txt", "w", encoding="utf-8").write("\n".join(a) + "\n")
    with open(out + "/t1.log", "a", encoding="utf-8") as lf:
        rc = subprocess.run(a, env=L.env(), stdout=lf, stderr=subprocess.STDOUT, encoding="utf-8").returncode
    if rc != 0:
        raise SystemExit(f"{name} rollout rc {rc}")
    open(out + "/T1_DONE", "w").write("ok\n")
    return d


def main():
    orig_tree = L.banked_argv("aged", 0)[L.banked_argv("aged", 0).index("--tree") + 1]
    d_b = roll("T6c1b", orig_tree)
    d_r = roll("T6c1r", L.READ_TREE)
    res = {"note": __doc__.splitlines()[0], "orig_tree": orig_tree, "l2b_tree": L.READ_TREE,
           "a_origtree_vs_banked": RD.c1_compare(d_b, BANKED, 64),
           "b_origtree_vs_l2btree": RD.c1_compare(d_b, C1, 64),
           "c_l2btree_rerun_vs_l2btree": RD.c1_compare(d_r, C1, 64),
           "c1_l2btree_vs_banked": RD.c1_compare(C1, BANKED, 64)}
    json.dump(res, open(HERE + "/C1B_DIAG.json", "w"), indent=1)
    for k, v in res.items():
        if isinstance(v, dict):
            print(k, "pass", v.get("pass"), "exact windows", v.get("n_windows_exactly_equal"), {n: x.get("max_abs_diff") for n, x in v.get("arrays", {}).items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
