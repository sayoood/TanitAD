"""c1full_diag.py (MM, diagnostic after C1 FAILED; decides nothing by itself).
C1B_DIAG.json showed: T6's original read tree and read_tree_l2b give bit-identical 64-window re-rolls, the re-roll is deterministic,
and both miss the banked dump by the same amounts. This re-rolls T6_s0 aged P30 IN FULL (T6's banked argv, --tree read_tree_l2b,
no --max-windows) and compares all 1,271 windows with the banked dump:
  bit-identical -> the C1 miss is the 64-window subset's batching; the banked T6 dump is reproducible in today's environment;
  not identical -> the environment differs from the banked run's; the control must be re-rolled.
Writes C1FULL_DIAG.json. usage: python -I c1full_diag.py"""
import json, os, subprocess, sys

HERE = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/l2b"
sys.path.insert(0, HERE)
import l2b_roll as L
import l2b_read as RD

BANKED = RD.BANKED_T1 + "/I10T6_RR50E1P30_s0/dump_I10T6_RR50E1P30_s0_m10_causal_heads"


def main():
    name = "T6full"
    a = L.set_flag(L.banked_argv("aged", 0), "--tree", L.READ_TREE)
    out = HERE + "/c1diag/" + name
    tag = f"I10{name}_RR50E1P30_s0_m10_causal_heads"
    a = L.set_flag(a, "--tag", tag)
    a = L.set_flag(a, "--out-dir", out)
    a = L.set_flag(a, "--dump-ticks", out + "/ticks")
    a = L.set_flag(a, "--readout-log", out + "/ticks/readout_log.json")
    a = L.set_flag(a, "--rule-log", out + f"/ticks/rule_log_{name}.npz")
    assert "--max-windows" not in a
    d = out + "/dump_" + tag
    if not os.path.isfile(out + "/T1_DONE"):
        os.makedirs(out + "/ticks", exist_ok=True)
        open(out + "/argv.txt", "w", encoding="utf-8").write("\n".join(a) + "\n")
        with open(out + "/t1.log", "a", encoding="utf-8") as lf:
            rc = subprocess.run(a, env=L.env(), stdout=lf, stderr=subprocess.STDOUT, encoding="utf-8").returncode
        if rc != 0:
            raise SystemExit(f"{name} rollout rc {rc}")
        open(out + "/T1_DONE", "w").write("ok\n")
    res = {"note": __doc__.splitlines()[0], "full_vs_banked": RD.c1_compare(d, BANKED, 1271)}
    json.dump(res, open(HERE + "/C1FULL_DIAG.json", "w"), indent=1)
    v = res["full_vs_banked"]
    print("full_vs_banked pass", v.get("pass"), "exact windows", v.get("n_windows_exactly_equal"), "of", v.get("n_candidate_windows"),
          {n: x.get("max_abs_diff") for n, x in v.get("arrays", {}).items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
