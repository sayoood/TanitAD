#!/usr/bin/env python3
"""mk_t7_argv.py -- write the T7 aged rollout argv (one token per line, as T6's banked argv.txt) for the representation replays, from read7's own builder
(`r7_roll.py --dry T7_sK aged`, l3_roll UNCHANGED), and check it token by token against T6's banked aged argv: the only allowed differences are the arm names
(T6_s -> T7_s in the checkpoint path, I10T6 -> I10T7 in tag / logs) and the output root (deepbank/read/out/t1 -> deepbank/next_recov/read7/out/t1).
`--verify` later compares these files with read7's own out/t1/I10T7_RR50E1P30_sK/argv.txt once its rollouts wrote them (must be token-identical).
usage: python -I mk_t7_argv.py [--verify]"""
import json, os, subprocess, sys

PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
REPR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/repr"
R7 = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/read7"
T6_STAGE = "F:/TanitAD-scratch/rollhist/deepbank/read/work/stage"
FORM = "RR50E1P30"


def tokens(path):
    return [ln.strip() for ln in open(path, encoding="utf-8") if ln.strip()]


def built(k):
    out = subprocess.run([PY, "-I", R7 + "/r7_roll.py", "--dry", f"T7_s{k}", "aged"], capture_output=True, text=True, encoding="utf-8", cwd=R7)
    assert out.returncode == 0, out.stderr[-2000:]
    lines = out.stdout.splitlines()
    i = lines.index(f"## T7_s{k} aged")
    return lines[i + 1].split(" ")


def main():
    res = {}
    for k in (0, 1):
        dst = f"{REPR}/argv_T7_s{k}_aged.txt"
        if "--verify" in sys.argv:
            rec = f"{R7}/out/t1/I10T7_{FORM}_s{k}/argv.txt"
            res[f"T7_s{k}"] = {"read7_argv": rec, "exists": os.path.isfile(rec), "identical": os.path.isfile(rec) and tokens(rec) == tokens(dst)}
            continue
        t7 = built(k)
        t6 = tokens(f"{T6_STAGE}/I10T6_{FORM}_s{k}/argv.txt")
        mapped = [t.replace("/runs/T6_s", "/runs/T7_s").replace("I10T6_", "I10T7_").replace("deepbank/read/out/t1", "deepbank/next_recov/read7/out/t1") for t in t6]
        diffs = [(i, a, b) for i, (a, b) in enumerate(zip(t6, t7)) if a != b]
        ok = len(t6) == len(t7) and mapped == t7
        open(dst, "w", encoding="utf-8", newline="\n").write("\n".join(t7) + "\n")
        res[f"T7_s{k}"] = {"argv": dst, "n_tokens": len(t7), "n_differing_tokens_vs_T6": len(diffs), "only_names_and_out_root_differ": ok,
                           "differing": [[i, a, b] for i, a, b in diffs]}
    print(json.dumps(res, indent=1))
    ok = all(v.get("only_names_and_out_root_differ", v.get("identical")) for v in res.values())
    print("ZZ T7 ARGV", ("VERIFY " if "--verify" in sys.argv else "") + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
