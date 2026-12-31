"""MM check: the rendered BSM argv = BS_sK's argv of record with exactly --out changed and --along-sup-code own appended."""
import json
import sys

ok = True
for k in (0, 1):
    bs = json.load(open(f"C:/Users/Admin/lever3/runs/BS_s{k}/argv.json", encoding="utf-8"))["argv"]
    r = json.load(open(f"F:/TanitAD-scratch/rollhist/deepbank/kit14/records/arms/argv_BSM_s{k}.json", encoding="utf-8"))
    m = r["argv"] if isinstance(r, dict) and "argv" in r else r
    exp = list(bs)
    exp[exp.index("--out") + 1] = f"C:/Users/Admin/lever3/runs/BSM_s{k}/train"
    exp += ["--along-sup-code", "own"]
    same = m == exp
    ok &= same
    print(f"BSM_s{k}: equal to BS_s{k} + (--out, --along-sup-code own): {same}; len {len(m)} vs {len(exp)}")
    if not same:
        print("  diff:", [(i, a, b) for i, (a, b) in enumerate(zip(m, exp)) if a != b][:6], m[len(exp):], exp[len(m):])
sys.exit(0 if ok else 1)
