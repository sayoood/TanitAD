"""audit_argv_a187.py -- argv audit of the two ADD187 arms against the two REAL source argv.json files of the parents (pulled copies). Prints and writes ARGV_AUDIT_A187.json: per arm the flags whose value differs. Expected: exactly --seed and --out.
Usage: python -I audit_argv_a187.py [PULLED_DIR]"""
import importlib.util, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("b2_a187_chain", os.path.join(HERE, "b2_a187_chain.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
P = sys.argv[1] if len(sys.argv) > 1 else "C:/Users/Admin/v8proof_runs"
REAL = {"C0R0Bc_s0": f"{P}/A185B2_C0R0B_s0/argv.json", "V2Fc_s0": f"{P}/A186_V2F_s0/argv.json"}
out, ok = {}, True
for r in C.NAMES:
    real = json.load(open(REAL[r], encoding="utf-8"))["argv"]
    new = C.render_arm(r, json.load(open(f"{HERE}/src_argv/{C.SPEC[r]['src']}.argv.json", encoding="utf-8"))["argv"])
    d = C.token_diff(real, new)
    flags = [real[i - 1] for i, _, _ in d if i != "len"]
    out[r] = {"real_source": REAL[r], "tokens": len(real), "differing_flags": flags, "diff": [[x, y, z] for x, y, z in d], "real_sha256": C.argv_sha(real), "new_sha256": C.argv_sha(new)}
    ok = ok and flags == ["--seed", "--out"] and len(real) == len(new)
out["ONLY_SEED_AND_OUT_DIFFER"] = ok
json.dump(out, open(f"{HERE}/ARGV_AUDIT_A187.json", "w", encoding="utf-8"), indent=1)
print(json.dumps({r: out[r]["differing_flags"] for r in C.NAMES}), ok)
sys.exit(0 if ok else 1)
