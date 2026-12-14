"""audit_argv_a188.py -- argv audit of the two ADD188 arms against the REAL box-2 argv files of the control parents (pulled copies) and against ADD157's real R1 pair. Prints and writes ARGV_AUDIT_A188.json: per arm the flags whose value differs and the appended tail.
Expected: exactly the value after --out differs, and the tail is `--wm-rollout-k 10 7 3` (the rollout flag and its three values), placed at the end as in ADD157's C0R1_s0 argv. ADD187's C0R0Bc_s0 argv is on box 2 only: its pinned source argv (sha in
src_argv/SRC_ARGV_SHA.json, rendered by the ADD187 chain from ADD185's real C0R0B_s0 argv) stands in, and the audit re-derives it from the real C0R0B_s0 file.
Usage: python -I audit_argv_a188.py [PULLED_DIR]"""
import importlib.util, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("b2_a188_chain", os.path.join(HERE, "b2_a188_chain.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
P = sys.argv[1] if len(sys.argv) > 1 else "C:/Users/Admin/v8proof_runs"
ld = lambda p: json.load(open(p, encoding="utf-8"))["argv"]
c0 = ld(f"{P}/A185B2_C0R0B_s0/argv.json")
bc = list(c0)
bc[bc.index("--seed") + 1] = "200"
bc[bc.index("--out") + 1] = "D:/tanitad/a187/run_a187/runs/C0R0Bc_s0/train"
REAL = {"C0R1Bb_s0": ld(f"{P}/A185B2_C0R0Bb_s0/argv.json"), "C0R1Bc_s0": bc}
r157, r157c = ld(f"{P}/A157_C0R1_s0/argv.json"), ld(f"{P}/A157_C0R0_s0/argv.json")
out, ok = {}, True
for r in C.NAMES:
    real = REAL[r]
    new = C.render_arm(r, ld(f"{HERE}/src_argv/{C.SPEC[r]['src']}.argv.json"))
    d = C.token_diff(real, new)
    flags = [real[i - 1] for i, _, _ in d if i != "len"]
    tail = new[len(real):]
    out[r] = {"real_source": "A185B2_C0R0Bb_s0/argv.json" if r == "C0R1Bb_s0" else "A185B2_C0R0B_s0/argv.json with --seed 200 and the ADD187 --out", "tokens_source": len(real), "tokens_new": len(new), "differing_flags_in_common_part": flags,
              "appended_tail": tail, "diff": [[x, y, z] for x, y, z in d if x != "len"], "real_sha256": C.argv_sha(real), "new_sha256": C.argv_sha(new), "pinned_source_sha256": C.SRC_ARGV_SHA[C.SPEC[r]["src"]]}
    ok = ok and flags == ["--out"] and tail == ["--wm-rollout-k", "10", "7", "3"] and len(new) == len(real) + 4 and C.argv_sha(real) == C.SRC_ARGV_SHA[C.SPEC[r]["src"]] and C.argv_problems(r, real, new) == []
out["ADD157_R1_PAIR"] = {"tail_equal": r157[-4:] == new[-4:], "only_out_and_tail_differ": [i for i in range(len(r157c)) if r157c[i] != r157[i]] == [7] and r157[len(r157c):] == ["--wm-rollout-k", "10", "7", "3"]}
ok = ok and all(out["ADD157_R1_PAIR"].values())
out["ONLY_OUT_AND_THE_ROLLOUT_FLAG_WITH_ITS_THREE_VALUES_DIFFER"] = ok
json.dump(out, open(f"{HERE}/ARGV_AUDIT_A188.json", "w", encoding="utf-8"), indent=1)
print(json.dumps({r: [out[r]["differing_flags_in_common_part"], out[r]["appended_tail"]] for r in C.NAMES}), ok)
sys.exit(0 if ok else 1)
