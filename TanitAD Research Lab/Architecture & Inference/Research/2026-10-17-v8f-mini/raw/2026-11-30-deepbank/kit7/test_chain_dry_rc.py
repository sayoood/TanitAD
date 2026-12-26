#!/usr/bin/env python3
"""test_chain_dry_rc.py -- the chain's dry-mint acceptance (run_t7_chain.py: step(ok_rc=...) + dry_ok), 2026-12-04.
Why: the dry mint REFUSES by design (rc 1: without --merge-record, C-MERGE and C-MD5 cannot pass), and step() decided only on rc 0, so dry_ok never ran and the chain
stopped at dry_T7_s0 although every other required check passed. This test pins the fix and what it must still refuse.
  python test_chain_dry_rc.py [CHAIN_PY]      (default: kit7/run_t7_chain.py; `--mutants` runs three mutated copies, each must go RED)
Uses the REAL dry record C:/Users/Admin/lever3/runs/T7_s0/gate/dry_check/checks.json (read only; edited copies go to a scratch dir deleted at the end, by literal path)."""
import copy, importlib.util, json, os, shutil, sys, time

KIT7 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
REAL = "C:/Users/Admin/lever3/runs/T7_s0/gate/dry_check/checks.json"
SCR = "C:/Users/Admin/deepbank/t7_chain_dry_test"


def load(path, src_override=None):
    name = f"chain_under_test_{abs(hash((path, src_override))) % 10**8}"
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    if src_override is None:
        spec.loader.exec_module(m)
    else:
        m.__file__ = path
        exec(compile(src_override, path, "exec"), m.__dict__)
    return m


def run(m):
    os.makedirs(SCR + "/done", exist_ok=True)
    m.DONE = SCR + "/done"
    m.wait_commit = lambda name, need, max_s=0: None
    res = {}
    real = json.load(open(REAL, encoding="utf-8"))
    t_real = os.path.getmtime(REAL)
    gd = SCR + "/gd"
    os.makedirs(gd, exist_ok=True)

    def put(ck):
        json.dump(ck, open(gd + "/checks.json", "w"), indent=1)
        return time.time() - 0.5

    # dry_ok on the real record and on edited copies
    res["real_record_accepted"] = m.dry_ok(os.path.dirname(REAL), "T7_s0", t_real) is None
    res["stale_record_refused"] = m.dry_ok(os.path.dirname(REAL), "T7_s0", t_real + 100) is not None
    ck = copy.deepcopy(real); ck["G-LIVE"]["pass"] = False
    t = put(ck); res["other_failing_check_refused"] = m.dry_ok(gd, "T7_s0", t) is not None
    ck = copy.deepcopy(real); ck["C-MERGE"]["problems"] = ["merge record sha mismatch"]
    t = put(ck); res["cmerge_other_reason_refused"] = m.dry_ok(gd, "T7_s0", t) is not None
    ck = copy.deepcopy(real); ck["C-MD5"]["union_md5"] = "0" * 32
    t = put(ck); res["cmd5_with_union_refused"] = m.dry_ok(gd, "T7_s0", t) is not None
    ck = copy.deepcopy(real); ck["C-MD5"]["problems"].append("--v9-train-md5 missing")
    t = put(ck); res["cmd5_two_problems_refused"] = m.dry_ok(gd, "T7_s0", t) is not None
    ck = copy.deepcopy(real); ck["C-MERGE"] = {"pass": True, "problems": []}; ck["C-MD5"] = {"pass": True, "problems": []}
    t = put(ck); res["all_pass_accepted"] = m.dry_ok(gd, "T7_s0", t) is None

    # step(): fake commands with a chosen exit code
    def fake(rc):
        p = f"{SCR}/exit{rc}.py"
        open(p, "w").write(f"import sys; sys.exit({rc})\n")
        return [p]

    def outcome(name, rc, **kw):
        try:
            m.step(name, fake(rc), SCR + f"/{name}.log", 0.0, **kw)
            return "done" if os.path.isfile(f"{m.DONE}/{name}.done") else "no-marker"
        except m.StepFail:
            return "fail"
    ok = lambda: None  # noqa: E731
    res["rc0_no_check_done"] = outcome("a", 0) == "done"
    res["rc1_default_okrc_fails"] = outcome("b", 1, check=ok) == "fail"
    res["rc1_dry_okrc_check_ok_done"] = outcome("c", 1, check=ok, ok_rc=(0, 1)) == "done"
    res["rc2_dry_okrc_fails"] = outcome("d", 2, check=ok, ok_rc=(0, 1)) == "fail"
    res["rc1_dry_okrc_check_bad_fails"] = outcome("e", 1, check=lambda: "bad", ok_rc=(0, 1)) == "fail"
    res["rc1_okrc_without_check_fails"] = outcome("f", 1, ok_rc=(0, 1)) == "fail"
    res["rc0_check_bad_fails"] = outcome("g", 0, check=lambda: "bad") == "fail"
    return res


def cleanup():
    if os.path.isdir(SCR):
        n = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(SCR) for f in fs)
        shutil.rmtree("C:/Users/Admin/deepbank/t7_chain_dry_test")
        with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} C:/Users/Admin/deepbank/t7_chain_dry_test {n} B (test_chain_dry_rc.py scratch, own)\n")


def main():
    path = KIT7 + "/run_t7_chain.py"
    args = [a for a in sys.argv[1:] if a != "--mutants"]
    if args:
        path = args[0]
    try:
        if "--mutants" in sys.argv:
            src = open(path, encoding="utf-8").read()
            muts = {"M0 the step as it was (rc 0 only, both lines)": ("bad = check() if (check and rc in ok_rc) else None\n    if rc not in ok_rc or bad:",
                                                                   "bad = check() if (check and rc == 0) else None\n    if rc != 0 or bad:"),
                    "M1 step decides on rc 0 only": ("bad = check() if (check and rc in ok_rc) else None", "bad = check() if (check and rc == 0) else None"),
                    "M2 no freshness check": ("if t0 is not None and os.path.getmtime(p) < t0 - 1.0:", "if False:"),
                    "M3 C-MD5 any failure admitted": ("if not c5.get(\"pass\") and not (", "if False and not (")}
            red = {}
            for k, (a, b) in muts.items():
                assert src.count(a) == 1, (k, src.count(a))
                r = run(load(path, src.replace(a, b)))
                shutil.rmtree(SCR + "/done"); os.makedirs(SCR + "/done")
                red[k] = not all(r.values())
                print(k, "RED" if red[k] else "GREEN (not caught)", [n for n, v in r.items() if not v])
            ctl = run(load(path))
            ok = all(red.values()) and all(ctl.values())
            print("ZZ CHAIN DRY-RC MUTANTS", "ALL RED, control green" if ok else "FAIL")
            return 0 if ok else 1
        r = run(load(path))
        print(json.dumps(r, indent=1))
        ok = all(r.values())
        print("ZZ CHAIN DRY-RC TEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        cleanup()


if __name__ == "__main__":
    sys.exit(main())
