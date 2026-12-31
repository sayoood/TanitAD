"""test_memretry.py -- the memory-retry plumbing of kit2/db_bank_chain.py (mem_step) and read/db_read_seq.py (host_oom), on fakes.
The function definitions are lifted from the real driver files by AST (the drivers run at import), with DONE/RD in a temp folder,
wait_commit stubbed and MEM_COOL_S 0. Mutants: --mutant tries1 (MEM_TRIES 1) and --mutant nocheck (the memory check always False)
must make test 1 FAIL.  usage: python -I test_memretry.py [--mutant tries1|nocheck]"""
import argparse, ast, json, os, re, subprocess, sys, tempfile, time

D = "F:/TanitAD-scratch/rollhist/deepbank"
ap = argparse.ArgumentParser()
ap.add_argument("--mutant", choices=("tries1", "nocheck"))
a = ap.parse_args()


def lift(path, names):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    return "\n\n".join(ast.get_source_segment(src, n) for n in keep)


tmp = tempfile.mkdtemp(prefix="memretry_", dir=D + "/kit3")
ns = {"json": json, "os": os, "re": re, "subprocess": subprocess, "sys": sys, "time": time, "PY": sys.executable, "DONE": tmp, "RD": tmp,
      "MEM_TRIES": 1 if a.mutant == "tries1" else 6, "MEM_COOL_S": 0, "MEMSKIP": "free commit below 12 GB (the brief guard)",
      "say": lambda m: print("  say:", m), "wait_commit": lambda name, need=0: None}
exec(lift(D + "/kit2/db_bank_chain.py", {"stopped_by_memory_run", "stopped_by_memory_pytest", "mem_step"}), ns)
if a.mutant == "nocheck":
    ns["stopped_by_memory_run"] = lambda _: False
seq = {}
exec(lift(D + "/read/db_read_seq.py", {"host_oom"}), seq)

# a fake identity run: attempt k reads the counter file and writes IDENTITY_RUN.json per a script of outcomes
child = os.path.join(tmp, "child.py")
open(child, "w").write('''import json, os, sys
d, plan = sys.argv[1], sys.argv[2].split(",")
c = os.path.join(d, "count"); k = int(open(c).read()) if os.path.exists(c) else 0; open(c, "w").write(str(k + 1))
o = plan[min(k, len(plan) - 1)]
st = {"killed": [{"step": "aged", "rc": 1, "killed": "free commit 0.02 GiB < 1.0"}], "pass": [{"step": "aged", "rc": 0, "killed": None}],
      "red": [{"step": "aged", "rc": 0, "killed": None}, {"step": "compare", "rc": 1, "killed": None}],
      "crash": [{"step": "aged", "rc": 1, "killed": None}]}[o]
json.dump({"steps": st}, open(os.path.join(d, "IDENTITY_RUN.json"), "w"))
sys.exit(0 if o == "pass" else 1)
''')


def case(name, plan, expect_rc1=False):
    for f in ("count", f"{name}.done"):
        p = os.path.join(tmp, f)
        if os.path.exists(p):
            os.remove(p)
    try:
        ns["mem_step"](name, [child, tmp, plan], ns["stopped_by_memory_run"], run_json=os.path.join(tmp, "IDENTITY_RUN.json"), expect_rc1=expect_rc1)
        ended = "done" if os.path.isfile(os.path.join(tmp, f"{name}.done")) else "returned-no-done"
    except SystemExit as e:
        ended = f"exit {e.code}"
    return ended, int(open(os.path.join(tmp, "count")).read())


R = {}
R["1_killed_then_pass"] = case("t1", "killed,pass") == ("done", 2)
R["2_crash_stops_no_retry"] = case("t2", "crash,pass") == ("exit 1", 1)
R["3_killed_6x_stops"] = case("t3", "killed") == ("exit 1", 6)
R["4_mutant_red_rc1_done"] = case("t4", "red", expect_rc1=True) == ("done", 1)
R["5_mutant_killed_then_red"] = case("t5", "killed,red", expect_rc1=True) == ("done", 2)
R["6_renamed_prev_records"] = len([f for f in os.listdir(tmp) if f.startswith("IDENTITY_RUN_before_")]) >= 1
R["7_host_oom_true"] = seq["host_oom"]("x\nnumpy.core._exceptions._ArrayMemoryError: Unable to allocate 3.1 GiB\n") and seq["host_oom"]("Traceback\nMemoryError\n")
R["8_host_oom_false"] = not seq["host_oom"]("RuntimeError: CUDA out of memory. MemoryError\n") and not seq["host_oom"]("AssertionError: q1\n")
open(os.path.join(tmp, "pytest_chain.txt"), "w").write("SKIPPED [3] test_db_read.py:203: free commit below 12 GB (the brief guard): engine tests not run\n40 passed, 3 skipped in 9s\n")
R["9_pytest_memskip_true"] = ns["stopped_by_memory_pytest"](None)
open(os.path.join(tmp, "pytest_chain.txt"), "w").write("SKIPPED [1] test_db_read.py:99: other reason\n42 passed, 1 skipped in 9s\n")
R["10_pytest_other_skip_false"] = not ns["stopped_by_memory_pytest"](None)
ok = all(R.values())
print(json.dumps(R, indent=1))
print("MEMRETRY TEST", "PASS" if ok else "FAIL", "mutant", a.mutant)
import shutil
shutil.rmtree(tmp)                                  # own temp folder of this test
sys.exit(0 if ok else 1)
