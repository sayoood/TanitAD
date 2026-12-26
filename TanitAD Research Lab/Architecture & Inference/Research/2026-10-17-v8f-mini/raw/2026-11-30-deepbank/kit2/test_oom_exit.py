"""DEEPBANK AM3 control: oom_exit() must say True for the real shard-2 out-of-memory log (run 2) and False for a finished shard's log,
another exception, an earlier MemoryError followed by a different final error, and an empty log."""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "db_bank_gen.py"), encoding="utf-8").read()
assert src.rstrip().endswith("\nmain()"), "db_bank_gen.py tail changed"
ns = {"__name__": "db_bank_gen_lib"}
exec(compile(src.rstrip()[:-len("main()")], "db_bank_gen.py", "exec"), ns)   # the driver calls main() at import; take its helpers only
f = ns["oom_exit"]
oom = open(os.path.join(HERE, "..", "run_logs", "bank_s0_gen_2_oom_run2.log"), errors="replace").read()[-3000:]
done = "[246208/246239 windows] 20500s\nwrote shard_000of004.npz  records 738717\ndeleted resume temp C:/x/resume_000 (807187957 B)\n"
cases = {"oom_log": (oom, True), "done_log": (done, False), "valueerror": ("Traceback (most recent call last):\nValueError: bad shape\n", False),
         "memory_then_other": ("MemoryError: earlier\nTraceback (most recent call last):\nKeyError: 'pose'\n", False), "empty": ("", False)}
got = {k: f(t) for k, (t, _) in cases.items()}
print(got)
bad = [k for k, (_, want) in cases.items() if got[k] != want]
print("OOM_EXIT_TEST", "FAIL " + str(bad) if bad else "PASS")
sys.exit(1 if bad else 0)
