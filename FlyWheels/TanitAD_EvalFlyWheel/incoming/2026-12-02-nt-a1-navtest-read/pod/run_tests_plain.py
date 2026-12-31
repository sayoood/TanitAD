"""Run every test_* function of one test file without pytest (pod has no pytest in the system python). Prints PASS/FAIL per test."""
import importlib.util
import sys
import traceback

path = sys.argv[1]
spec = importlib.util.spec_from_file_location("t", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
fails = 0
for name in sorted(n for n in dir(m) if n.startswith("test_")):
    try:
        getattr(m, name)()
        print("PASS", name)
    except Exception:
        fails += 1
        print("FAIL", name, traceback.format_exc().strip().splitlines()[-1][:300])
print("SUMMARY", "fails", fails)
sys.exit(1 if fails else 0)
