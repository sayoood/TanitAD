"""reread_priorsplit.py -- MM re-run of step 4 of run_priorsplit.py (priorsplit.read on the same rerun/ dumps) and comparison with RESULT_PRIORSPLIT.json
(equal except wall_s and the rerun bookkeeping keys steps / scratch_deleted_bytes, which run_priorsplit.py adds after the read). Writes RESULT_PRIORSPLIT_reread.json
and REREAD_CHECK.json. usage: python -I reread_priorsplit.py"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.dont_write_bytecode = True
sys.path.insert(0, HERE)
import priorsplit as PS  # noqa: E402

t0 = time.time()
dirs = {0: HERE + "/rerun/T6_s0", 1: HERE + "/rerun/T6_s1"}
res = PS.read(rerun_dirs=dirs, with_beside=True, t0=t0)
json.dump(res, open(HERE + "/RESULT_PRIORSPLIT_reread.json", "w", encoding="utf-8", newline="\n"), indent=1)
a = json.load(open(HERE + "/RESULT_PRIORSPLIT.json", encoding="utf-8"))
b = json.loads(json.dumps(res))
for d in (a, b):
    d.pop("wall_s", None)
    d.get("rerun", {}).pop("steps", None)
    d.get("rerun", {}).pop("scratch_deleted_bytes", None)
diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
chk = {"identical_except_wall_and_bookkeeping": not diff, "differing_keys": diff, "name": res["name"], "wall_s": round(time.time() - t0, 1)}
json.dump(chk, open(HERE + "/REREAD_CHECK.json", "w", encoding="utf-8", newline="\n"), indent=1)
print(json.dumps(chk), flush=True)
sys.exit(0 if not diff else 1)
