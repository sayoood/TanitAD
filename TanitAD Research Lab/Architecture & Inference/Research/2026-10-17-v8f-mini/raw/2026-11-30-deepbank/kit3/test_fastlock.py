import sys, time, os, json
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/kit3")
import fastlock_run
L = fastlock_run.l3_gpulock
L.LOCK = "C:/Users/Admin/deepbank/fltest/mock.lock"; L.MARK = "C:/Users/Admin/deepbank/fltest/nomark"
open(L.LOCK, "w").write(json.dumps({"job": "other", "pid": 1}))
mode = sys.argv[1]
if mode == "fast":
    fastlock_run.patch()
t = time.time(); ok = L.take("me", 5); dt = time.time() - t
print(mode, "took", ok, "after", round(dt, 1), "s")
r = {"fast": (not ok and dt < 10), "stock": (not ok and dt >= 29)}[mode]
os.remove(L.LOCK)
# free lock: take succeeds at once, release removes only our own
t = time.time(); ok2 = L.take("me", 5); rel = L.release("me"); rel_other = L.release("other")
print(mode, "free take", ok2, round(time.time() - t, 2), "release", rel, "release other", rel_other, "file gone", not os.path.exists(L.LOCK))
r = r and ok2 and rel and not rel_other and not os.path.exists(L.LOCK)
print("RESULT", mode, "PASS" if r else "FAIL")
