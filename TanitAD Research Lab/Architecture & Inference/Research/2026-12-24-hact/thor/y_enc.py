"""Encoder control, second half: waits until the graphics card's navtest numbers of Tf0 exist (work_nt/p2_Tf0, made by free_nt_gpu.sh after the joint run), compares the 40 pictures of 20 scenes with ours, reads again if the run is over."""
import json, subprocess, sys, time
import numpy as np
from y_com import *
C = Y + "ctl/"; P = WN + "p2_Tf0/"
use = np.load(C + "use.npy"); mine = np.load(C + "cells/cells.npy"); es = json.load(open(C + "cells/state.json"))["eyes"]; sha = str(np.load(WN + "in2_nts0.npz")["frames_sha"])
t0 = time.time()
while time.time() - t0 < 72 * 3600:
    try:
        s = json.load(open(P + "state.json"))
        if s["done"] == s["n"] and os.path.exists(P + "cells.npy"):
            assert s["sha"] == sha and s.get("eyes") == es, f"other pictures or another encoder: {s}"
            x = np.array(np.load(P + "cells.npy", mmap_mode="r")[use], np.float32); d = np.abs(x - mine.astype(np.float32))
            res = {"pictures": len(use), "scenes": 20, "largest difference": round(float(d.max()), 4), "mean difference": round(float(d.mean()), 5), "spread of the numbers": round(float(x.std()), 3)}
            json.dump(res, open(C + "enc.json", "w")); print("ZZY_ENC", res, flush=True)
            if os.path.exists(W + "read.json"):
                subprocess.run([sys.executable, "-u", Y + "y_read.py"])
            sys.exit()
    except (FileNotFoundError, json.JSONDecodeError, ValueError):
        pass
    time.sleep(30)
print("ZZY_ENC gave up after 72 h")
