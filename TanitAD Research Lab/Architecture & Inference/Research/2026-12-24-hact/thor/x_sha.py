"""Do the stored plans carry the fingerprint of their side data? Reading only."""
import glob, hashlib, pickle, sys
import numpy as np
H = "/home/nvidia/hact"; W2 = H + "/work2"; sys.path[:0] = [H + "/tree_30ab37c822fc/stack", H + "/tree_30ab37c822fc/stack/scripts"]
import hact_data as D
F, _ = D.read_fans(W2, "x"); have = {}
for f in glob.glob(W2 + "/ex/x.[0-9]*/*.pkl"):
    with open(f, "rb") as h:
        while True:
            try: r = pickle.load(h)
            except (EOFError, pickle.UnpicklingError): break
            have.setdefault(r["sha"], []).append(r["t_us"])
s = [hashlib.sha256(np.ascontiguousarray(f, np.float32).tobytes()).hexdigest()[:16] for f in F["fan"]]
print("dtype", F["fan"].dtype, "scenes", len(s), "plans found by fingerprint", sum(x in have for x in s), "fingerprints with several times", sum(len(v) > 1 for v in have.values()))
