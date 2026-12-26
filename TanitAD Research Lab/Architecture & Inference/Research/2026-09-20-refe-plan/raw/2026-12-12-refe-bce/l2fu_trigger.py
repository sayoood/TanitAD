"""AMENDMENT_2_REFE_BCE triggers, from L2_BCE's read.  python l2fu_trigger.py <l2bce_read.json> lr|s1  -> GO | NO <why>   (absent file: WAIT; an INVALID read triggers nothing)"""
import json, os, sys
def decide(r, arm):
    o, hi = r["outcome"], r["table"]["2000"]["bce-C1"][2]; n = next((k for k in "123" if o.startswith(f"OUTCOME {k}")), None)
    if n is None: return f"NO the L2_BCE read says: {o}"
    go = n == "1" if arm == "s1" else (n == "3" or (n == "2" and hi < 0)); return "GO" if go else f"NO outcome {n}, gain CI-hi at step 2000 {hi}"
if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        m = lambda o, hi: {"outcome": o, "table": {"2000": {"bce-C1": [0, -9, hi]}}}; T = [("OUTCOME 1: x", 1, "lr", 0), ("OUTCOME 1: x", 1, "s1", 1), ("OUTCOME 3: x", -1, "lr", 1), ("OUTCOME 3: x", -1, "s1", 0),
            ("OUTCOME 2 NULL-CV", -0.1, "lr", 1), ("OUTCOME 2 NULL-CV", 0.0, "lr", 0), ("OUTCOME 2 NULL-CV", -0.1, "s1", 0), ("INVALID", -1, "lr", 0), ("INVALID", 1, "s1", 0)]
        assert all((decide(m(o, h), a) == "GO") == bool(g) for o, h, a, g in T); print("ZZTRIGGER_OK"); sys.exit(0)
    print(decide(json.load(open(sys.argv[1], encoding="utf-8")), sys.argv[2]) if os.path.exists(sys.argv[1]) else "WAIT")
