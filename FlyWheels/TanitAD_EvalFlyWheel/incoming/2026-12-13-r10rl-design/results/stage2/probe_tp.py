"""Zero-GPU probe: what does an unpickled navtrain-sample metric cache carry (fields, time points, trajectories)?"""
import glob
import sys

import r10rl_famext_frame as F

root = sys.argv[1]
hits = sorted(glob.glob(root + "/*/*/*/metric_cache.pkl"))[:2]
print("n_hits", len(hits))
for p in hits:
    mc = F.load_cache(p)
    print("mc type", type(mc).__name__, "fields", sorted(F._sv(mc).keys()))
    es = mc.ego_state
    print("ego keys", sorted(F._sv(es).keys()))
    print("ego tp", F._sv(es._time_point))
    for name, v in sorted(F._sv(mc).items()):
        if v is None or isinstance(v, (str, int, float)):
            print(" ", name, "=", repr(v)[:120])
            continue
        sv = F._sv(v) if hasattr(v, "__dict__") else None
        print(" ", name, type(v).__name__, "keys", sorted(sv.keys())[:12] if isinstance(sv, dict) else None)
    tr = getattr(mc, "trajectory", None)
    if tr is not None:
        st = list(getattr(tr, "_trajectory", []) or [])
        print("trajectory n", len(st))
        if st:
            print(" s0 tp", F._sv(st[0]._time_point), " s-1 tp", F._sv(st[-1]._time_point))
