"""Stage 1 (pre-seal): candidate events + reference labels + split for train4572.  NO shape feature is computed.
Writes LOCAL-ONLY event table (sha12 digests) and a counts json (counts only)."""
import json, os, sys, hashlib, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p9geom_lib as L
V = L.V

def work(a):
    ci, src, t = a
    B, _ = V._builder_module()
    log = V._load_log(B, src)
    tr = B.track10(log)
    turns = B.turn_table(log, tr)
    sn = B.s_at(tr, t)
    pt = sn + V.ARC_LOOKAHEAD_M
    blk = np.zeros(len(t), bool)
    for tu in turns:
        if tu.is_turn:
            blk |= (pt >= tu.s_start) & (pt <= tu.s_end)
    return ci, blk

if __name__ == "__main__":
    L.verify_seal()   # refuse to run on an unsealed or tampered prereg
    out = sys.argv[1]
    z = np.load(V.REL["train4572"], allow_pickle=False)
    man = json.load(open(V.REL["train4572"].replace(".npz", ".manifest.json"), encoding="utf-8"))
    vocab = next(v for v in man["vocab"].values() if isinstance(v, list) and "TAKE_EXIT_R" in v)
    bl, br = 1 << vocab.index("TAKE_EXIT_L"), 1 << vocab.index("TAKE_EXIT_R")
    nr, r0 = z["clip__n_rows"].astype(int), z["clip__row0"].astype(int)
    sha = [str(s) for s in z["clip__sha12"]]
    th, t, gy, gw = z[V.THETA_COL].astype(float), z["row__now_s"].astype(float), z["row__goal_y"], z["row__goal_w"]
    src = V._ego_sources(); by = {V.sha12(c): c for c in src}
    # which clips have any >=15 deg run (turn table only needed there)
    jobs = []
    for ci in range(len(sha)):
        sl = slice(r0[ci], r0[ci] + nr[ci])
        with np.errstate(invalid="ignore"):
            for s in (1, -1):
                D = np.isfinite(th[sl]) & (s * th[sl] >= V.ANGLE_MIN_DEG)
                if any(b - a + 1 >= V.MIN_RUN_ROWS for a, b in V._runs(D)):
                    jobs.append((ci, src[by[sha[ci]]], t[sl])); break
    t0 = time.time()
    with Pool(16) as p:
        blk = dict(p.map(work, jobs, chunksize=8))
    ev_rows = []
    nv2 = nd = 0
    for ci in range(len(sha)):
        sl = slice(r0[ci], r0[ci] + nr[ci])
        if ci not in blk:
            continue
        evs, a, b = L.clip_candidates(t[sl], th[sl], gy[sl], gw[sl], bl, br, blk[ci])
        nv2 += a; nd += b
        for s, x, y, lab in evs:
            ev_rows.append((ci, s, x, y, lab, 1 if L.split_of(sha[ci]) == "SCORE" else 0))
    ev = np.array(ev_rows, np.int64)
    np.savez(os.path.join(out, "events_train4572_LOCAL_ONLY.npz"), ev=ev, sha12=np.array(sha))
    c = {"n_clips": len(sha), "clips_with_ge15_run": len(jobs), "n_events_2P": int(len(ev)), "v2_events_total_check": nv2,
         "v2_events_dropped_by_turn_exclusion": nd, "seconds": round(time.time() - t0)}
    for sp, nm in ((0, "TUNE"), (1, "SCORE")):
        m = ev[:, 5] == sp
        c[nm] = {"clips_total": int(sum(L.split_of(s) == nm for s in sha)), "events": int(m.sum()),
                 "pos": int((m & (ev[:, 4] == 1)).sum()), "neg": int((m & (ev[:, 4] == 0)).sum()), "unlabeled": int((m & (ev[:, 4] == -1)).sum()),
                 "pos_clips": int(len(set(ev[m & (ev[:, 4] == 1), 0]))), "neg_clips": int(len(set(ev[m & (ev[:, 4] == 0), 0])))}
    json.dump(c, open(os.path.join(out, "stage1_counts.json"), "w"), indent=1); print(json.dumps(c, indent=1))
