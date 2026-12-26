"""Score stored fans again on the CPU through the tap: gives the extras for the sets made earlier and checks that every sub-score comes out exactly as stored. relabel.py SET OUT PROCS [LIMIT]  (navsim-cpu python)"""
import os, sys, glob, json, time, numpy as np, multiprocessing as mp
SET, OUT, NP = sys.argv[1], sys.argv[2], int(sys.argv[3]); LIM = int(sys.argv[4]) if len(sys.argv) > 4 else 0; W = "/home/nvidia/hact/work/"; os.environ["HACT_EXTRAS_DIR"] = OUT
TL = "/home/nvidia/r8ns/nt/launch_tree_r10rl_b941030da7dc/stack"; MC = os.environ["MC_DIR"]
def init():
    sys.path[:0] = ["/home/nvidia/hact/pdm_tap", TL]
    from tanitad.refs import refcv10_labeller as L
    L._pdm_init("/home/nvidia/hact/pdm_tap"); globals()["L"] = L
def job(a):
    tok, path, fan, terms = a
    r = L._job("pdm", {"path": path}, fan.astype(np.float64)); y = r["labels"]
    return tok, None if y is None else float(np.abs(y - terms).max()), r["cpu_s"]
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); fs = sorted(glob.glob(W + f"fan_sh/{SET}*/part_*.npz") or glob.glob(W + f"fan/{SET}/part_*.npz")); idx = {os.path.basename(os.path.dirname(p)): p for p in glob.iglob(MC + "/*/*/*/metric_cache.pkl")}
    def gen():
        n = 0
        for f in fs:
            z = np.load(f)
            for i, t in enumerate(z["token"]):
                if LIM and n >= LIM: return
                n += 1; yield str(t), idx.get(str(t)), z["fan"][i], z["terms"][i]
    t0 = time.time(); n = bad = 0; mx = 0.0; cpu = 0.0
    with mp.Pool(NP, init) as p:
        for tok, d, c in p.imap_unordered(job, gen(), chunksize=4):
            n += 1; cpu += c; bad += d is None; mx = max(mx, d or 0)
            if n % 1000 == 0: print(n, "largest difference", mx, "missing", bad, f"{(time.time() - t0) / n:.3f} s per scene", flush=True)
    print("ZZRELABEL_DONE", SET, "scenes", n, "largest difference to the stored scores", mx, "missing", bad, f"wall {time.time() - t0:.0f} s, cpu per scene {cpu / max(n, 1):.2f} s", flush=True)
