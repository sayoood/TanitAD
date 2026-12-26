"""Read-only census of ONE T6 bank shard: per tick reason counts, own-speed / heading bands of off-route records, and (if the clip's logged grid is in the Oct-28 logged_cache) the V1 recovery labeller's emit rate on a seeded sample.
Reads only small members of the shard npz (reason, tick, r, ci, e_lat, dpsi, kin3, pose[:, -1] via a row-bounded read), never p10f/arc. Numpy only. Writes census_t6_shard.json beside itself."""
import json, sys, zipfile, time, io
import numpy as np
SH = "C:/Users/Admin/deepbank/bank/s0/shard_000of004.npz"
LC = "E:/Projects/TanitAD-artifacts/dagland/bank_presteps/raw/logged_cache.npz"
LAB = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
sys.path.insert(0, LAB)
import importlib.util
spec = importlib.util.spec_from_file_location("labeller", LAB + "/labeller_V1_from_tip.py"); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
OUT = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/census_t6_shard.json"
REASONS = ["ok", "off_lat", "off_head", "end_edge", "nonfinite"]
def member(z, name):
    with z.open(name + ".npy") as fh:
        return np.lib.format.read_array(fh, allow_pickle=False)
z = zipfile.ZipFile(SH)
hdr = json.loads(bytes(member(z, "header_json")).decode())
reason, tick, r, ci = [member(z, k) for k in ("reason", "tick", "r", "ci")]
e_lat, dpsi, kin3 = member(z, "e_lat"), member(z, "dpsi"), member(z, "kin3")
N = len(reason); print("N", N)
res = {"shard": SH, "n_records": int(N), "ticks_present": sorted(set(int(t) for t in np.unique(tick)))}
res["by_tick"] = {}
for t in res["ticks_present"]:
    m = tick == t
    res["by_tick"][str(t)] = {REASONS[i]: int(((reason == i) & m).sum()) for i in range(5)}
    res["by_tick"][str(t)]["n"] = int(m.sum())
# off-route own-speed (kin3[:,0] = v0; differs from p10f[-1,0] by <=1.9e-6 per bank_table check) and heading bands
off = (reason == 1) | (reason == 2)
v0 = kin3[:, 0]
bands_v = [0, 1, 3, 6, 10, 1e9]; bands_h = [0, 30, 60, 90, 181]
res["off_route_speed_bands_by_tick"] = {}; res["off_route_head_bands_by_tick"] = {}
for t in res["ticks_present"]:
    m = off & (tick == t)
    res["off_route_speed_bands_by_tick"][str(t)] = np.histogram(v0[m], bins=bands_v)[0].tolist()
    res["off_route_head_bands_by_tick"][str(t)] = np.histogram(np.abs(dpsi[m]), bins=bands_h)[0].tolist()
res["speed_bands_edges_mps"] = bands_v[:-1] + ["inf"]; res["head_bands_edges_deg"] = bands_h
# clip overlap with the Oct-28 logged cache
lc = np.load(LC, allow_pickle=False)
names = [str(x) for x in lc["names"]]; idx = {n: i for i, n in enumerate(names)}
cn = {int(k): v for k, v in hdr["clips"].items()}
res["shard_clips"] = len(cn); res["shard_clips_in_logged_cache"] = int(sum(1 for v in cn.values() if v in idx)); res["logged_cache_clips"] = len(names)
rec_in = np.array([cn[int(c)] in idx for c in ci]) if N < 10**7 else None
res["records_with_clip_in_cache_by_tick"] = {str(t): int((rec_in & (tick == t)).sum()) for t in res["ticks_present"]}
# V1 labeller on a seeded sample of off-route records (needs own pose: read pose member rows only for the sample)
G, V, offs, Ts = lc["G"], lc["V"], lc["offs"], lc["Ts"]
pose = member(z, "pose")           # [N, 16, 3] float64 = 284 MB: loaded once, slice the NOW row then freed
own = pose[:, -1, :3].copy(); del pose
p10 = None
rng = np.random.default_rng(0)
SAMP = 3000
res["labeller"] = "V1 (labeller.py sha in bank-presteps package; a copy of v8f_recovery.recovery_label body)"; res["sample_per_tick"] = SAMP
res["emit_by_tick"] = {}
t0 = time.time()
for t in res["ticks_present"]:
    cand = np.flatnonzero(off & (tick == t) & rec_in)
    pick = rng.choice(cand, size=min(SAMP, len(cand)), replace=False) if len(cand) else cand
    st = {}
    for i in pick:
        name = cn[int(ci[i])]; c = idx[name]; o, T = int(offs[c]), int(Ts[c])
        out = L.recovery_label(G[o:o + T], V[o:o + T], int(r[i]), tuple(own[i]), float(v0[i]))
        st[out["status"]] = st.get(out["status"], 0) + 1
    n = int(len(pick)); em = st.get("emitted", 0) + st.get("emitted_identity", 0)
    res["emit_by_tick"][str(t)] = {"n_sampled": n, "n_off_route_with_clip_in_cache": int(len(cand)), "status": st, "emit_rate": (em / n if n else None)}
res["wall_s"] = round(time.time() - t0, 1)
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1)[:6000])
