"""recov_v1 on the REAL T6 bank s0 shard 0 (CPU): per tick the kept fraction (eligible before / after) and the labeller's runtime.
The label builder under test is the tree's own ``v8f_recovery.recov_label_bank`` (run on a seeded subsample of records per tick; the clip grids are the trainer's own source: pose_grid of the clip file, as ClipStore.get_kin returns).
Read-only on the bank and the clip cache. Writes only real_bank_census.json beside itself."""
import json, sys, time, zipfile, os
import numpy as np
import torch

TREE = "F:/TanitAD-scratch/rollhist/recov/tree_recov/stack"
sys.path.insert(0, TREE)
from tanitad.data import v8f_recovery as RV  # noqa: E402

SH = "C:/Users/Admin/deepbank/bank/s0/shard_000of004.npz"
CLIPS = "E:/TanitAD-scratch/lever3/cache_union/train/clips"
OUT = "F:/TanitAD-scratch/rollhist/recov/real_bank_census.json"
N_OFF = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
N_OK = int(sys.argv[2]) if len(sys.argv) > 2 else 1000


def member(z, name):
    with z.open(name + ".npy") as fh:
        return np.lib.format.read_array(fh, allow_pickle=False)


z = zipfile.ZipFile(SH)
hdr = json.loads(bytes(member(z, "header_json")).decode())
cn = {int(k): v for k, v in hdr["clips"].items()}
reason, tick, r, ci = [member(z, k) for k in ("reason", "tick", "r", "ci")]
N = len(reason)
rng = np.random.default_rng(0)
pick, pools = [], {}
for t in sorted(set(int(x) for x in np.unique(tick))):
    for nm, mask, k in (("off", ((reason == 1) | (reason == 2)) & (tick == t), N_OFF), ("ok", (reason == 0) & (tick == t), N_OK)):
        cand = np.flatnonzero(mask)
        s = rng.choice(cand, size=min(k, len(cand)), replace=False) if len(cand) else cand
        pools[(t, nm)] = (len(cand), s)
        pick.append(s)
pick = np.sort(np.concatenate(pick))
p10f = member(z, "p10f")[pick]
pose = member(z, "pose")[pick]
sub = {"reason": reason[pick], "r": r[pick], "tick": tick[pick], "p10f": p10f, "pose": pose}
cache = {}


def read_clip(name):
    if name not in cache:
        o = torch.load(f"{CLIPS}/{name}.pt", map_location="cpu", weights_only=True, mmap=True)
        cache[name] = {"pose": o["pose_grid"].numpy().astype(np.float64)}
    return cache[name]


names = [cn[int(c)] for c in ci[pick]]
uniq = sorted(set(names)); lut = {n: i for i, n in enumerate(uniq)}
ci_sub = np.array([lut[n] for n in names], np.int64)
t0 = time.time()
res = RV.recov_label_bank(sub, ci_sub, uniq, read_clip)
wall = time.time() - t0
n_off_lab = len(pick[(sub["reason"] == 1) | (sub["reason"] == 2)])
out = {"shard": SH, "n_records_shard": int(N), "sample": {"n_off_per_tick": N_OFF, "n_ok_per_tick": N_OK, "n_total": int(len(pick))},
       "labeller_wall_s_incl_clip_reads": round(wall, 2), "n_records_attempted": res["n_labelled"], "ms_per_record": round(1000 * wall / max(res["n_labelled"], 1), 3),
       "status_counts": res["status_counts"], "per_tick": {}}
tot_pool = 0
for t in sorted(set(int(x) for x in np.unique(tick))):
    m_t = tick == t
    n_t = int(m_t.sum())
    n_ok = int(((reason == 0) & m_t).sum())
    n_off = int((((reason == 1) | (reason == 2)) & m_t).sum())
    n_ee = int(((reason == 3) & m_t).sum())
    cen = res["census"]["per_tick"][str(t)]
    off_s = cen["off_lat"]["n"] + cen["off_head"]["n"]
    off_l = cen["off_lat"]["labelled"] + cen["off_head"]["labelled"]
    rate = off_l / off_s if off_s else None
    ok_l = cen["ok"]["labelled"]; ok_n = cen["ok"]["n"]
    after = n_ok + (rate or 0.0) * n_off
    out["per_tick"][str(t)] = {"n": n_t, "ok": n_ok, "off_route": n_off, "end_edge": n_ee,
                               "off_route_sampled": off_s, "off_route_labelled_in_sample": off_l, "off_route_label_rate": rate,
                               "off_route_refused": {k: cen["off_lat"]["refused"].get(k, 0) + cen["off_head"]["refused"].get(k, 0) for k in set(cen["off_lat"]["refused"]) | set(cen["off_head"]["refused"])},
                               "ok_sampled": ok_n, "ok_labelled_in_sample": ok_l, "ok_refused_keep_human": cen["ok"]["refused"],
                               "kept_before": n_ok / n_t, "kept_after_projected": after / n_t, "kept_ceiling_ok_plus_all_offroute": (n_ok + n_off) / n_t}
out["projected_full_shard_label_seconds"] = round(out["ms_per_record"] / 1000.0 * int(((reason == 0) | (reason == 1) | (reason == 2)).sum()), 1)
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps(out, indent=1))
