#!/usr/bin/env python3
"""t8_census.py -- task 2 (+ task 1 numeric identity): speed_v1 on T6's REAL bank s0 shard 0, seeded sample of ok records per tick (CPU, foreground <= 4 min).
Runs label_bank of tree_recov AND label_bank of RL's code (cf27dbb7 v8f_recovery.py, extracted to F:/TanitAD-scratch/rollhist/deepbank/kit8/rec_rl_cf27dbb7.py) on the SAME sample; reports per tick:
share of ALL records of the tick that get a speed_v1 label (emitted or identity), share of ok records, refusals by reason; and whether the two labellers agree bit for bit.
usage: t8_census.py [N_OK_PER_TICK=1500]"""
import importlib.util, json, sys, time, zipfile
import numpy as np
import torch

SH = "C:/Users/Admin/deepbank/bank/s0/shard_000of004.npz"
CLIPS = "E:/TanitAD-scratch/lever3/cache_union/train/clips"
OUT = "F:/TanitAD-scratch/rollhist/deepbank/kit8/CENSUS_T8.json"
N_OK = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
sys.path.insert(0, "C:/Users/Admin/deepbank/tree_recov/stack")
from tanitad.data import v8f_recovery as RV  # noqa: E402
spec = importlib.util.spec_from_file_location("rec_rl", "F:/TanitAD-scratch/rollhist/deepbank/kit8/rec_rl_cf27dbb7.py")
RL = importlib.util.module_from_spec(spec); spec.loader.exec_module(RL)


def member(z, name):
    with z.open(name + ".npy") as fh:
        return np.lib.format.read_array(fh, allow_pickle=False)


z = zipfile.ZipFile(SH)
hdr = json.loads(bytes(member(z, "header_json")).decode())
cn = {int(k): v for k, v in hdr["clips"].items()}
reason, tick, r, ci = [member(z, k) for k in ("reason", "tick", "r", "ci")]
rng = np.random.default_rng(0)
pick = []
for t in sorted(set(int(x) for x in np.unique(tick))):
    cand = np.flatnonzero((reason == 0) & (tick == t))
    pick.append(rng.choice(cand, size=min(N_OK, len(cand)), replace=False))
pick = np.sort(np.concatenate(pick))
sub = {"reason": reason[pick], "r": r[pick], "tick": tick[pick], "p10f": member(z, "p10f")[pick]}
names = [cn[int(c)] for c in ci[pick]]
uniq = sorted(set(names)); lut = {n: i for i, n in enumerate(uniq)}
ci_sub = np.array([lut[n] for n in names], np.int64)
cache = {}


def read_clip(name):
    if name not in cache:
        o = torch.load(f"{CLIPS}/{name}.pt", map_location="cpu", weights_only=True, mmap=True)
        cache[name] = {"pose": o["pose_grid"].numpy().astype(np.float64)}
    return cache[name]


t0 = time.time(); a = RV.label_bank(sub, ci_sub, uniq, read_clip); w_a = time.time() - t0
t0 = time.time(); b = RL.label_bank(sub, ci_sub, uniq, read_clip); w_b = time.time() - t0
ident = {"slot": bool(np.array_equal(a["slot"], b["slot"])), "label": bool(a["label"].shape == b["label"].shape and np.array_equal(a["label"], b["label"])),
         "status_counts": a["status_counts"] == b["status_counts"], "census": json.dumps(a["census"], sort_keys=True) == json.dumps(b["census"], sort_keys=True)}
out = {"shard": SH, "n_records_shard": int(len(reason)), "sample_ok_per_tick": N_OK, "n_sample": int(len(pick)), "evidence_class": "MEASURED (this file)",
       "wall_s_recov": round(w_a, 1), "wall_s_rl": round(w_b, 1), "ms_per_record": round(1000 * w_a / max(a["n_labelled"], 1), 3),
       "bit_identical_recov_vs_rl_on_sample": ident, "per_tick": {}}
tot_ok = int((reason == 0).sum())
out["projected_full_shard_label_seconds"] = round(out["ms_per_record"] / 1000.0 * tot_ok, 1)
for t in sorted(set(int(x) for x in np.unique(tick))):
    m = tick == t
    n_t, n_ok = int(m.sum()), int(((reason == 0) & m).sum())
    c = a["census"]["per_tick"][str(t)]
    n_s = c["ok"]
    lab_s = c["relabelled"] + c["identity"]
    rate = lab_s / n_s if n_s else None
    out["per_tick"][str(t)] = {"n_records": n_t, "n_ok": n_ok, "ok_share_of_records": n_ok / n_t, "sampled_ok": n_s, "labelled_in_sample": lab_s,
                               "relabelled": c["relabelled"], "identity": c["identity"], "label_rate_of_ok": rate,
                               "projected_labelled_share_of_all_records": (n_ok * rate / n_t) if rate is not None else None,
                               "refused_by_reason": c["refused"], "refused_by_term": c.get("refused_by_term")}
out["relabelled_share_of_ok_sample"] = a["census"]["relabelled_share_of_ok"]
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps(out, indent=1))
