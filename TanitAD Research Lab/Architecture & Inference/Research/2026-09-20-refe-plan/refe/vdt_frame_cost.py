#!/usr/bin/env python3
"""PREREG_VDAC_TRK section 10 / B1 item 5: the frame cost of the head trainer's draws.  CPU, no download, reads manifests only.
Replicates the trainer's sampler EXACTLY (the trainer's DataLoader(shuffle=True, generator=manual_seed(seed), drop_last=True) over the sorted (log, token) keys of the label store minus HC40, generator seeded with --seed,
batch 8, drop_last) and counts the distinct frames / logs / OpenScene camera archives the first `updates` x 8 draws touch, with the archive bytes (HF tree) and the measured
throughput of the x150 fetches (ZZFETCH rows of F:/safehead_cache/x150/logs/fetch.log).
  vdt_frame_cost.py --store <label_store> --hc40 <HC40.txt> --meta <safehead_cache/meta> --fetch-log <fetch.log> [--local-zips <dir> ...] --out <json>
"""
import argparse, itertools, json, os, re, sys
import torch

CAMS = 4


def store_counts(store):
    man = json.load(open(os.path.join(store, "manifest.json"), encoding="utf-8"))
    return {rel[len("shards/"):-len(".aux1")]: int(e["n"]) for rel, e in man["files"].items()}


def draws(counts, exclude, seed, n_draws, batch=8):
    """indices of the first n_draws draws, mapped to log names.  Key order = sorted log, then token (within-log order cannot change which logs/frames' COUNT is touched)."""
    logs = [l for l in sorted(counts) if l not in exclude]
    cum, tot = [], 0
    for l in logs:
        tot += counts[l]; cum.append(tot)
    if n_draws > (tot // batch) * batch:
        raise SystemExit(f"{n_draws} draws exceed one drop_last epoch ({(tot // batch) * batch}): the trainer would need --epochs 2")
    # the trainer's own order: DataLoader(shuffle=True, generator=manual_seed(seed), drop_last=True).  The DataLoader's iterator first draws its base seed from the
    # generator, so the permutation is NOT RandomSampler(range(n), generator=g)'s: iterate the real DataLoader (over trivial integers) to get exactly the trainer's order.
    class _I(torch.utils.data.Dataset):
        def __len__(self): return tot
        def __getitem__(self, i): return i
    g = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(_I(), batch_size=batch, shuffle=True, generator=g, drop_last=True, num_workers=0)
    idx = torch.cat(list(itertools.islice(iter(dl), n_draws // batch)))
    pos = torch.searchsorted(torch.tensor(cum, dtype=torch.int64), idx, right=True)
    return idx, pos, logs, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True); ap.add_argument("--hc40", required=True); ap.add_argument("--meta", required=True)
    ap.add_argument("--fetch-log", required=True); ap.add_argument("--local-zips", nargs="*", default=[]); ap.add_argument("--out", required=True)
    ap.add_argument("--navtest-frames", default="")
    a = ap.parse_args()
    counts = store_counts(a.store)
    hc = [x.strip() for x in open(a.hc40, encoding="utf-8") if x.strip()]
    m = json.load(open(os.path.join(a.meta, "trainval_0-199.json")))
    l2a = {l: k.replace("openscene_sensor_trainval", "openscene_sensor_trainval_camera") for k, v in m.items() for l in v}
    tree = json.load(open(os.path.join(a.meta, "hf_tree_openscene-v1.1_openscene_sensor_trainval_camera.json")))
    size = {x["path"].rsplit("/", 1)[1][:-4]: x["size"] for x in tree}
    rows = [json.loads(m_.group(1)) for m_ in (re.match(r"ZZFETCH (\{.*\})", ln) for ln in open(a.fetch_log, encoding="utf-8", errors="replace")) if m_]
    tb, ts, ex, nd = (sum(r[k] for r in rows) for k in ("bytes_archive", "seconds", "extracted_bytes", "needed"))
    rate, per_file = tb / ts, ex / nd
    missing = [l for l in counts if l not in l2a]
    local = set()
    for d in a.local_zips:
        have = {}
        for f in os.listdir(d):
            mm = re.match(r"(.+)_(CAM_[A-Z]\d)\.zip$", f)
            if mm: have.setdefault(mm.group(1), set()).add(mm.group(2))
        local |= {l for l, c in have.items() if len(c) == 4 and l in counts}

    def cost(logs_frames):
        arch = {}
        for l, n in logs_frames.items():
            arch.setdefault(l2a[l], []).append(l)
        gb = sum(size[x] for x in arch) / 1e9
        fr = sum(logs_frames.values())
        return {"frames": fr, "logs": len(logs_frames), "archives": len(arch), "stream_GB": round(gb, 1), "extract_GB": round(fr * CAMS * per_file / 1e9, 2),
                "stream_hours_at_measured_rate": round(sum(size[x] for x in arch) / rate / 3600, 1),
                "logs_with_local_4cam_zips": len([l for l in logs_frames if l in local]), "archives_largest_GB": round(max(size[x] for x in arch) / 1e9, 1)}, arch

    out = {"tool": "vdt_frame_cost/1", "pool_frames": sum(v for l, v in counts.items() if l not in set(hc)), "store_logs_not_in_openscene_map": len(missing),
           "measured": {"fetch_rows": len(rows), "archive_bytes": tb, "seconds": ts, "MB_per_s": round(rate / 1e6, 2), "extracted_bytes_per_frame_file": round(per_file), "frame_files_in_fetch": nd},
           "cameras_per_frame": CAMS, "arms": {}}
    for name, seed, upd in (("HT-s0", 0, 10000), ("HT-s1", 1, 10000), ("HT-SHUF", 0, 2000)):
        idx, pos, logs, tot = draws(counts, set(hc), seed, upd * 8)
        assert len(set(idx.tolist())) == len(idx)
        lf = {}
        for p in pos.tolist():
            lf[logs[p]] = lf.get(logs[p], 0) + 1
        c, arch = cost(lf)
        out["arms"][name] = {"seed": seed, "updates": upd, "draws": upd * 8, "distinct_frames": len(set(idx.tolist())), **c}
        if name == "HT-s0":
            s0 = set(arch)
        if name == "HT-s1":
            s1 = set(arch); u = set(lf)
            out["union_s0_s1_archives"] = len(s0 | s1); out["union_s0_s1_stream_GB"] = round(sum(size[x] for x in s0 | s1) / 1e9, 1)
    c, arch = cost({l: counts[l] for l in hc})
    out["HC40"] = {"note": "every frame of the 40 logs (the B2 dump and the B4 labels read them all)", **c, "archive_names": sorted(arch)}
    byarch = {}
    for l, n in counts.items():
        if l not in set(hc):
            byarch.setdefault(l2a[l], [0, 0])[0] += n
    order = sorted(byarch, key=lambda x: -byarch[x][0] / size[x])             # frames per archive byte, best first
    cur_f = cur_b = 0
    curve = []
    marks = [0.1, 0.25, 0.5, 0.643, 0.8, 1.0]
    tot_f = sum(v[0] for v in byarch.values())
    for i_, x in enumerate(order):
        cur_f += byarch[x][0]; cur_b += size[x]
        while marks and cur_f / tot_f >= marks[0]:
            curve.append({"pool_share": marks.pop(0), "archives": i_ + 1, "pool_frames": cur_f, "stream_GB": round(cur_b / 1e9, 1),
                          "stream_hours_at_measured_rate": round(cur_b / rate / 3600, 1), "extract_GB_all_pool_frames": round(cur_f * CAMS * per_file / 1e9, 1)})
    out["restricted_pool_greedy_by_frames_per_GB"] = {"note": "option (c): train only on the logs of the best-value archives; 0.643 = 64,146/99,657, the distinct frames S1c's equal draw reached", "curve": curve}
    out["whole_pool_all_frames"] = cost({l: counts[l] for l in counts if l not in set(hc)})[0]
    if a.navtest_frames:
        have = {}
        for f in os.listdir(a.navtest_frames):
            mm = re.match(r"(.+)_(CAM_[A-Z]\d)\.zip$", f)
            if mm: have.setdefault(mm.group(1), set()).add(mm.group(2))
        out["navtest_frames_dir"] = {"path": a.navtest_frames, "logs_with_4_cams": sum(1 for c in have.values() if len(c) == 4), "logs_partial": sorted(l for l, c in have.items() if len(c) != 4)}
    json.dump(out, open(a.out, "w"), indent=1, sort_keys=True)
    print(json.dumps({k: v for k, v in out.items() if k != "HC40"}, indent=1, sort_keys=True))
    print("HC40", {k: v for k, v in out["HC40"].items() if k != "archive_names"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
