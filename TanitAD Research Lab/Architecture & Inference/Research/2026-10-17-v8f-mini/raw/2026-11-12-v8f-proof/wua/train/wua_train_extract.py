"""wua_train_extract.py -- card ADD161: states of TRAIN-200 for RH_s0..s2 (dev box, CPU), the state lines of wua_extract.py (no rollouts).

  python -I wua_train_extract.py select                 -> C:/Users/Admin/wua_work/train/SELECT.json (the 200 clips, card section 2)
  python -I wua_train_extract.py kt1                    -> KT1.json (eval clip 0 reproduces ADD155's banked states exactly, every seed)
  python -I wua_train_extract.py run [--limit N]        -> ext/WUA_RH_s<k>.npz + _tokgrid.npy + .json for k = 0, 1, 2

Clips are copied from box 2 in chunks of 25 to C:/Users/Admin/wua_work/train/clips_tmp, each checked by sha256 against box 2 (kT3) before use; a chunk's
copies are deleted (by the literal folder path) after its extraction and logged in train/deleted.txt.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np

WUA = "F:/TanitAD-scratch/v8proof/wua"
sys.path.insert(0, WUA)
import wua_extract as X  # noqa: E402

TW = "C:/Users/Admin/wua_work/train"
INP = TW + "/inputs"
TMP = TW + "/clips_tmp"
BOX = "D:/tanitad/cache_full/train"
N_SEL = 200
CHUNK = 25
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "tanitad-box2"]


def sha(p):
    return X.sha(p)


def cmd_select(a):
    man = [json.loads(l) for l in open(INP + "/manifest.jsonl")]
    z = np.load(INP + "/lead_train4572.npz", allow_pickle=True)
    has_rows = set(str(s) for s in z["sha12"])
    cand = [r for r in man if r["sha12"] in has_rows]
    cand.sort(key=lambda r: hashlib.sha256(r["clip"].encode()).hexdigest())
    sel = cand[:N_SEL]
    out = {"card": "ADD161", "rule": "clips of cache_full/train with v9 lead rows, ordered by sha256(clip id) hex ascending, first %d" % N_SEL,
           "n_manifest": len(man), "n_with_lead_rows": len(cand), "clips": [{"clip": r["clip"], "sha12": r["sha12"], "file": r["file"], "bytes": r["bytes"]} for r in sel],
           "manifest_sha256": sha(INP + "/manifest.jsonl"), "lead_file_sha256": sha(INP + "/lead_train4572.npz")}
    out["clips_sha256"] = hashlib.sha256("\n".join(sorted(c["clip"] for c in out["clips"])).encode()).hexdigest()
    json.dump(out, open(TW + "/SELECT.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "clips"}, indent=1))


def states(m, d):
    """the state lines of wua_extract.main (lines 104-115), one clip dict -> dict of arrays."""
    import torch
    wm = m.wm
    x = d["pool4x10"].float()[None]
    adapt = m._encode({"feats": x})[0]
    T = adapt.shape[0]
    z1 = wm.z1(adapt[None])[0]
    z2 = wm.stack.encoders[0](z1)
    z3 = wm.stack.encoders[1](z2)
    return {"grid": adapt.reshape(T, -1).to(torch.float16).numpy(), "tokmean": adapt.mean(1).float().numpy(),
            "L1": z1.float().numpy(), "L2": z2.float().numpy(), "L3": z3.float().numpy(),
            "v": d["v"].float().numpy(), "a": d["a"].float().numpy(), "yaw_rate": d["yaw_rate"].float().numpy()}


def cmd_kt1(a):
    import torch
    torch.set_num_threads(4)
    man = [json.loads(l) for l in open(f"{X.CACHE}/eval/manifest.jsonl")]
    c0 = sorted(r["clip"] for r in man)[0]
    res = {"clip": c0, "per_seed": {}}
    with torch.no_grad():
        d = torch.load(f"{X.CACHE}/eval/clips/{c0}.pt", map_location="cpu", weights_only=False)
        for k in (0, 1, 2):
            m, _ = X.load(k)
            s = states(m, d)
            E = np.load(f"C:/Users/Admin/wua_work/ext/WUA_RH_s{k}.npz")
            assert str(E["clips"][0]) == c0
            r = E["clip_idx"] == 0
            G = np.load(f"C:/Users/Admin/wua_work/ext/WUA_RH_s{k}_tokgrid.npy", mmap_mode="r")
            mx = {key: float(np.abs(s[key] - E[key][r]).max()) for key in ("L1", "L2", "L3", "tokmean", "v", "a", "yaw_rate")}
            mx["grid"] = float(np.abs(s["grid"].astype(np.float32) - np.asarray(G[np.where(r)[0]], np.float32)).max())
            res["per_seed"][f"s{k}"] = mx
    res["PASS"] = all(v == 0.0 for d_ in res["per_seed"].values() for v in d_.values())
    json.dump(res, open(TW + "/KT1.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    return 0 if res["PASS"] else 1


def box_hashes(files):
    ps = "; ".join("(Get-FileHash '%s/%s').Hash.ToLower()" % (BOX, f) for f in files)
    o = subprocess.run(SSH + ["powershell -NoProfile -Command \"%s\"" % ps], capture_output=True, text=True, encoding="utf-8").stdout
    return [l.strip() for l in o.splitlines() if l.strip()]


def log_del(path, nbytes, why):
    with open(TW + "/deleted.txt", "a", encoding="utf-8") as f:
        f.write("%s deleted dev box %s (%d bytes; %s)\n" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), path, nbytes, why))


def cmd_run(a):
    import torch
    torch.set_num_threads(4)
    S = json.load(open(TW + "/SELECT.json"))
    recs = sorted(S["clips"], key=lambda r: r["clip"])                         # clip order of the arrays: ascending clip id, as wua_extract
    if a.limit:
        recs = recs[:a.limit]
    models = {k: X.load(k) for k in (0, 1, 2)}
    acc = {k: {n: [] for n in ("grid", "tokmean", "L1", "L2", "L3", "v", "a", "yaw_rate", "ci", "t")} for k in (0, 1, 2)}
    kt3 = {"n_checked": 0, "n_equal": 0}
    t0 = time.time()
    for c0 in range(0, len(recs), CHUNK):
        chunk = recs[c0:c0 + CHUNK]
        if os.path.exists(TMP):
            raise SystemExit("REFUSED: %s exists before a chunk (an earlier chunk was not cleaned)" % TMP)
        os.makedirs(TMP)
        srcs = ["tanitad-box2:%s/%s" % (BOX, r["file"]) for r in chunk]
        p = subprocess.run(["scp", "-q", "-o", "BatchMode=yes"] + srcs + [TMP + "/"], capture_output=True, text=True)
        if p.returncode:
            raise SystemExit("scp failed: %s" % p.stderr[-300:])
        want = box_hashes([r["file"] for r in chunk])
        assert len(want) == len(chunk), (len(want), len(chunk))
        with torch.no_grad():
            for i, (r, h) in enumerate(zip(chunk, want)):
                f = os.path.join(TMP, os.path.basename(r["file"]))
                kt3["n_checked"] += 1
                if sha(f) != h:
                    raise SystemExit("kT3 FAIL: %s differs from box 2" % r["clip"])
                kt3["n_equal"] += 1
                d = torch.load(f, map_location="cpu", weights_only=False)
                j = c0 + i
                for k, (m, _) in models.items():
                    s = states(m, d)
                    T = s["L1"].shape[0]
                    for n in ("grid", "tokmean", "L1", "L2", "L3", "v", "a", "yaw_rate"):
                        acc[k][n].append(s[n])
                    acc[k]["ci"].append(np.full(T, j, np.int32)); acc[k]["t"].append(np.arange(T, dtype=np.int16))
                del d
        nb = sum(os.path.getsize(os.path.join(TMP, x)) for x in os.listdir(TMP))
        shutil.rmtree("C:/Users/Admin/wua_work/train/clips_tmp")
        log_del("C:/Users/Admin/wua_work/train/clips_tmp (%d clips)" % len(chunk), nb, "copies of box-2 cache_full/train clips, source checked by sha256")
        print(f"[train-extract] {c0 + len(chunk)}/{len(recs)} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(TW + "/ext", exist_ok=True)
    clips = np.array([r["clip"] for r in recs])
    for k, (m, cksha) in models.items():
        A = acc[k]
        base = TW + f"/ext/WUA_RH_s{k}"
        np.save(base + "_tokgrid.npy", np.concatenate(A["grid"]))
        np.savez(base + ".npz", tokmean=np.concatenate(A["tokmean"]).astype(np.float32), L1=np.concatenate(A["L1"]), L2=np.concatenate(A["L2"]), L3=np.concatenate(A["L3"]),
                 clip_idx=np.concatenate(A["ci"]), t=np.concatenate(A["t"]), v=np.concatenate(A["v"]), a=np.concatenate(A["a"]), yaw_rate=np.concatenate(A["yaw_rate"]), clips=clips)
        meta = {"card": "ADD161", "seed": k, "ckpt_sha256": cksha, "n_clips": len(recs), "n_frames": int(sum(len(x) for x in A["v"])), "kT3": kt3,
                "select_clips_sha256": S["clips_sha256"], "tool_sha256": sha(os.path.abspath(__file__)), "seconds": round(time.time() - t0, 1)}
        meta["npz_sha256"] = sha(base + ".npz")
        json.dump(meta, open(base + ".json", "w"), indent=1)
    print(json.dumps({"kT3": kt3, "n_clips": len(recs), "seconds": round(time.time() - t0, 1)}))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("select", "kt1", "run"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(TW, exist_ok=True)
    return {"select": cmd_select, "kt1": cmd_kt1, "run": cmd_run}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
