"""crop170.py -- card ADD170: frozen DINOv3 ViT-L/16 on the native-resolution centre crop (ADD169's geometry, unchanged) for ADD164's POOL-MID rows
(primary) and the 16 x 40 unpooled grid on eval-141's EVAL-FAR rows (secondary). CPU, zero training.

  python -I crop170.py --rows      # POOL-MID rows (pool400) and EVAL-FAR rows (eval-141) -> ROWS_POOL.npz, ROWS_EVAL.npz, ROWS.json (kL)
  python -I crop170.py --encode    # crop tokens: POOL-MID -> CROP_P8.f16 / CROP_P4.f16 ; EVAL-FAR 16 x 40 -> CROP_E16.f16 (resumable per clip)
  python -I crop170.py --pull      # DEP for POOL-MID: box-2 cache_full/train clip files (the tokens stage B was given), md5 against the train manifest
                                   #   -> DEP_P8.f16 / DEP_P4.f16 at the POOL-MID rows; PULL.json (kM)
  python -I crop170.py --ka        # kA on POOL-MID: deployed-geometry re-encode of 40 frames vs the pulled pool4x10 (aligned and shifted by 1 s)
Imports from ../add169/crop169.py (unedited): load_enc, frames_of, intr_of, sha, peak_mb, F_REF, F_CROP.
"""
import argparse, hashlib, json, os, subprocess, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
import numpy as np

WUA = "F:/TanitAD-scratch/v8proof/wua"
sys.path.insert(0, f"{WUA}/add169")
import crop169 as C9  # noqa: E402  (unedited)

WK = "C:/Users/Admin/wua_work"
OUT = f"{WK}/add170"
B164 = f"{WUA}/add164/results"
CORP = {"POOL-MID": (f"{WK}/pool400/ext/WUA_RH_s0.npz", f"{WK}/pool400/labels/WUA_LABELS.npz", (30.0, 60.0), "ROWS_POOL.npz"),
        "EVAL-FAR": (f"{WK}/ext/WUA_RH_s0.npz", f"{WK}/labels/WUA_LABELS.npz", (60.0, np.inf), "ROWS_EVAL.npz")}
MAN = f"{WK}/train/inputs/manifest.jsonl"
BOX = "D:/tanitad/cache_full/train"
DEPDIR = f"{OUT}/dep_clips"
H_EGO = 10


def encode16(frames, enc):
    """uint8 [n,3,256,640] -> (grid16x40 [n,640,1024], pool8x20 [n,160,1024], pool4x10 [n,40,1024]) float32; crop169.encode's rule plus the grid."""
    import torch
    m, mean, std, ns = enc
    o16, o8, o4 = [], [], []
    with torch.inference_mode():
        for j in range(0, frames.shape[0], 8):
            x = frames[j:j + 8].float() / 255.0
            h = m(pixel_values=(x - mean) / std).last_hidden_state[:, ns:, :]
            assert h.shape[1:] == (640, 1024)
            g = h.reshape(-1, 16, 40, 1024)
            o16.append(h)
            o8.append(g.reshape(-1, 8, 2, 20, 2, 1024).mean((2, 4)).reshape(-1, 160, 1024))
            o4.append(g.reshape(-1, 4, 4, 10, 4, 1024).mean((2, 4)).reshape(-1, 40, 1024))
    return torch.cat(o16).numpy(), torch.cat(o8).numpy(), torch.cat(o4).numpy()


def build_rows(arm):
    """ADD164's arm on wua_a1's EGO rows: t >= 10 with a finite 33-dim ego history, lead_gap finite and inside the bin (crop169.build_rows' rule)."""
    ext, lab, (lo, hi), _ = CORP[arm]
    E = np.load(ext); L = np.load(lab, allow_pickle=True)
    assert (E["clips"] == L["clips"]).all() and (E["clip_idx"] == L["clip_idx"]).all() and (E["t"] == L["t"]).all()
    names = [str(n) for n in L["names"]]; g = L["Y"][:, names.index("lead_gap")]
    ci, t = E["clip_idx"], E["t"].astype(int)
    v, acc, yr = E["v"], E["a"], E["yaw_rate"]
    N = len(ci); keep = t >= H_EGO
    egoh = np.full((N, 3 * (H_EGO + 1)), np.nan)
    for i in np.where(keep)[0]:
        sl = slice(i - H_EGO, i + 1)
        egoh[i] = np.concatenate([v[sl], acc[sl], yr[sl]])
    keep &= np.isfinite(egoh).all(1)
    rows = np.where(keep & np.isfinite(g) & (g >= lo) & (g < hi))[0]
    return {"clips": E["clips"], "clip_idx": ci, "t": t, "egoh": egoh, "rows": rows}, C9.sha(lab)


def byclip_of(R):
    clips = [str(c) for c in R["clips"]]; out = {}
    for i in R["rows"]:
        out.setdefault(clips[R["clip_idx"][i]], []).append(int(i))
    return out


def load_R(arm):
    return dict(np.load(f"{OUT}/{CORP[arm][3]}", allow_pickle=True))


def main():
    ap = argparse.ArgumentParser()
    for f in ("rows", "encode", "pull", "ka"):
        ap.add_argument("--" + f, action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.rows:
        info = {"n": {}, "n_add164": {}, "labels_sha256": {}, "src_sha256_add164": {}, "n_clips": {}}
        for arm in CORP:
            R, lsha = build_rows(arm)
            np.savez(f"{OUT}/{CORP[arm][3]}", **R)
            info["n"][arm] = int(len(R["rows"])); info["n_clips"][arm] = len(byclip_of(R)); info["labels_sha256"][arm] = lsha
            info["n_add164"][arm] = int(json.load(open(f"{B164}/{arm}/a1/RESULT_A1_s0.json"))["cells"]["L1|lead_gap"]["n"])
            info["src_sha256_add164"][arm] = json.load(open(f"{B164}/{arm}/labels/WUA_LABELS.npz.json"))["src_sha256"]
        info["kL_PASS"] = all(info["n"][x] == info["n_add164"][x] and info["src_sha256_add164"][x] == info["labels_sha256"][x] for x in CORP)
        json.dump(info, open(f"{OUT}/ROWS.json", "w"), indent=1); print(json.dumps(info, indent=1))
        return 0 if info["kL_PASS"] else 3
    I = C9.intr_of()
    if a.encode:
        enc = C9.load_enc()
        RP, RE = load_R("POOL-MID"), load_R("EVAL-FAR")
        nP, nE = len(RP["rows"]), len(RE["rows"])
        mode = "r+" if os.path.exists(f"{OUT}/CROP_P8.f16") else "w+"
        P8 = np.lib.format.open_memmap(f"{OUT}/CROP_P8.f16", mode=mode, dtype=np.float16, shape=(nP, 160, 1024))
        P4 = np.lib.format.open_memmap(f"{OUT}/CROP_P4.f16", mode=mode, dtype=np.float16, shape=(nP, 40, 1024))
        E16 = np.lib.format.open_memmap(f"{OUT}/CROP_E16.f16", mode=mode, dtype=np.float16, shape=(nE, 640, 1024))
        done_p = f"{OUT}/CROP_DONE.json"
        done = json.load(open(done_p)) if os.path.exists(done_p) else {}
        t0 = time.time(); obs = []
        jobs = [("EVAL-FAR", RE), ("POOL-MID", RP)]
        for arm, R in jobs:
            pos = {int(i): k for k, i in enumerate(R["rows"])}
            bc = byclip_of(R)
            for n, (c, rows) in enumerate(sorted(bc.items())):
                key = f"{arm}|{c}"
                if key in done:
                    continue
                gs = [int(R["t"][i]) for i in rows]
                fr, dt, of = C9.frames_of(c, gs, C9.F_CROP, I[c]); obs.append(of)
                g16, p8, p4 = encode16(fr, enc)
                k = [pos[i] for i in rows]
                if arm == "POOL-MID":
                    P8[k] = p8.astype(np.float16); P4[k] = p4.astype(np.float16); P8.flush(); P4.flush()
                else:
                    E16[k] = g16.astype(np.float16); E16.flush()
                done[key] = {"n": len(rows), "max_dt_s": float(dt.max()), "observed_frac": of}
                json.dump(done, open(done_p, "w"))
                print(f"{time.strftime('%H:%M:%S', time.gmtime())}Z {arm} clip {n + 1}/{len(bc)} {c} n={len(rows)} {time.time() - t0:.0f}s", flush=True)
        json.dump({"n_rows": {"POOL-MID": nP, "EVAL-FAR": nE}, "n_clip_jobs": len(done),
                   "max_video_dt_s": max(v["max_dt_s"] for v in done.values()), "observed_frac_crop_min": min(v["observed_frac"] for v in done.values()),
                   "peak_wset_MB": C9.peak_mb(), "sha256": {f: C9.sha(f"{OUT}/{f}") for f in ("CROP_P8.f16", "CROP_P4.f16", "CROP_E16.f16")}},
                  open(f"{OUT}/CROP.json", "w"), indent=1)
        return 0
    if a.pull:
        import torch
        RP = load_R("POOL-MID"); bc = byclip_of(RP); pos = {int(i): k for k, i in enumerate(RP["rows"])}
        man = {json.loads(l)["clip"]: json.loads(l) for l in open(MAN)}
        os.makedirs(DEPDIR, exist_ok=True)
        need = [c for c in sorted(bc) if not os.path.exists(f"{DEPDIR}/{c}.pt")]
        for j in range(0, len(need), 10):
            srcs = ["tanitad-box2:%s/%s" % (BOX, man[c]["file"]) for c in need[j:j + 10]]
            p = subprocess.run(["scp", "-q", "-l", "160000", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20"] + srcs + [DEPDIR + "/"],
                               capture_output=True, text=True, encoding="utf-8")
            if p.returncode:
                raise SystemExit("scp failed: %s" % p.stderr[-300:])
            print(f"{time.strftime('%H:%M:%S', time.gmtime())}Z pulled {min(j + 10, len(need))}/{len(need)}", flush=True)
        km = {"n": 0, "md5_equal": 0, "bytes": 0}
        D8 = np.lib.format.open_memmap(f"{OUT}/DEP_P8.f16", mode="w+", dtype=np.float16, shape=(len(RP["rows"]), 160, 1024))
        D4 = np.lib.format.open_memmap(f"{OUT}/DEP_P4.f16", mode="w+", dtype=np.float16, shape=(len(RP["rows"]), 40, 1024))
        for c in sorted(bc):
            f = f"{DEPDIR}/{c}.pt"; km["n"] += 1; km["bytes"] += os.path.getsize(f)
            h = hashlib.md5(open(f, "rb").read()).hexdigest()
            if h != man[c]["md5"]:
                raise SystemExit(f"kM FAIL: {c} md5 {h} != manifest {man[c]['md5']}")
            km["md5_equal"] += 1
            d = torch.load(f, weights_only=False, map_location="cpu")
            rows = bc[c]; gs = [int(RP["t"][i]) for i in rows]; k = [pos[i] for i in rows]
            D8[k] = d["pool8x20"][gs].float().numpy().astype(np.float16); D4[k] = d["pool4x10"][gs].float().numpy().astype(np.float16)
            del d
        D8.flush(); D4.flush()
        km.update({"manifest_sha256": C9.sha(MAN), "PASS": km["md5_equal"] == km["n"] == len(bc), "peak_wset_MB": C9.peak_mb(),
                   "sha256": {f: C9.sha(f"{OUT}/{f}") for f in ("DEP_P8.f16", "DEP_P4.f16")}})
        json.dump(km, open(f"{OUT}/PULL.json", "w"), indent=1); print(json.dumps(km, indent=1))
        return 0 if km["PASS"] else 5
    if a.ka:
        import torch
        enc = C9.load_enc()
        RP = load_R("POOL-MID"); bc = byclip_of(RP)
        fc = sorted(bc)[:20]
        al, sh, dts = [], [], []
        for c in fc:
            gs = sorted(int(RP["t"][i]) for i in bc[c])[:2]
            fr, dt, _ = C9.frames_of(c, gs, C9.F_REF, I[c]); dts += dt.tolist()
            _, p4 = C9.encode(fr, enc)
            C = torch.load(f"{DEPDIR}/{c}.pt", weights_only=False, map_location="cpu")["pool4x10"].float().numpy()
            for x, g in zip(p4, gs):
                cs = lambda y: float((x.ravel() @ y.ravel()) / (np.linalg.norm(x) * np.linalg.norm(y)))
                al.append(cs(C[g])); sh.append(cs(C[g + 5] if g + 5 < C.shape[0] else C[g - 5]))
        ka = {"n_frames": len(al), "median_cos_aligned": float(np.median(al)), "median_cos_shifted_1s": float(np.median(sh)),
              "min_cos_aligned": float(np.min(al)), "max_video_dt_s": float(np.max(dts)), "peak_wset_MB": C9.peak_mb()}
        ka["PASS"] = bool(ka["median_cos_aligned"] >= 0.95 and ka["median_cos_shifted_1s"] < ka["median_cos_aligned"])
        json.dump(ka, open(f"{OUT}/KA.json", "w"), indent=1); print(json.dumps(ka, indent=1))
        return 0 if ka["PASS"] else 4
    return 2


if __name__ == "__main__":
    sys.exit(main())
