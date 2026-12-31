#!/usr/bin/env python3
"""a190_reencode.py -- card ADD190, ON BOX 2 (GPU): (1) the E0 route control, (2) the whole-clip E1_s0 re-encode of read set P.

Route: ADD189's (v2ep decode -> encode_clip_rows with a true-size final batch -> pool_field(f,4,10) -> fp8), one small file per clip {clip, pool4x10}.
(1) E0 route control: the encoder WITHOUT the LoRA re-encodes K=5 clips of P; the result must equal the cache_union field (relative L2 above 1e-3 on any clip = STOP, rc 4).
(2) E1_s0: LoRA rank 32 on DINOv3, adapters unmerged, every clip of P -> <out>/<clip>.pt and <out>/A190_E1_TOKENS.json (arm, lora sha256, list sha256, per-clip md5/sha256/bytes/frames, relative L2 to E0).
GPU stop line: cumulative encode seconds over all launches (budget file) above --gpu-stop-s (3,600) = STOP (rc 5). Resumable: a clip file that loads and matches the E0 shape is kept.
--drop-frame CLIP:IDX is the deliberate-regression hook (that clip must FAIL on shape). No address, port or host id in this file."""
import argparse, hashlib, json, os, sys, time
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
ENC = os.environ.get("A190_ENCDIST", "D:/tanitad/encdist/code")
for p in (_H, ENC, ENC + "/src"):
    if p not in sys.path:
        sys.path.insert(0, p)
N_ROUTE, ROUTE_TOL = 5, 1e-3


class LenFn:
    def __init__(self, n):
        self.n = int(n)

    def length(self, clip):
        return self.n


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def digest(p, algo):
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def read_list(path):
    L = open(path, encoding="utf-8").read().split("\n")
    head = L[0].split(); clips = [x for x in L[1:] if x.strip()]
    sha = hashlib.sha256("\n".join(clips).encode()).hexdigest()
    if head[0] != "count" or int(head[1]) != len(clips) or head[3] != sha:
        raise RuntimeError("clip list count or sha256 does not match its first line")
    return clips, sha


def route_clips(P, k=N_ROUTE):
    return [P[i * len(P) // k] for i in range(k)]


def rel_l2(x, y):
    import numpy as np
    x = x.float().numpy().astype(np.float64); y = y.float().numpy().astype(np.float64)
    return float(np.linalg.norm(x - y) / np.linalg.norm(y)), float(np.abs(x - y).max())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plist", required=True); ap.add_argument("--lora", required=True); ap.add_argument("--lora-sha256", required=True)
    ap.add_argument("--union", default="D:/tanitad/cache_union/train"); ap.add_argument("--v2ep-dir", default="D:/tanitad/data/train600-256")
    ap.add_argument("--out", required=True); ap.add_argument("--route-out", required=True); ap.add_argument("--budget", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--max-clips", type=int, default=0); ap.add_argument("--n-route", type=int, default=N_ROUTE)
    ap.add_argument("--gpu-stop-s", type=float, default=3600.0); ap.add_argument("--drop-frame", default=None); ap.add_argument("--route-only", action="store_true")
    a = ap.parse_args(argv)
    import torch
    import numpy as np
    import encdist_core as C
    import encdist_reencode as RE
    import encdist_reencode4 as R4
    E = C.E
    P, lsha_list = read_list(a.plist)
    if a.max_clips:
        P = P[:a.max_clips]
    lsha = digest(a.lora, "sha256")
    if lsha != a.lora_sha256:
        print(f"STOP lora sha256 {lsha} != expected {a.lora_sha256}"); return 3
    spent = json.load(open(a.budget))["s"] if os.path.isfile(a.budget) else 0.0
    t_enc_total = [spent]

    def charge(dt):
        t_enc_total[0] += dt
        json.dump({"s": t_enc_total[0], "stop_s": a.gpu_stop_s}, open(a.budget, "w"))
    os.makedirs(a.out, exist_ok=True)
    idf = f"{a.out}/A190_E1_TOKENS.json"
    if os.path.exists(idf):
        prev = json.load(open(idf, encoding="utf-8"))
        if prev.get("lora_sha256") != lsha or prev.get("list_sha256") != lsha_list:
            print("STOP the output folder holds tokens of another LoRA or another clip list"); return 3
    pool = R4.make_pool(False)
    drop = None
    if a.drop_frame:
        dc, di = a.drop_frame.rsplit(":", 1); drop = (dc, int(di))

    def encode(enc, c, n_expect, dropping=None):
        o = torch.load(f"{a.v2ep_dir}/{c}.v2ep.pt", map_location="cpu", weights_only=False)
        n = E.n_cache_frames(o)
        if n != n_expect:
            raise RuntimeError(f"v2ep has {n} cache frames, E0 cache file {n_expect}")
        fr = E.decode_cache_frames(o, list(range(n))); del o
        if dropping:
            fr = torch.cat([fr[:dropping], fr[dropping + 1:]]); n = int(fr.shape[0])
        if a.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        tok = RE.encode_clip_rows(enc, lambda clip, st, fr=fr: fr[st], c, list(range(n)), pool, LenFn(n))
        if a.device == "cuda":
            torch.cuda.synchronize()
        charge(time.time() - t0)
        return tok, n

    enc = C.build_encoder(0, a.device, quantize=True); enc.eval()
    # ---- (1) E0 route control, before the LoRA is loaded
    rcl = route_clips(P, a.n_route)
    rj = {}
    if os.path.isfile(a.route_out):
        rj = json.load(open(a.route_out))
    if not (rj.get("PASS") and rj.get("list_sha256") == lsha_list):
        per = {}
        for c in rcl:
            src = torch.load(f"{a.union}/clips/{c}.pt", map_location="cpu", weights_only=True)["pool4x10"]
            tok, n = encode(enc, c, int(src.shape[0]))
            if tok.dtype != src.dtype or tuple(tok.shape) != tuple(src.shape):
                raise ValueError(f"E0 route: dtype/shape {src.dtype}{tuple(src.shape)} -> {tok.dtype}{tuple(tok.shape)}")
            r, mx = rel_l2(tok, src); per[c] = {"rel_l2": r, "max_abs": mx, "frames": n}
            print(f"{stamp()} E0 route {c} rel_l2 {r:.3e} max_abs {mx:.3e}", flush=True)
        worst = max(v["rel_l2"] for v in per.values())
        rj = {"card": "ADD190", "clips": per, "max_rel_l2": worst, "max_abs": max(v["max_abs"] for v in per.values()), "tol": ROUTE_TOL, "PASS": bool(worst <= ROUTE_TOL), "list_sha256": lsha_list, "finished": stamp()}
        json.dump(rj, open(a.route_out, "w"), indent=1)
        if not rj["PASS"]:
            print("STOP E0 route control failed: relative L2 above tolerance"); return 4
    if a.route_only:
        return 0
    # ---- (2) E1_s0
    RE.load_lora(enc, a.lora); enc.eval()
    files, fails, n_frames, t_wall = {}, [], 0, time.time()
    sd = sr = 0.0; unequal = 0; tot = 0
    for c in P:
        dst = f"{a.out}/{c}.pt"
        try:
            if t_enc_total[0] > a.gpu_stop_s:
                print(f"STOP GPU budget {t_enc_total[0]:.0f} s above the stop line {a.gpu_stop_s:.0f} s"); return 5
            src = torch.load(f"{a.union}/clips/{c}.pt", map_location="cpu", weights_only=True)["pool4x10"]
            tok = None
            if os.path.exists(dst) and not (drop and drop[0] == c):
                try:
                    tok = torch.load(dst, map_location="cpu", weights_only=True)["pool4x10"]
                    if tok.dtype != src.dtype or tuple(tok.shape) != tuple(src.shape):
                        tok = None; os.remove(dst)
                except Exception:                                   # noqa: BLE001
                    tok = None; os.remove(dst)
            if tok is None:
                tok, n = encode(enc, c, int(src.shape[0]), drop[1] if (drop and drop[0] == c) else None)
                n_frames += n
                if tok.dtype != src.dtype or tuple(tok.shape) != tuple(src.shape):
                    raise ValueError(f"pool4x10 must keep dtype/shape: {src.dtype}{tuple(src.shape)} -> {tok.dtype}{tuple(tok.shape)}")
                tmp = dst + ".part"; torch.save({"clip": c, "pool4x10": tok.contiguous().clone()}, tmp); os.replace(tmp, dst)
            x = tok.float().numpy().astype(np.float64); y = src.float().numpy().astype(np.float64); d = x - y
            sd += float((d ** 2).sum()); sr += float((y ** 2).sum()); unequal += int((x != y).sum()); tot += x.size
            files[c] = {"md5": digest(dst, "md5"), "sha256": digest(dst, "sha256"), "bytes": os.path.getsize(dst), "frames": int(tok.shape[0])}
        except Exception as e:                                      # noqa: BLE001
            fails.append({"clip": c, "err": f"{type(e).__name__}: {str(e)[:300]}"})
            print(f"{stamp()} FAIL {c} {fails[-1]['err']}", flush=True)
    res = {"card": "ADD190", "arm": "E1_s0", "lora_sha256": lsha, "list_sha256": lsha_list, "route": "v2ep whole-clip decode -> encode_clip_rows (true-size final batch) -> pool_field(f,4,10) -> fp8",
           "n_rows": len(P), "n_ok": len(files), "fails": fails, "frames_encoded_this_run": n_frames, "gpu_encode_s_total": round(t_enc_total[0], 1), "wall_s": round(time.time() - t_wall, 1),
           "rel_l2_vs_union_e0": (sd ** 0.5) / (sr ** 0.5) if sr > 0 else None, "unequal_fraction_vs_union_e0": unequal / max(tot, 1), "total_bytes": sum(f["bytes"] for f in files.values()),
           "script_sha256": digest(os.path.abspath(__file__), "sha256"), "finished": stamp(), "files": files}
    json.dump(res, open(idf, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "files"}), flush=True)
    return 0 if (not fails and len(files) == len(P)) else 2


if __name__ == "__main__":
    sys.exit(main())
