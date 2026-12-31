#!/usr/bin/env python3
"""a189_eval_reencode.py -- card ADD189, ON BOX 2: re-encode eval-141 with E1_s0 (LoRA rank 32 on DINOv3, adapters unmerged) to pool4x10 tokens. Same route as ADD176's add176_eval_reencode.py
(v2ep frames -> encode_clip_rows with a true-size final batch -> pool_field(f, 4, 10) -> fp8); the ONLY change is the output: per clip ONE small file {"clip", "pool4x10"} (about 4 MB) instead of
the whole cache clip (about 21 MB), because the reader needs nothing else (ego and labels come from the E0 cache on the dev box). 141 clips, about 0.6 GB.

  python -I a189_eval_reencode.py --lora D:/tanitad/encdist/run/E1_s0/lora_head_E1_s0.pt --lora-sha256 a13d99db... --out D:/tanitad/a189/out/eval_E1_s0
Output: <out>/<clip>.pt, <out>/A189_E1_TOKENS.json (arm, lora sha256, per-clip md5 / bytes / frames, pool4x10 vs the source cache, script sha256). Resumable: a clip file that loads and matches the
source shape is kept. --drop-frame CLIP:IDX is the deliberate-regression hook (that clip must FAIL on shape). --max-clips N for a smoke. No address, port or host id in this file."""
import argparse, hashlib, json, os, sys, time
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
ENC = os.environ.get("A189_ENCDIST", "D:/tanitad/encdist/code")
for p in (_H, ENC, ENC + "/src"):
    if p not in sys.path:
        sys.path.insert(0, p)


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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", required=True); ap.add_argument("--lora-sha256", required=True)
    ap.add_argument("--src-cache", default="D:/tanitad/cache"); ap.add_argument("--v2ep-dir", default="D:/tanitad/data/eval141-256rb")
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda"); ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--drop-frame", default=None)
    a = ap.parse_args(argv)
    import torch
    import numpy as np
    import encdist_core as C
    import encdist_reencode as RE
    import encdist_reencode4 as R4
    E = C.E
    lsha = digest(a.lora, "sha256")
    if lsha != a.lora_sha256:
        print(f"STOP lora sha256 {lsha} != expected {a.lora_sha256}"); return 3
    rows = [json.loads(x) for x in open(f"{a.src_cache}/eval/manifest.jsonl", encoding="utf-8") if x.strip()]
    if a.max_clips:
        rows = rows[:a.max_clips]
    os.makedirs(a.out, exist_ok=True)
    idf = f"{a.out}/A189_E1_TOKENS.json"
    if os.path.exists(idf):
        prev = json.load(open(idf, encoding="utf-8"))
        if prev.get("lora_sha256") != lsha:
            print(f"STOP {a.out} already holds tokens of another LoRA {prev.get('lora_sha256')}"); return 3
    drop = None
    if a.drop_frame:
        dc, di = a.drop_frame.rsplit(":", 1); drop = (dc, int(di))
    enc = C.build_encoder(0, a.device, quantize=True)
    RE.load_lora(enc, a.lora); enc.eval()
    pool = R4.make_pool(False)
    files, fails, n_frames, t_enc, t_wall = {}, [], 0, 0.0, time.time()
    sd = sr = 0.0; unequal = 0; tot = 0
    for r in rows:
        c = r["clip"]; dst = f"{a.out}/{c}.pt"
        try:
            src = torch.load(f"{a.src_cache}/eval/clips/{c}.pt", map_location="cpu", weights_only=True)["pool4x10"]
            tok = None
            if os.path.exists(dst) and not (drop and drop[0] == c):
                try:
                    tok = torch.load(dst, map_location="cpu", weights_only=True)["pool4x10"]
                    if tok.dtype != src.dtype or tuple(tok.shape) != tuple(src.shape):
                        tok = None; os.remove(dst)
                except Exception:                                  # noqa: BLE001
                    tok = None; os.remove(dst)
            if tok is None:
                o = torch.load(f"{a.v2ep_dir}/{c}.v2ep.pt", map_location="cpu", weights_only=False)
                n = E.n_cache_frames(o)
                if n != int(r["n_frames"]):
                    raise RuntimeError(f"v2ep has {n} cache frames, manifest {r['n_frames']}")
                fr = E.decode_cache_frames(o, list(range(n))); del o
                if drop and drop[0] == c:
                    fr = torch.cat([fr[:drop[1]], fr[drop[1] + 1:]]); n = int(fr.shape[0])
                if a.device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                tok = RE.encode_clip_rows(enc, lambda clip, st, fr=fr: fr[st], c, list(range(n)), pool, LenFn(n))
                if a.device == "cuda":
                    torch.cuda.synchronize()
                t_enc += time.time() - t0; n_frames += n
                if tok.dtype != src.dtype or tuple(tok.shape) != tuple(src.shape):
                    raise ValueError(f"pool4x10 must keep dtype/shape: {src.dtype}{tuple(src.shape)} -> {tok.dtype}{tuple(tok.shape)}")
                tmp = dst + ".part"; torch.save({"clip": c, "pool4x10": tok.contiguous().clone()}, tmp); os.replace(tmp, dst)
            x = tok.float().numpy().astype(np.float64); y = src.float().numpy().astype(np.float64); d = x - y
            sd += float((d ** 2).sum()); sr += float((y ** 2).sum()); ne = int((x != y).sum()); unequal += ne; tot += x.size
            files[c] = {"md5": digest(dst, "md5"), "sha256": digest(dst, "sha256"), "bytes": os.path.getsize(dst), "frames": int(tok.shape[0])}
        except Exception as e:                                     # noqa: BLE001
            fails.append({"clip": c, "err": f"{type(e).__name__}: {str(e)[:300]}"})
            print(f"{stamp()} FAIL {c} {fails[-1]['err']}", flush=True)
    res = {"card": "ADD189", "arm": "E1_s0", "encoder": "E1_s0 (LoRA head, adapters unmerged)", "lora_sha256": lsha, "route": "v2ep decode -> encode_clip_rows (true-size final batch) -> pool_field(f,4,10) -> fp8; one file per clip with pool4x10 only",
           "n_rows": len(rows), "n_ok": len(files), "fails": fails, "frames_encoded_this_run": n_frames, "encode_s": round(t_enc, 2), "wall_s": round(time.time() - t_wall, 2),
           "rel_l2_vs_source": (sd ** 0.5) / (sr ** 0.5) if sr > 0 else None, "unequal_fraction_vs_source": unequal / max(tot, 1), "total_bytes": sum(f["bytes"] for f in files.values()),
           "script_sha256": digest(os.path.abspath(__file__), "sha256"), "finished": stamp(), "files": files}
    json.dump(res, open(idf, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "files"}), flush=True)
    return 0 if (not fails and len(files) == len(rows)) else 2


if __name__ == "__main__":
    sys.exit(main())
