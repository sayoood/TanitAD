#!/usr/bin/env python3
"""add176_eval_reencode.py -- card ADD176 (+AM1) step 8, ON BOX 2: the eval-141 4 x 10 re-encode that gives INT and CTLr their eval caches.

  python -I add176_eval_reencode.py --arm E1_s0 --lora D:/tanitad/encdist/run/E1_s0/lora_head_E1_s0.pt --lora-sha256 a13d99db... --out-cache D:/tanitad/add176/cache_E1_s0
  python -I add176_eval_reencode.py --arm E0                                                                                  --out-cache D:/tanitad/add176/cache_E0
Per eval-141 clip (list and n_frames from the source cache manifest): the v2ep frames (D:/tanitad/data/eval141-256rb, the frames the source cache was built from) are decoded exactly as
add176_predecode.py does (E.n_cache_frames checked against the manifest, E.decode_cache_frames of all frames) -> the encoder (E0 = no adapters; E1_s0 = LoRA head, adapters unmerged, as in
ADD175's re-encode) -> encode_clip_rows (builder-shaped batches of 8, true-size final batch, T = the clip's frame count) with pool_field(f, 4, 10) -> fp8 -> the source clip dict with ONLY
pool4x10 replaced (add176_core.make_int_clip: dtype and shape must match). Output: <out-cache>/eval/clips/<clip>.pt, <out-cache>/eval/manifest.jsonl (the source rows, md5/bytes of the NEW file, an
``int`` record), <out-cache>/eval/meta.json (source meta, byte copy), <out-cache>/ADD176_EVAL_CACHE.json (arm, encoder, lora sha256, script sha256, per-clip md5, pool4x10 vs source stats, c5 result).
Source cache is never written. Resumable: a clip whose output file exists and loads is skipped (its stats are recomputed from the file). --drop-frame CLIP:IDX is the deliberate-regression hook (the clip must FAIL).
A STOP is written (rc 3) when the output folder already holds a cache of another arm. No address, port or pod id in this file."""
import argparse, hashlib, json, os, sys, time
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
for p in (_H, os.environ.get("ADD176_ENCDIST", "D:/tanitad/encdist/code"), os.environ.get("ADD176_ENCDIST", "D:/tanitad/encdist/code") + "/src"):
    if p not in sys.path:
        sys.path.insert(0, p)
import add176_core as K


class LenFn:
    def __init__(self, n):
        self.n = int(n)

    def length(self, clip):
        return self.n


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_rows(path):
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["E0", "E1_s0"])
    ap.add_argument("--lora", default=None); ap.add_argument("--lora-sha256", default=None)
    ap.add_argument("--src-cache", default="D:/tanitad/cache"); ap.add_argument("--v2ep-dir", default="D:/tanitad/data/eval141-256rb")
    ap.add_argument("--out-cache", required=True); ap.add_argument("--device", default="cuda"); ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--drop-frame", default=None, help="CLIP:IDX deliberate regression: drop cache frame IDX of CLIP before encoding (the clip must FAIL)")
    a = ap.parse_args(argv)
    import torch
    import numpy as np
    import encdist_core as C
    import encdist_reencode as RE
    import encdist_reencode4 as R4
    E = C.E
    if (a.arm == "E0") != (a.lora is None):
        print("STOP arm/lora mismatch: E0 takes no --lora, E1_s0 needs one"); return 3
    lsha = None
    if a.lora:
        lsha = K.sha256_file(a.lora)
        if a.lora_sha256 and lsha != a.lora_sha256:
            print(f"STOP lora sha256 {lsha} != expected {a.lora_sha256}"); return 3
    src_eval = f"{a.src_cache}/eval"; out_eval = f"{a.out_cache}/eval"
    rows = read_rows(f"{src_eval}/manifest.jsonl")
    if a.max_clips:
        rows = rows[:a.max_clips]
    os.makedirs(f"{out_eval}/clips", exist_ok=True)
    idf = f"{a.out_cache}/ADD176_EVAL_CACHE.json"
    if os.path.exists(idf):
        prev = json.load(open(idf))
        if prev.get("arm") != a.arm or prev.get("lora_sha256") != lsha:
            print(f"STOP {a.out_cache} already holds arm {prev.get('arm')} lora {prev.get('lora_sha256')}"); return 3
    drop = None
    if a.drop_frame:
        dc, di = a.drop_frame.rsplit(":", 1); drop = (dc, int(di))
    enc = C.build_encoder(0, a.device, quantize=True)
    if a.lora:
        RE.load_lora(enc, a.lora)
    enc.eval()
    pool = R4.make_pool(False)
    agg = K.Agg(); files = {}; fails = []; t_enc = 0.0; n_frames = 0; t_wall = time.time()
    for r in rows:
        c = r["clip"]; dst = f"{out_eval}/clips/{c}.pt"
        try:
            src = K.load_clip(f"{src_eval}/clips/{c}.pt")
            if os.path.exists(dst) and not (drop and drop[0] == c):
                try:
                    d = K.load_clip(dst)
                    agg.add(d["pool4x10"], src["pool4x10"]); files[c] = {"md5": K.md5_file(dst), "bytes": os.path.getsize(dst)}; continue
                except Exception:                                  # noqa: BLE001
                    os.remove(dst)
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
            d = K.make_int_clip(src, tok)                          # raises when dtype / shape differ (a dropped frame lands here)
            agg.add(tok, src["pool4x10"])
            tmp = dst + ".part"; torch.save(d, tmp); os.replace(tmp, dst)
            files[c] = {"md5": K.md5_file(dst), "bytes": os.path.getsize(dst)}
        except Exception as e:                                     # noqa: BLE001
            fails.append({"clip": c, "err": f"{type(e).__name__}: {str(e)[:300]}"})
            print(f"{stamp()} FAIL {c} {fails[-1]['err']}", flush=True)
    print(f"{stamp()} {a.arm}: {len(files)} clips ok, {len(fails)} failed, {n_frames} frames encoded in {t_enc:.0f}s", flush=True)
    res = {"arm": a.arm, "encoder": "E0 (frozen, no adapters)" if a.arm == "E0" else "E1_s0 (LoRA head, adapters unmerged)", "lora_sha256": lsha, "card": "ADD176",
           "route": "v2ep decode -> encode_clip_rows (true-size final batch) -> pool_field(f,4,10) -> fp8; source clip dict with only pool4x10 replaced",
           "src_cache": a.src_cache, "v2ep_dir": a.v2ep_dir, "n_rows": len(rows), "n_ok": len(files), "fails": fails, "frames_encoded": n_frames, "encode_s": round(t_enc, 2),
           "wall_s": round(time.time() - t_wall, 2), "pool4x10_vs_source": agg.stats(), "script_sha256": K.sha256_file(os.path.abspath(__file__)), "finished": stamp(), "files": files}
    if not fails and len(files) == len(rows):
        mrows = []
        for r in rows:
            n2 = dict(r); n2["int"] = {"encoder": a.arm, "lora_sha256": lsha, "src_md5": r["md5"], "src_bytes": r["bytes"], "card": "ADD176"}
            n2["md5"], n2["bytes"] = files[r["clip"]]["md5"], files[r["clip"]]["bytes"]; mrows.append(n2)
        with open(f"{out_eval}/manifest.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for n2 in mrows:
                f.write(json.dumps(n2) + "\n")
        if not os.path.exists(f"{out_eval}/meta.json") and os.path.exists(f"{src_eval}/meta.json"):
            open(f"{out_eval}/meta.json", "wb").write(open(f"{src_eval}/meta.json", "rb").read())
        c5 = []
        for r in rows:
            c5.append(K.c5_check_clip(f"{src_eval}/clips/{r['clip']}.pt", f"{out_eval}/clips/{r['clip']}.pt"))
        res["c5_every_field_but_pool4x10_identical"] = all((x is True) or (isinstance(x, dict) and x.get("ok", x.get("PASS", False))) for x in c5)
        res["c5_sample"] = c5[0] if c5 else None
    json.dump(res, open(idf, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "files"}), flush=True)
    return 0 if (not fails and len(files) == len(rows)) else 2


if __name__ == "__main__":
    sys.exit(main())
