#!/usr/bin/env python3
"""add176_encode3.py -- card ADD176 AM3 (PREREG_V8F_PROOF_ADD176_AM3.md, sha256 7cd92d11...): add176_encode2.py with ONE change: load() reads the frames that add176_predecode.py decoded
outside the GPU lock (<predecoded>/<clip>.fr.pt, frame count checked against the manifest n_frames) instead of decoding the v2ep. Everything else is encode2's (prefetch, writer, encode call,
pool, dtype, ledger, result JSON; result ``impl`` = add176_encode3). add176_encode2.py is not edited. --predecoded replaces --v2ep.
--- (the encode2 text follows) ---
add176_encode2.py -- card ADD176 AM2 (PREREG_V8F_PROOF_ADD176_AM2.md, sha256 26807502...): the same encode as add176_encode.py with the CPU work moved off the GPU's critical path.

Same CLI, same ledger records, same result JSON (plus ``wall_s``, ``impl``). Same route: v2ep frames -> encoder (E0 or E1_s0, adapters unmerged) -> builder-shaped batches of 8 with
the final partial batch at its TRUE size (``encode_clip_rows``) -> ``pool_field(f,4,10)`` -> fp8; clips are encoded in the order of --clips, one call per clip, on the main thread.
What moves:
  * prefetch : a small thread pool loads the v2ep, decodes the frames and loads the cache_union clip for the next clips while the GPU encodes the current one (bounded: --depth clips ahead).
  * writer   : one thread does the reference compare, the INT clip write (md5 + sha256) and the ledger line, in clip order, while the GPU encodes the next clip.
  --mode c1 : compare only, nothing written.   --mode int : also write <int-cache>/train/clips/<clip>.pt (the cache_union clip with ONLY pool4x10 replaced; byte-identical to add176_encode.py's).
Exit 75 after the clip in hand when --prio or --stop exists (unchanged); clips already encoded are written before exit.
--drop-frame CLIP:IDX is the deliberate-regression hook of AM2 section 3 (one frame of one clip is dropped before encoding; the clip must then FAIL); off by default.
"""
import argparse, collections, hashlib, json, os, queue, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
for p in (_H, os.environ.get("ADD176_ENCDIST", _H + "/encdist")):
    if p not in sys.path:
        sys.path.insert(0, p)
import add176_core as K
import torch


class LenFn:
    """The cache_fn stand-in encode_clip_rows needs only for ``.length(clip)`` (the episode length T that sets the final partial batch)."""

    def __init__(self, n):
        self.n = int(n)

    def length(self, clip):
        return self.n


def write_int_from(src, dst_path, new_pool):
    """Same bytes as ``K.write_int_clip(src_path, ...)`` but from the clip dict the prefetch already loaded (no second load). -> {'bytes','md5','sha256'}."""
    d = K.make_int_clip(src, new_pool)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    tmp = dst_path + ".part"
    torch.save(d, tmp)
    os.replace(tmp, dst_path)
    return {"bytes": os.path.getsize(dst_path), "md5": K.md5_file(dst_path), "sha256": K.sha256_file(dst_path)}


def load_predecoded(pre_dir, c, n_manifest, drop, cache_union):
    """encode3's load(): the predecoded tensor (same dtype and shape as the inline decode), its frame count checked against the manifest, the drop-frame option applied exactly as
    encode2 does, and the cache_union reference clip. -> (frames, n, ref)."""
    fr = torch.load(f"{pre_dir}/{c}.fr.pt", map_location="cpu", weights_only=True)
    n = int(fr.shape[0])
    if n != int(n_manifest):
        raise RuntimeError(f"predecoded has {n} cache frames, manifest {n_manifest}")
    if drop and drop[0] == c:
        fr = torch.cat([fr[:drop[1]], fr[drop[1] + 1:]]); n = int(fr.shape[0])
    ref = K.load_clip(f"{cache_union}/{c}.pt")
    return fr, n, ref


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True); ap.add_argument("--predecoded", required=True); ap.add_argument("--cache-union", required=True)
    ap.add_argument("--manifest", required=True); ap.add_argument("--encoder", required=True); ap.add_argument("--lora", default=None)
    ap.add_argument("--mode", choices=["c1", "int"], required=True); ap.add_argument("--int-cache", default=None)
    ap.add_argument("--ledger", required=True); ap.add_argument("--result", required=True); ap.add_argument("--prio", default="/workspace/locks/PRIORITY_refcv9")
    ap.add_argument("--stop", default=None); ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--drop-frame", default=None, help="CLIP:IDX deliberate regression: drop cache frame IDX of CLIP before encoding")
    a = ap.parse_args(argv)
    t_wall0 = time.time()
    import encdist_core as C
    import encdist_reencode as RE
    import encdist_reencode4 as R4
    E = C.E
    rows = {r["clip"]: r for r in K.read_manifest(a.manifest)}
    clips = [x.strip() for x in open(a.clips) if x.strip()]
    done = set()
    if os.path.exists(a.ledger):
        done = {json.loads(x)["clip"] for x in open(a.ledger) if x.strip() and json.loads(x).get("status") == "OK"}
    drop = None
    if a.drop_frame:
        dc, di = a.drop_frame.rsplit(":", 1); drop = (dc, int(di))
    enc = C.build_encoder(0, a.device, quantize=True)
    if a.lora:
        RE.load_lora(enc, a.lora)
    enc.eval()
    pool = R4.make_pool(False)
    aggs = {"corpus": K.Agg(), "10k": K.Agg()}
    per_clip = []
    state = {"fail": False}

    def load(c):
        """Worker: everything per clip that is not the encode. Returns (frames, n, ref dict) or raises."""
        return load_predecoded(a.predecoded, c, rows[c]["n_frames"], drop, a.cache_union)

    wq = queue.Queue(maxsize=4)

    def writer():
        with open(a.ledger, "a", encoding="utf-8") as lf:
            while True:
                item = wq.get()
                if item is None:
                    return
                rec, tok, ref, err = item
                tim = {k: rec.pop(k) for k in ("frames", "enc_s", "fps") if k in rec}
                try:
                    if err is not None:
                        raise err
                    one = K.Agg(); one.add(tok, ref["pool4x10"]); aggs[rec["part"]].add(tok, ref["pool4x10"])
                    rec.update(status="OK", **tim, cmp=one.stats())
                    if a.mode == "int":
                        w = write_int_from(ref, f"{a.int_cache}/train/clips/{rec['clip']}.pt", tok)
                        rec["int_file"] = {"md5": w["md5"], "bytes": w["bytes"]}
                except Exception as e:                                      # noqa: BLE001
                    for k in ("status", "cmp", "int_file", *tim):
                        rec.pop(k, None)
                    rec.update(status="FAIL", err=f"{type(e).__name__}: {str(e)[:300]}")
                    state["fail"] = True
                rec["t"] = time.strftime("%F %T")
                lf.write(json.dumps(rec) + "\n"); lf.flush()
                per_clip.append(rec)

    wt = threading.Thread(target=writer, daemon=True); wt.start()
    todo = [c for c in clips if c not in done]
    ex = ThreadPoolExecutor(max_workers=max(a.workers, 1))
    pend = collections.deque()
    nxt = 0

    def fill():
        nonlocal nxt
        while nxt < len(todo) and len(pend) < max(a.depth, 1):
            pend.append((todo[nxt], ex.submit(load, todo[nxt]))); nxt += 1
    t_enc, n_frames, rc = 0.0, 0, 0
    try:
        fill()
        while pend:
            if os.path.exists(a.prio) or (a.stop and os.path.exists(a.stop)):
                rc = 75; break
            c, fut = pend.popleft()
            fill()
            rec = {"clip": c, "part": K.part_of(rows[c])}
            try:
                fr, n, ref = fut.result()
                torch.cuda.synchronize() if a.device == "cuda" else None
                t0 = time.time()
                tok = RE.encode_clip_rows(enc, lambda clip, st, fr=fr: fr[st], c, list(range(n)), pool, LenFn(n))
                torch.cuda.synchronize() if a.device == "cuda" else None
                dt = time.time() - t0
                t_enc += dt; n_frames += n
                rec.update(frames=n, enc_s=round(dt, 3), fps=round(n / dt, 2))
                wq.put((rec, tok, ref, None))
            except Exception as e:                                          # noqa: BLE001
                wq.put((rec, None, None, e))
            del fut
    finally:
        for _, f in pend:
            f.cancel()
        ex.shutdown(wait=True)
        wq.put(None); wt.join()
    if rc != 75 and state["fail"]:
        rc = 2
    res = {"encoder": a.encoder, "mode": a.mode, "lora": a.lora, "route": "pool_field(f,4,10) -> fp8 -> encode_clip_rows (true-size final batch)", "finished": K.stamp(),
           "frames": n_frames, "encode_s": round(t_enc, 2), "fps": round(n_frames / t_enc, 2) if t_enc else None, "wall_s": round(time.time() - t_wall0, 2),
           "n_clips_this_run": len(per_clip), "c1_by_part": {p: g.stats() for p, g in aggs.items() if g.clips}, "rc": rc, "impl": "add176_encode3", "workers": a.workers, "depth": a.depth}
    json.dump(res, open(a.result, "w"), indent=1)
    print(json.dumps(res), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
